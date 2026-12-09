"""Positive-Z500 maxima, spherical matching and anchored ridge tracking."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage
from skimage.segmentation import watershed
ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'config/variations/HWridgeMatch_daily_1980_2025.yaml'


def settings():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=DEFAULT)
    args=parser.parse_args();cfg=yaml.safe_load(args.config.read_text())
    out=Path(cfg['output']['root'])/cfg['output']['directory'];out.mkdir(parents=True,exist_ok=True)
    return cfg,out


def longitude_difference(a,b):return (np.asarray(a)-np.asarray(b)+180)%360-180


def angular_distance(lat,lon,lat0,lon0):
    a=np.deg2rad(lat);b=np.deg2rad(lat0);dx=np.deg2rad(longitude_difference(lon,lon0))
    h=np.sin((a-b)/2)**2+np.cos(a)*np.cos(b)*np.sin(dx/2)**2
    return np.rad2deg(2*np.arcsin(np.sqrt(np.clip(h,0,1))))


def maxima_and_labels(z,lat,lon):
    if not np.isfinite(z).all():raise ValueError('Nonfinite Z500 anomaly')
    candidate=(z>0)&(z==ndimage.maximum_filter(z,size=3,mode=('nearest','wrap')))
    labels,n=ndimage.label(candidate,structure=np.ones((3,3)))
    parent=np.arange(n+1)
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for y in range(len(lat)):
        for yy in range(max(0,y-1),min(len(lat),y+2)):
            a,b=labels[y,0],labels[yy,-1]
            if a and b:parent[root(b)]=root(a)
    lookup=np.array([root(i) for i in range(n+1)]);labels=lookup[labels]
    locations=[]
    for label in np.unique(labels):
        if not label:continue
        y,x=np.unravel_index(np.flatnonzero(labels.ravel()==label)[0],z.shape)
        locations.append((y,x))
    # Marker IDs use geographic order, independent of intensity ranking.
    locations=sorted(locations)
    markers=np.zeros(z.shape,dtype='int32');rows=[]
    for maximum_id,(y,x) in enumerate(locations,1):
        markers[y,x]=maximum_id
        rows.append({'maximum_id':maximum_id,'lat':float(lat[y]),'lon':float(lon[x]),'intensity_m':float(z[y,x]),'y':y,'x':x})
    if rows:
        regions=watershed(-np.tile(z,(1,3)),markers=np.tile(markers,(1,3)),mask=np.tile(z>0,(1,3)),connectivity=np.ones((3,3)))[:,len(lon):2*len(lon)]
    else:regions=np.zeros(z.shape,dtype='int32')
    return rows,regions


def nearest(candidates,reference):
    if not candidates:return None
    distances=angular_distance(np.array([c['lat'] for c in candidates]),np.array([c['lon'] for c in candidates]),reference['lat'],reference['lon'])
    order=np.argsort(distances,kind='stable');item=dict(candidates[int(order[0])])
    item['distance_from_reference_deg']=float(distances[order[0]])
    item['dlon_from_reference']=float(longitude_difference(item['lon'],reference['lon']))
    item['dlat_from_reference']=float(item['lat']-reference['lat'])
    item['nearest_distance_ratio']=float(distances[order[1]]/max(distances[order[0]],1e-12)) if len(order)>1 else np.inf
    return item


def admissible(point,variant):
    return point is not None and abs(point['dlon_from_reference'])<variant['longitude_threshold'] and abs(point['dlat_from_reference'])<variant['latitude_threshold']


def anchored_track(days,day_index,hw,variant,domain):
    center={'lat':hw['center_lat'],'lon':hw['center_lon']}
    candidates=[c for c in days[day_index] if abs(longitude_difference(c['lon'],center['lon']))<=domain['longitude_half_width'] and abs(c['lat']-center['lat'])<=domain['latitude_half_width']]
    candidates=sorted(candidates,key=lambda c:(-c['intensity_m'],c['lat'],c['lon']))
    attempts=[]
    if day_index<=0 or day_index>=len(days)-1:return None,attempts,'anchor_at_data_boundary'
    for rank,candidate in enumerate(candidates,1):
        before=nearest(days[day_index-1],candidate);after=nearest(days[day_index+1],candidate)
        accepted=admissible(before,variant) and admissible(after,variant)
        attempts.append({'candidate_rank':rank,'candidate':candidate,'before':before,'after':after,'accepted':bool(accepted)})
        if not accepted:continue
        before['search_reference_index']=day_index;after['search_reference_index']=day_index
        path={day_index:dict(candidate),day_index-1:before,day_index+1:after}
        reasons={}
        for direction,start in [(-1,day_index-1),(1,day_index+1)]:
            current=start
            while True:
                target=current+direction
                if target<0 or target>=len(days):reasons[direction]='data_boundary';break
                item=nearest(days[target],path[current])
                if not admissible(item,variant):
                    reasons[direction]='no_positive_maximum' if item is None else 'nearest_maximum_displacement_failed';break
                item['search_reference_index']=current
                path[target]=item;current=target
        return {'path':[(d,path[d]) for d in sorted(path)],'candidate_rank':rank,'backward_stop':reasons[-1],'forward_stop':reasons[1]},attempts,'matched'
    return None,attempts,'no_positive_candidate' if not candidates else 'all_candidates_failed'


def intensity_minima(values):
    """Interior temporal minima; a flat bottom has one midpoint representative."""
    values=np.asarray(values,dtype=float)
    if values.ndim!=1 or not np.isfinite(values).all():
        raise ValueError('Lifecycle intensity must be a finite one-dimensional series')
    edges=np.r_[0,np.flatnonzero(np.diff(values)!=0)+1,len(values)]
    minima=[]
    for first,stop in zip(edges[:-1],edges[1:]):
        last=stop-1
        if first>0 and stop<len(values) and values[first]<values[first-1] and values[last]<values[stop]:
            minima.append({'index':int((first+last)//2),'first':int(first),'last':int(last)})
    return minima


def select_intensity_lifecycle(track,anchor,hw_start,hw_end,cfg):
    """Select the HW-associated minimum-to-minimum (possibly open) interval."""
    path=track['path'];days=np.array([d for d,p in path])
    np.testing.assert_array_equal(np.diff(days),1)
    if not (hw_start<=anchor<=hw_end and days[0]<=anchor<=days[-1]):
        raise ValueError('HW peak must belong to the HW dates and original ridge track')
    values=np.array([p['intensity_m'] for d,p in path])
    minima=intensity_minima(values)
    boundaries=[None]+minima+[None]
    intervals=list(zip(boundaries[:-1],boundaries[1:]))
    # Flat-bottom proximity is measured to the whole plateau, not just its midpoint.
    distances=[max(int(days[m['first']])-anchor,anchor-int(days[m['last']]),0) for m in minima]
    near=[]
    if distances and min(distances)<=cfg['near_minimum_days']:
        near=[m['index'] for m,distance in zip(minima,distances) if distance==min(distances)]
    candidates=[]
    for number,(left,right) in enumerate(intervals):
        # Both adjacent episodes include an entire flat minimum, so an HW peak
        # anywhere on that bottom belongs to either candidate episode.
        first=left['first'] if left else 0
        last=right['last'] if right else len(path)-1
        start,end=int(days[first]),int(days[last])
        peak=first+int(np.argmax(values[first:last+1]))
        touching=[m['index'] for m in [left,right] if m is not None]
        eligible=any(m in touching for m in near) if near else start<=anchor<=end
        candidates.append({'episode_number':number+1,'first':first,'last':last,'start_index':start,'end_index':end,
            'peak_index':int(days[peak]),'peak_intensity_m':float(values[peak]),
            'HW_overlap_days':max(0,min(end,hw_end)-max(start,hw_start)+1),
            'HW_peak_inside':start<=anchor<=end,'left_open':left is None,'right_open':right is None,
            'start_minimum_index':int(days[left['index']]) if left else None,
            'end_minimum_index':int(days[right['index']]) if right else None,
            'eligible':bool(eligible)})
    eligible=[c for c in candidates if c['eligible']]
    # Overlap takes priority at/near a minimum. Ties remain explicit in the audit.
    chosen=min(eligible,key=lambda c:(-c['HW_overlap_days'],-int(c['HW_peak_inside']),abs(c['peak_index']-anchor),c['start_index']))
    overlap_tie=sum(c['HW_overlap_days']==chosen['HW_overlap_days'] for c in eligible)>1
    for candidate in candidates:candidate['selected']=candidate is chosen
    clipped=dict(track)
    clipped['path']=path[chosen['first']:chosen['last']+1]
    if not chosen['left_open']:clipped['backward_stop']='intensity_minimum'
    if not chosen['right_open']:clipped['forward_stop']='intensity_minimum'
    clipped['left_open']=chosen['left_open'];clipped['right_open']=chosen['right_open']
    info={'lifecycle_case':'at_minimum_overlap' if near else 'containing_interval',
        'lifecycle_minimum_count':len(minima),'lifecycle_candidate_count':len(eligible),
        'lifecycle_near_minimum_distance_days':min(distances) if near else np.nan,
        'lifecycle_overlap_tie':overlap_tie,'lifecycle_HW_overlap_days':chosen['HW_overlap_days'],
        'lifecycle_HW_peak_inside':chosen['HW_peak_inside'],
        'episode_left_open':chosen['left_open'],'episode_right_open':chosen['right_open'],
        'episode_start_index':chosen['start_index'],'episode_end_index':chosen['end_index'],
        'episode_start_minimum_index':chosen['start_minimum_index'],'episode_end_minimum_index':chosen['end_minimum_index'],
        'removed_before_days':chosen['first'],'removed_after_days':len(path)-1-chosen['last']}
    return clipped,info,candidates
