"""Production: periodic daily objects, exceedance spherical centers, geometric-mean overlap and great-circle displacement links."""
import numpy as np
from scipy import ndimage


def label_objects(hot):
    labels,n=ndimage.label(hot,structure=ndimage.generate_binary_structure(2,1))
    parent=np.arange(n+1)
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for y in range(hot.shape[0]):
        for yy in [y]:
            a,b=labels[y,0],labels[yy,-1]
            if a and b:parent[root(b)]=root(a)
    lookup=np.array([root(i) for i in range(n+1)])
    _,compact=np.unique(lookup[labels],return_inverse=True)
    # Background may be absent if the entire domain is hot.
    result=compact.reshape(labels.shape).astype('int32')
    if not np.any(labels==0):result+=1
    return result


def object_statistics(labels,temperature,threshold,anomaly,lat,lon,area):
    flat=labels.ravel();n=int(flat.max());shape=labels.shape
    e=(temperature-threshold).ravel();a=area.ravel();t=temperature.ravel();ta=anomaly.ravel()
    weights=np.where(flat>0,e,0.)
    phi=np.deg2rad(np.broadcast_to(lat[:,None],shape)).ravel()
    lam=np.deg2rad(np.broadcast_to(lon[None,:],shape)).ravel()
    sums=lambda v:np.bincount(flat,weights=v,minlength=n+1)
    areas=sums(a);es=sums(weights)
    x=sums(weights*np.cos(phi)*np.cos(lam));y=sums(weights*np.cos(phi)*np.sin(lam));z=sums(weights*np.sin(phi))
    norm=np.sqrt(x*x+y*y+z*z)
    clat=np.rad2deg(np.arctan2(z,np.hypot(x,y)));clon=np.rad2deg(np.arctan2(y,x))%360
    valid=norm>1e-12*es
    clat[~valid]=np.nan;clon[~valid]=np.nan
    tanom_integral=sums(a*ta)
    intensity=sums(a*np.where(flat>0,e,0.));amean=np.divide(sums(a*ta),areas,out=np.full(n+1,np.nan),where=areas>0)
    maxima=[]
    for values in [t,ta,e]:
        vmax=np.full(n+1,-np.inf);np.maximum.at(vmax,flat,values)
        positions=np.full(n+1,len(flat),dtype=int)
        inds=np.arange(len(flat));good=values==vmax[flat]
        np.minimum.at(positions,flat[good],inds[good])
        maxima.append((vmax,positions))
    occupied=np.flatnonzero(flat);order=occupied[np.argsort(flat[occupied],kind='stable')]
    groups=np.split(order,np.flatnonzero(np.diff(flat[order]))+1) if len(order) else []
    rows=[];indices={}
    for ix in groups:
        j=int(flat[ix[0]]);indices[j]=ix
        row=dict(object_id=j,area_km2=float(areas[j]),centroid_lat=float(clat[j]),centroid_lon=float(clon[j]),centroid_defined=bool(valid[j]),exceedance_sum_K=float(es[j]),intensity_K_km2=float(intensity[j]),area_mean_t2m_anomaly_K=float(amean[j]),area_integrated_t2m_anomaly_K_km2=float(tanom_integral[j]))
        for name,(v,pos) in zip(['temperature','t2m_anomaly','exceedance'],maxima):
            iy,ixx=np.unravel_index(pos[j],shape)
            row.update({f'maximum_{name}_K':float(v[j]),f'maximum_{name}_lat':float(lat[iy]),f'maximum_{name}_lon':float(lon[ixx])})
        rows.append(row)
    return rows,indices


def great_circle_km(lat1,lon1,lat2,lon2,radius=6371.):
    """Shortest surface distance; longitude differences are periodic."""
    if not np.isfinite([lat1,lon1,lat2,lon2]).all():return np.nan
    p1,p2=np.deg2rad([lat1,lat2]);dp=p2-p1
    dl=np.deg2rad((lon2-lon1+180)%360-180)
    a=np.clip(np.sin(dp/2)**2+np.cos(p1)*np.cos(p2)*np.sin(dl/2)**2,0,1)
    return float(2*radius*np.arctan2(np.sqrt(a),np.sqrt(1-a)))


def tracking_labels(labels,rows,minimum_area):
    """Keep original object IDs, but zero entire objects below the area floor."""
    keep=np.zeros(int(labels.max())+1,dtype=bool)
    for row in rows:
        row['track_eligible']=row['area_km2']>=minimum_area
        keep[row['object_id']]=row['track_eligible']
    return np.where(keep[labels],labels,0).astype('int32')


def overlap_links(previous,current,area,previous_rows,current_rows,minimum=.4,maximum_distance_km=2000.,radius=6371.):
    """Record all intersecting eligible-object pairs; select only valid links."""
    p=previous.ravel();c=current.ravel();both=(p>0)&(c>0)
    if not both.any():return [],{}
    pairs,inv=np.unique(np.stack([p[both],c[both]],axis=1),axis=0,return_inverse=True)
    intersections=np.bincount(inv,weights=area.ravel()[both]);edges=[]
    for (i,j),intersection in zip(pairs,intersections):
        pr=previous_rows[int(i)];cr=current_rows[int(j)]
        ratio=float(intersection/np.sqrt(pr['area_km2']*cr['area_km2']))
        distance=great_circle_km(pr['centroid_lat'],pr['centroid_lon'],cr['centroid_lat'],cr['centroid_lon'],radius)
        overlap_ok=ratio>=minimum;distance_ok=np.isfinite(distance) and distance<=maximum_distance_km
        edges.append(dict(previous_object_id=int(i),object_id=int(j),overlap_rate=ratio,centroid_distance_km=distance,intersection_area_km2=float(intersection),previous_area_km2=pr['area_km2'],area_km2=cr['area_km2'],previous_centroid_lat=pr['centroid_lat'],previous_centroid_lon=pr['centroid_lon'],centroid_lat=cr['centroid_lat'],centroid_lon=cr['centroid_lon'],overlap_qualified=bool(overlap_ok),distance_qualified=bool(distance_ok),link_eligible=bool(overlap_ok and distance_ok),previous_track_id=pr['track_id'],previous_start=pr['track_start']))
    edges.sort(key=lambda e:(-e['overlap_rate'],-e['intersection_area_km2'],e['previous_start'],e['previous_track_id'],e['previous_object_id'],e['object_id']))
    usedp=set();usedc=set();chosen={}
    for edge in edges:
        i,j=edge['previous_object_id'],edge['object_id']
        edge['selected']=edge['link_eligible'] and i not in usedp and j not in usedc
        if edge['selected']:usedp.add(i);usedc.add(j);chosen[j]=i
    return edges,chosen


def peak_selection(peak_date, centroid_lat, maximum_lat, cfg):
    """Classify a completed GLOBAL track from peak-day position/month only."""
    from datetime import date
    latitude=centroid_lat if cfg['peak']['hemisphere_position']=='centroid' else maximum_lat
    hemisphere=('NH' if latitude>=0 else 'SH') if np.isfinite(latitude) else 'UNDEFINED'
    day=date.fromisoformat(peak_date)
    summer=hemisphere in cfg['selection'] and day.month in cfg['selection'][hemisphere]['months']
    year=day.year+int(hemisphere=='SH' and day.month>=11)
    return hemisphere,bool(summer),year
