"""Independent global algorithm validation, then case validation after both plot jobs."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from netCDF4 import Dataset
from scipy import ndimage
from PIL import Image
# Trusted, locally generated full-lifecycle figures can exceed Pillow's photo limit.
Image.MAX_IMAGE_PIXELS=None


def algorithm(cfg,root):
    scope=cfg['output']['directory'];data=root/scope;stem=f'heatwave_{scope}_{cfg["output"]["suffix"]}';params=cfg['algorithm']
    tracks=pd.read_csv(data/f'tracks_{scope}.csv',float_precision='round_trip').sort_values('track_id').set_index('track_id');events=tracks[tracks.retained]
    np.testing.assert_array_equal(tracks.index,np.arange(1,len(tracks)+1));n=len(tracks)+1
    physical=(tracks.duration_days>=params['minimum_duration_days'])&(tracks.projected_area_km2>=params['minimum_projected_area_km2'])&(tracks.maximum_area_km2>params['minimum_maximum_daily_area_km2'])
    position=tracks.peak_centroid_lat if cfg['peak']['hemisphere_position']=='centroid' else tracks.peak_lat
    expected_hemi=np.where(np.isfinite(position),np.where(position>=0,'NH','SH'),'UNDEFINED');np.testing.assert_array_equal(tracks.hemisphere,expected_hemi)
    peakmonths=pd.to_datetime(tracks.peak_date).dt.month;summer=np.zeros(len(tracks),bool)
    for h,selection in cfg['selection'].items():summer|=(tracks.hemisphere==h)&peakmonths.isin(selection['months'])
    np.testing.assert_array_equal(tracks.physical_retained,physical);np.testing.assert_array_equal(tracks.summer_selected,summer);np.testing.assert_array_equal(tracks.retained,physical&summer)
    assert tracks.duration_gt15_days.eq(tracks.duration_days>15).all() and tracks.duration_gt30_days.eq(tracks.duration_days>30).all()
    counts=np.zeros(n,dtype=int);first=np.full(n,10**9,dtype=int);last=np.full(n,-10**9,dtype=int);maxpeak=np.full(n,-np.inf);maxdaily=np.zeros(n)
    samples=[];nobjects=0;undefined=0;area_excluded=0
    metric=cfg['peak']['metric']
    for chunk in pd.read_csv(data/f'daily_objects_{scope}.csv',chunksize=100000,dtype={'track_start':str},float_precision='round_trip'):
        assert not chunk.duplicated(['date','object_id']).any()
        expected_eligible=chunk.area_km2>=params['minimum_daily_object_area_km2']
        np.testing.assert_array_equal(chunk.track_eligible,expected_eligible);np.testing.assert_array_equal(chunk.track_id>0,expected_eligible)
        assert not chunk[chunk.track_id>0].duplicated(['date','track_id']).any()
        assert chunk.loc[~expected_eligible,'event_id'].eq(0).all();area_excluded+=int((~expected_eligible).sum())
        assert (chunk.area_km2>0).all() and (chunk.intensity_K_km2>0).all()
        tracked=chunk[expected_eligible]
        tid=tracked.track_id.to_numpy();day=(pd.to_datetime(tracked.date).astype('int64')//86400000000000).to_numpy();values=tracked[metric].to_numpy()
        np.add.at(counts,tid,1);np.minimum.at(first,tid,day);np.maximum.at(last,tid,day);np.maximum.at(maxpeak,tid,values);np.maximum.at(maxdaily,tid,tracked.area_km2)
        expected=tracks.event_id.reindex(tid).to_numpy();np.testing.assert_array_equal(tracked.event_id,expected)
        np.testing.assert_allclose(chunk.area_mean_t2m_anomaly_K*chunk.area_km2,chunk.area_integrated_t2m_anomaly_K_km2,rtol=1e-10)
        nobjects+=len(chunk);undefined+=int((~chunk.centroid_defined).sum());samples.extend(chunk.sample(min(2,len(chunk)),random_state=42).to_dict('records'))
    np.testing.assert_array_equal(counts[1:],tracks.duration_days)
    startdays=(pd.to_datetime(tracks.start).astype('int64')//86400000000000).to_numpy();enddays=(pd.to_datetime(tracks.end).astype('int64')//86400000000000).to_numpy();peakdays=(pd.to_datetime(tracks.peak_date).astype('int64')//86400000000000).to_numpy()
    np.testing.assert_array_equal(first[1:],startdays);np.testing.assert_array_equal(last[1:],enddays);np.testing.assert_array_equal(enddays-startdays+1,counts[1:])
    np.testing.assert_allclose(maxpeak[1:],tracks.peak_value,rtol=1e-12);np.testing.assert_allclose(maxdaily[1:],tracks.maximum_area_km2,rtol=1e-12)
    links=pd.read_csv(data/f'links_{scope}.csv',float_precision='round_trip');chosen=links[links.selected]
    assert not chosen.duplicated(['date','previous_object_id']).any() and not chosen.duplicated(['date','object_id']).any()
    np.testing.assert_allclose(links.overlap_rate,links.intersection_area_km2/np.sqrt(links.previous_area_km2*links.area_km2),rtol=1e-12)
    assert links.previous_area_km2.ge(params['minimum_daily_object_area_km2']).all() and links.area_km2.ge(params['minimum_daily_object_area_km2']).all()
    overlap_ok=links.overlap_rate>=params['overlap_threshold'];distance_ok=np.isfinite(links.centroid_distance_km)&links.centroid_distance_km.le(params['maximum_centroid_distance_km'])
    np.testing.assert_array_equal(links.overlap_qualified,overlap_ok);np.testing.assert_array_equal(links.distance_qualified,distance_ok);np.testing.assert_array_equal(links.link_eligible,overlap_ok&distance_ok)
    assert chosen.link_eligible.all()
    def unit(lat,lon):
        phi=np.deg2rad(lat);lam=np.deg2rad(lon)
        return np.column_stack([np.cos(phi)*np.cos(lam),np.cos(phi)*np.sin(lam),np.sin(phi)])
    u=unit(links.previous_centroid_lat,links.previous_centroid_lon);v=unit(links.centroid_lat,links.centroid_lon)
    distances=cfg['identification']['earth_radius_km']*np.arctan2(np.linalg.norm(np.cross(u,v),axis=1),np.einsum('ij,ij->i',u,v))
    np.testing.assert_allclose(distances,links.centroid_distance_km,rtol=1e-10,atol=1e-8,equal_nan=True)
    assert chosen.previous_track_id.eq(chosen.track_id).all();assert len(chosen)==int((tracks.duration_days-1).sum())
    keep=tracks[tracks.retained];ids=keep.index.to_numpy();lookup=np.r_[0,tracks.event_id.to_numpy()].astype('int32');unions={};maxareas={};projected={};cross=set();maskdays=0
    ends={k:set(v.index) for k,v in keep.groupby('end')};keep_set=set(ids);projection_index={tid:i for i,tid in enumerate(ids)}
    exact_peak=np.full(n,-np.inf);exact_peakday=np.full(n,-10**9,dtype=int)
    projected_path=data/f'projected_masks_{scope}.nc'
    with xr.open_dataset(data/f'{stem}.nc') as ds,xr.open_dataset(cfg['t2m_anomaly_file']) as anomaly_source,Dataset(projected_path.with_suffix('.tmp.nc'),'w') as projected_nc:
        np.testing.assert_array_equal(ds.lat,np.arange(-90,90.01,1.25));assert int(np.sum(ds.lat.values==0))==1
        np.testing.assert_allclose(float(ds.cell_area.sum()),4*np.pi*cfg['identification']['earth_radius_km']**2,rtol=1e-12)
        with xr.open_dataset(cfg['threshold_file']) as base:np.testing.assert_array_equal(ds.threshold,base.threshold)
        for name,size in [('track',len(ids)),('lat',len(ds.lat)),('lon',len(ds.lon))]:projected_nc.createDimension(name,size)
        for name,values in [('track',ids),('lat',ds.lat.values),('lon',ds.lon.values)]:projected_nc.createVariable(name,'f8' if name!='track' else 'i4',(name,))[:]=values
        projected_nc.createVariable('event_id','i4',('track',))[:]=keep.event_id
        pv=projected_nc.createVariable('projected_mask','u1',('track','lat','lon'),zlib=True,complevel=4,chunksizes=(1,len(ds.lat),len(ds.lon)))
        anomaly_field=anomaly_source.t2m_anomaly.sortby('lat').sortby('lon').load()
        temperature_source=xr.open_dataset(cfg['input']['file']);temperature_field=temperature_source[cfg['input']['variable']].sortby('lat').sortby('lon')
        from common import calendar_days
        print('Source anomalies loaded once; validating global masks and exact I peaks from source T/P90',flush=True)
        area=ds.cell_area.values.ravel()
        for begin in range(0,len(ds.time),31):
            block=ds[['object_id','tracking_object_id','track_id','event_id']].isel(time=slice(begin,begin+31)).load();np.testing.assert_array_equal(block.event_id.values,lookup[block.track_id.values]);np.testing.assert_array_equal(block.tracking_object_id.values>0,block.track_id.values>0)
            tanom=anomaly_field.sel(time=block.time).transpose('time','lat','lon').values
            temperatures=temperature_field.sel(time=block.time).transpose('time','lat','lon').values
            thresholds=ds.threshold.values[calendar_days(block.time.values)-1]
            for bi,(date,mask) in enumerate(zip(pd.DatetimeIndex(block.time.values),block.track_id.values)):
                # Recompute every daily integral from source anomalies and saved masks,
                # avoiding decimal CSV read/write roundoff in exact peak/tie checks.
                local=block.object_id.values[bi].ravel();count=int(local.max())+1
                integrals=np.bincount(local,weights=area*tanom[bi].ravel(),minlength=count)
                areas=np.bincount(local,weights=area,minlength=count);allowed=areas>=params['minimum_daily_object_area_km2'];allowed[0]=False
                np.testing.assert_array_equal(np.where(allowed[local],local,0).reshape(mask.shape),block.tracking_object_id.values[bi])
                local_tracks=np.zeros(count,dtype='int32');local_tracks[local]=mask.ravel()
                np.testing.assert_array_equal(local_tracks[local],mask.ravel())
                values=integrals[1:]
                if metric=='intensity_K_km2':
                    exceedance=(temperatures[bi]-thresholds[bi]).ravel()
                    values=np.bincount(local,weights=area*np.where(local>0,exceedance,0.),minlength=count)[1:]
                if metric=='area_mean_t2m_anomaly_K':values=values/np.bincount(local,weights=area,minlength=count)[1:]
                tids=local_tracks[1:];tracked=tids>0;tids=tids[tracked];values=values[tracked];better=values>exact_peak[tids]
                exact_peak[tids[better]]=values[better];exact_peakday[tids[better]]=int(date.value//86400000000000)
                cross.update(int(t) for t in np.intersect1d(np.unique(mask[ds.lat.values<0]),np.unique(mask[ds.lat.values>0])) if t>0)
                flat=mask.ravel();occupied=np.flatnonzero(flat);order=occupied[np.argsort(flat[occupied],kind='stable')];groups=np.split(order,np.flatnonzero(np.diff(flat[order]))+1) if len(order) else []
                for ix in groups:
                    tid=int(flat[ix[0]])
                    if tid not in keep_set:continue
                    if tid not in unions:unions[tid]=np.zeros(len(area),bool);maxareas[tid]=0.
                    unions[tid][ix]=True;maxareas[tid]=max(maxareas[tid],float(area[ix].sum()));maskdays+=1
                for tid in ends.get(str(date.date()),set()):
                    union=unions.pop(tid);projected[tid]=float(area[union].sum());pv[projection_index[tid]]=union.reshape(len(ds.lat),len(ds.lon))
            if pd.Timestamp(block.time.values[-1]).month==12:print(f'Global source/mask validation through {pd.Timestamp(block.time.values[-1]):%Y-%m-%d}',flush=True)
        assert not unions
        np.testing.assert_array_equal(exact_peak[1:],tracks.peak_value.to_numpy())
        np.testing.assert_array_equal(exact_peakday[1:],peakdays)
        with xr.open_dataset(cfg['input']['file']) as td:
            raw=td[cfg['input']['variable']].sortby('lat').sortby('lon')
            for sample in samples:
                date=pd.Timestamp(sample['date']);labels=ds.object_id.sel(time=date).values;doy=date.dayofyear-int(date.is_leap_year and date.month>2)
                if date.month==2 and date.day==29:doy=59
                temperature=raw.sel(time=date).values;threshold=ds.threshold.sel(dayofyear=doy).values;np.testing.assert_array_equal(labels>0,temperature>threshold)
                mask=labels==sample['object_id'];iy,ix=np.where(mask);excess=(temperature-threshold)[mask].astype('float64');areas=ds.cell_area.values[mask]
                np.testing.assert_allclose(areas.sum(),sample['area_km2'],rtol=1e-12);np.testing.assert_allclose(np.dot(areas,excess),sample['intensity_K_km2'],rtol=1e-10)
                phi=np.deg2rad(ds.lat.values[iy]);lam=np.deg2rad(ds.lon.values[ix]);v=np.average(np.column_stack([np.cos(phi)*np.cos(lam),np.cos(phi)*np.sin(lam),np.sin(phi)]),axis=0,weights=excess)
                if sample['centroid_defined']:
                    np.testing.assert_allclose(np.rad2deg(np.arctan2(v[2],np.hypot(v[0],v[1]))),sample['centroid_lat'],atol=1e-9)
                    assert abs((np.rad2deg(np.arctan2(v[1],v[0]))-sample['centroid_lon']+180)%360-180)<1e-9
                np.testing.assert_allclose(temperature[mask].max(),sample['maximum_temperature_K'],rtol=1e-12)
                # Independent 4-neighbor components; only same-row seam unions allowed.
                pieces,nc=ndimage.label(mask,ndimage.generate_binary_structure(2,1));parent=list(range(nc+1))
                def component_root(i):
                    while parent[i]!=i:i=parent[i]
                    return i
                for y in range(len(ds.lat)):
                    a,b=pieces[y,0],pieces[y,-1]
                    if a and b:parent[component_root(b)]=component_root(a)
                assert len({component_root(i) for i in range(1,nc+1)})==1
        for edge in links.sample(min(50,len(links)),random_state=42).itertuples():
            pm=ds.object_id.sel(time=edge.previous_date).values==edge.previous_object_id;cm=ds.object_id.sel(time=edge.date).values==edge.object_id;cell=ds.cell_area.values
            np.testing.assert_allclose(cell[pm&cm].sum()/np.sqrt(cell[pm].sum()*cell[cm].sum()),edge.overlap_rate,rtol=1e-12)
    projected_path.with_suffix('.tmp.nc').replace(projected_path)
    for tid,row in keep.iterrows():np.testing.assert_allclose([projected[tid],maxareas[tid]],[row.projected_area_km2,row.maximum_area_km2],rtol=1e-12)
    hemis={}
    for h,selection in cfg['selection'].items():
        hscope=selection['directory'];hd=root/hscope;ht=tracks[(tracks.hemisphere==h)&tracks.summer_selected];expected=ht[ht.retained]
        actual=pd.read_csv(hd/f'heatwave_{hscope}_{cfg["output"]["suffix"]}.csv');np.testing.assert_array_equal(actual.event_id,expected.event_id)
        with xr.open_dataset(hd/f'heatwave_{hscope}_{cfg["output"]["suffix"]}.nc') as hds:np.testing.assert_array_equal(hds.lat,np.arange(-90,90.01,1.25))
        hemis[h]=dict(retained_events=len(expected),peak_summer_tracks=len(ht),tracks_gt15=int((expected.duration_days>15).sum()),tracks_gt30=int((expected.duration_days>30).sum()),raw_tracks_gt15=int((ht.duration_days>15).sum()),raw_tracks_gt30=int((ht.duration_days>30).sum()),retained_cross_equator_tracks=len(set(expected.index)&cross))
    report=dict(status='PASS',scope=scope,global_tracks=len(tracks),daily_objects=nobjects,retained_events=len(events),hemispheres=hemis,undefined_centroids=undefined,cross_equator_tracks=len(cross),selected_links=len(chosen),independent_daily_object_samples=len(samples),independent_overlap_samples=min(50,len(links)),area_excluded_objects=area_excluded,overlap_pass_distance_rejected=int((links.overlap_qualified&~links.distance_qualified).sum()),overlap_metric='geometric_mean',maximum_centroid_distance_km=params['maximum_centroid_distance_km'],all_retained_and_long_projected_areas_recomputed=True,validated_track_masks=maskdays,threshold_identical_to_baseline=True,peak_metric=metric,all_peak_days_recomputed_from_source_temperature_and_threshold=True)
    (data/f'validation_{scope}.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2),flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True);p.add_argument('--work-root',type=Path)
    args=p.parse_args();cfg=yaml.safe_load(args.config.read_text())
    if 'global_tracking_config' in cfg:cfg=yaml.safe_load((args.config.resolve().parent/cfg['global_tracking_config']).read_text())
    algorithm(cfg,args.work_root or Path(cfg['output']['data_root']))

if __name__=='__main__':main()
