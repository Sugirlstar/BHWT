"""Production heatwaves: global/year-round 4-neighbor tracking, then peak-day summer selection."""
import os
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
import sys,json,argparse,hashlib,multiprocessing as mp
from pathlib import Path
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from netCDF4 import Dataset,date2num
from heatwave_core import label_objects,object_statistics,tracking_labels,overlap_links,peak_selection
from common import calendar_days,cell_areas


def init_diagnostics(lat,lon,area,threshold,minimum_area):
    global FIELDS
    FIELDS=lat,lon,area,threshold,minimum_area


def diagnose(task):
    temperature,anomaly,doy=task;lat,lon,area,threshold,minimum_area=FIELDS
    th=threshold[doy-1];labels=label_objects(temperature>th)
    rows,indices=object_statistics(labels,temperature,th,anomaly,lat,lon,area)
    eligible=tracking_labels(labels,rows,minimum_area)
    return labels,eligible,rows,indices


def load_threshold(cfg):
    path=Path(cfg['threshold_file'])
    if path.exists():
        with xr.open_dataset(path) as ds:
            metadata=json.loads(ds.attrs['threshold_configuration'])
            assert metadata=={k:cfg[k] for k in ['input','time','climatology']}
            return ds.threshold.load()
    # Reproducible fallback: same local calendar-day P90 as the verified experiment.
    with xr.open_dataset(cfg['input']['file']) as source:
        t=source[cfg['input']['variable']].sortby('lat').sortby('lon').transpose('time','lat','lon')
        dates=pd.DatetimeIndex(t.time.values);doy=calendar_days(dates);clim=cfg['climatology']
        base=(dates>=clim['baseline_start'])&(dates<=clim['baseline_end'])
        threshold=np.empty((365,len(t.lat),len(t.lon)),dtype='float32')
        for first in range(0,len(t.lat),6):
            values=t.isel(lat=slice(first,first+6)).values
            assert np.isfinite(values).all()
            for day in range(1,366):
                window=(np.arange(day-clim['half_window_days'],day+clim['half_window_days']+1)-1)%365+1
                threshold[day-1,first:first+6]=np.quantile(values[base&np.isin(doy,window)],clim['percentile']/100,axis=0,method=clim['quantile_method'])
        ds=xr.Dataset({'threshold':(('dayofyear','lat','lon'),threshold)},coords={'dayofyear':np.arange(1,366),'lat':t.lat,'lon':t.lon})
        ds.attrs['threshold_configuration']=json.dumps({k:cfg[k] for k in ['input','time','climatology']});ds.threshold.attrs['units']='K'
        path.parent.mkdir(parents=True,exist_ok=True);ds.to_netcdf(path,encoding={'threshold':{'zlib':True,'complevel':4}})
        return ds.threshold.load()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',type=Path,default=Path(__file__).resolve().parents[1]/'config/variations/Heatwave_global_daily_AS_1980_2025.yaml');parser.add_argument('--work-root',type=Path);args=parser.parse_args()
    cfg=yaml.safe_load(args.config.read_text())
    if 'global_tracking_config' in cfg:
        args.config=args.config.resolve().parent/cfg['global_tracking_config'];cfg=yaml.safe_load(args.config.read_text())
    root=args.work_root or Path(cfg['output']['data_root']);scope=cfg['output']['directory'];out=root/scope;out.mkdir(parents=True,exist_ok=True)
    stem=f'heatwave_{scope}_{cfg["output"]["suffix"]}';target=out/f'{stem}.nc';tmp=target.with_suffix('.tmp.nc')
    threshold=load_threshold(cfg);lat=threshold.lat.values;lon=threshold.lon.values
    dates=pd.date_range(cfg['time']['start'],cfg['time']['end']);doy=calendar_days(dates);area=cell_areas(lat,lon,cfg['identification']['earth_radius_km'])
    active={};finished=[];next_track=1;previous=np.zeros(area.shape,dtype='int32');prevrows={};params=cfg['algorithm']
    object_csv=out/f'daily_objects_{scope}.csv';edge_csv=out/f'links_{scope}.csv'
    object_csv.unlink(missing_ok=True);edge_csv.unlink(missing_ok=True)
    edge_columns=['date','previous_date','previous_object_id','object_id','overlap_rate','centroid_distance_km','previous_area_km2','area_km2','previous_centroid_lat','previous_centroid_lon','centroid_lat','centroid_lon','overlap_qualified','distance_qualified','link_eligible','intersection_area_km2','previous_track_id','previous_start','selected','track_id','split_candidate','merge_candidate']
    pd.DataFrame(columns=edge_columns).to_csv(edge_csv,index=False)
    peak_metric=cfg['peak']['metric']
    def finish(tid):
        s=active.pop(tid);s['projected_area_km2']=float(area.ravel()[s.pop('union')].sum())
        s['duration_gt15_days']=s['duration_days']>15;s['duration_gt30_days']=s['duration_days']>30
        s['physical_retained']=s['duration_days']>=params['minimum_duration_days'] and s['projected_area_km2']>=params['minimum_projected_area_km2'] and s['maximum_area_km2']>params['minimum_maximum_daily_area_km2']
        s['hemisphere'],s['summer_selected'],s['season_year']=peak_selection(s['peak_date'],s['peak_centroid_lat'],s['peak_lat'],cfg)
        s['retained']=s['physical_retained'] and s['summer_selected'];s['left_censored']=s['start']==str(dates[0].date());s['right_censored']=s['end']==str(dates[-1].date())
        finished.append(s)
    workers=cfg['processing']['workers']
    with mp.get_context('fork').Pool(workers,initializer=init_diagnostics,initargs=(lat,lon,area,threshold.values,params['minimum_daily_object_area_km2'])) as pool,xr.open_dataset(cfg['input']['file']) as td,xr.open_dataset(cfg['t2m_anomaly_file']) as ad,Dataset(tmp,'w') as nc:
        t=td[cfg['input']['variable']].sortby('lat').sortby('lon').transpose('time','lat','lon')
        anomaly=ad.t2m_anomaly.sortby('lat').sortby('lon').transpose('time','lat','lon').load()
        print('Daily anomaly field loaded once',flush=True)
        for field in [t,anomaly]:
            np.testing.assert_array_equal(field.time.values,dates.values);np.testing.assert_array_equal(field.lat,lat);np.testing.assert_array_equal(field.lon,lon)
        if t.attrs.get('units') not in ['K','kelvin','Kelvin']:raise ValueError('Expected kelvin')
        for name,size in [('time',len(dates)),('lat',len(lat)),('lon',len(lon)),('dayofyear',365)]:nc.createDimension(name,size)
        v=nc.createVariable('time','f8',('time',));v.units='days since 1980-01-01';v.calendar='standard';v[:]=date2num(dates.to_pydatetime(),v.units,v.calendar)
        for name,values in [('lat',lat),('lon',lon),('dayofyear',np.arange(1,366))]:nc.createVariable(name,'f8',(name,))[:]=values
        nc['lat'].units='degrees_north';nc['lon'].units='degrees_east'
        for name in ['object_id','tracking_object_id','track_id','event_id']:nc.createVariable(name,'i4',('time','lat','lon'),zlib=True,complevel=4,chunksizes=(1,len(lat),len(lon)),fill_value=False)
        nc['object_id'].long_name='Global all-year daily 4-neighbor object labels; zero background'
        nc['tracking_object_id'].long_name='Daily objects with area >=50000 km2; original local labels retained'
        nc['track_id'].long_name='Global all-year unfiltered track ID; zero background'
        nc['event_id'].long_name='Retained peak-day NH/SH summer event ID; complete global lifecycle mask'
        nc.createVariable('threshold','f4',('dayofyear','lat','lon'),zlib=True,complevel=4)[:]=threshold.values;nc['threshold'].units='K'
        nc.createVariable('cell_area','f8',('lat','lon'))[:]=area;nc['cell_area'].units='km2'
        nc.configuration=json.dumps(cfg);nc.source='Global heatwave tracking; peak-day summer selection';nc.peak_metric=peak_metric
        day_index=0;buffer=[]
        for month in dates.to_period('M').unique():
            month_dates=dates[dates.to_period('M')==month];tv=t.sel(time=month_dates).values;av=anomaly.sel(time=month_dates).values
            if not np.isfinite(tv).all() or not np.isfinite(av).all():raise ValueError('Missing temperature/anomaly')
            tasks=[(tv[i],av[i],int(doy[day_index+i])) for i in range(len(month_dates))]
            results=pool.map(diagnose,tasks,chunksize=1)
            for (labels,eligible,rows,indices),date in zip(results,month_dates):
                rowsmap={r['object_id']:r for r in rows if r['track_eligible']}
                edges,chosen=overlap_links(previous,eligible,area,prevrows,rowsmap,params['overlap_threshold'],params['maximum_centroid_distance_km'],cfg['identification']['earth_radius_km']) if prevrows else ([],{})
                parent_counts={};child_counts={}
                for e in edges:
                    if not e['link_eligible']:continue
                    parent_counts[e['previous_object_id']]=parent_counts.get(e['previous_object_id'],0)+1;child_counts[e['object_id']]=child_counts.get(e['object_id'],0)+1
                continued=set();mapping=np.zeros(int(labels.max())+1,dtype='int32')
                for row in rows:
                    j=row['object_id'];overlap=np.nan;distance=np.nan
                    if not row['track_eligible']:
                        row.update(date=str(date.date()),track_id=0,track_start='',incoming_overlap_rate=np.nan,incoming_centroid_distance_km=np.nan,split_child=False,merge_child=False)
                        buffer.append(row);continue
                    if j in chosen:
                        tid=prevrows[chosen[j]]['track_id'];continued.add(tid);edge=next(e for e in edges if e['selected'] and e['object_id']==j);overlap=edge['overlap_rate'];distance=edge['centroid_distance_km']
                    else:
                        tid=next_track;next_track+=1;active[tid]=dict(track_id=tid,start=str(date.date()),end=str(date.date()),duration_days=0,maximum_area_km2=0.,union=np.zeros(area.size,dtype=bool),peak_value=-np.inf)
                    s=active[tid];s['end']=str(date.date());s['duration_days']+=1;s['maximum_area_km2']=max(s['maximum_area_km2'],row['area_km2']);s['union'][indices[j]]=True
                    if row[peak_metric]>s['peak_value']:
                        s.update(peak_value=row[peak_metric],peak_mean=row['area_mean_t2m_anomaly_K'],peak_integrated_t2m_anomaly_K_km2=row['area_integrated_t2m_anomaly_K_km2'],peak_date=str(date.date()),peak_lat=row['maximum_t2m_anomaly_lat'],peak_lon=row['maximum_t2m_anomaly_lon'],peak_centroid_lat=row['centroid_lat'],peak_centroid_lon=row['centroid_lon'])
                    mapping[j]=tid
                    row.update(date=str(date.date()),track_id=tid,track_start=s['start'],incoming_overlap_rate=overlap,incoming_centroid_distance_km=distance,split_child=any(e['link_eligible'] and parent_counts.get(e['previous_object_id'],0)>1 for e in edges if e['object_id']==j),merge_child=child_counts.get(j,0)>1);buffer.append(row)
                for tid in sorted({r['track_id'] for r in prevrows.values()}-continued):finish(tid)
                for e in edges:e.update(date=str(date.date()),previous_date=str((date-pd.Timedelta(days=1)).date()),track_id=rowsmap[e['object_id']]['track_id'],split_candidate=e['link_eligible'] and parent_counts.get(e['previous_object_id'],0)>1,merge_candidate=e['link_eligible'] and child_counts.get(e['object_id'],0)>1)
                if edges:pd.DataFrame(edges)[edge_columns].to_csv(edge_csv,mode='a',index=False,header=False)
                nc['object_id'][day_index]=labels;nc['tracking_object_id'][day_index]=eligible;nc['track_id'][day_index]=mapping[eligible];previous=eligible;prevrows=rowsmap;day_index+=1
            pd.DataFrame(buffer).to_csv(object_csv,mode='a',index=False,header=not object_csv.exists());buffer=[]
            if month.month==12:print(f'{scope}: {month}; global tracks={next_track-1}',flush=True)
        for tid in sorted(list(active)):finish(tid)
        tracks=pd.DataFrame(finished).sort_values('track_id').reset_index(drop=True);tracks['event_id']=0
        good=tracks.retained;tracks.loc[good,'event_id']=np.arange(1,int(good.sum())+1)
        lookup=np.zeros(next_track,dtype='int32');lookup[tracks.track_id]=tracks.event_id
        for first in range(0,len(dates),31):nc['event_id'][first:first+31]=lookup[nc['track_id'][first:first+31]]
        nc.event_count=int(good.sum());nc.track_count=len(tracks);nc.complete=1
    tmp.replace(target);tracks.to_csv(out/f'tracks_{scope}.csv',index=False);tracks[good].to_csv(target.with_suffix('.csv'),index=False)
    enriched=object_csv.with_suffix('.tmp.csv');enriched.unlink(missing_ok=True)
    for chunk in pd.read_csv(object_csv,chunksize=100000,dtype={'track_start':str},float_precision='round_trip'):
        chunk['event_id']=lookup[chunk.track_id.to_numpy()];chunk.to_csv(enriched,mode='a',index=False,header=not enriched.exists())
    enriched.replace(object_csv)
    # Both hemisphere masks retain the GLOBAL latitude range and full lifecycles.
    with xr.open_dataset(target) as source:
        for hemi,selection in cfg['selection'].items():
            hscope=selection['directory'];hout=root/hscope;hout.mkdir(parents=True,exist_ok=True)
            htracks=tracks[(tracks.hemisphere==hemi)&tracks.summer_selected]
            htracks.to_csv(hout/f'tracks_{hscope}.csv',index=False)
            htracks[htracks.retained].to_csv(hout/f'heatwave_{hscope}_{cfg["output"]["suffix"]}.csv',index=False)
            hlookup=np.zeros(next_track,dtype='int32');hlookup[htracks.track_id]=htracks.track_id
            hpath=hout/f'heatwave_{hscope}_{cfg["output"]["suffix"]}.nc'
            with Dataset(target) as src,Dataset(hpath,'w') as dest:
                for name,dim in src.dimensions.items():dest.createDimension(name,len(dim))
                for name,v in src.variables.items():
                    opts=dict(zlib=True,complevel=4,chunksizes=(1,len(lat),len(lon))) if v.dimensions==('time','lat','lon') else {}
                    w=dest.createVariable(name,v.dtype,v.dimensions,fill_value=False,**opts)
                    for attr in v.ncattrs():
                        if attr!='_FillValue':w.setncattr(attr,v.getncattr(attr))
                    if name in ['track_id','event_id']:
                        for first in range(0,len(dates),31):
                            raw=src['track_id'][first:first+31];w[first:first+31]=hlookup[raw] if name=='track_id' else lookup[hlookup[raw]]
                    elif 'time' in v.dimensions:
                        for first in range(0,len(dates),31):w[first:first+31]=v[first:first+31]
                    else:w[:]=v[:]
                for attr in src.ncattrs():dest.setncattr(attr,src.getncattr(attr))
                dest.event_count=int(htracks.retained.sum());dest.track_count=len(htracks);dest.global_track_count=len(tracks);dest.hemisphere=hemi;dest.selection='Peak-day latitude/month; masks and tracks not clipped at hemisphere/season boundaries'
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(__file__),Path(__file__).with_name('heatwave_core.py'),args.config]}
    (out/f'provenance_{scope}.json').write_text(json.dumps(dict(config=cfg,sha256=hashes,event_count=int(good.sum()),track_count=len(tracks),threshold_reused_exactly=True),indent=2))
    print(f'COMPLETE global: {int(good.sum())} peak-summer events / {len(tracks)} tracks',flush=True)

if __name__=='__main__':main()
