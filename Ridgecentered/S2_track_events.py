"""Track all years continuously, select persistent events, save lossless masks."""
import argparse
from pathlib import Path
from contextlib import ExitStack
import json
import numpy as np
import pandas as pd
from netCDF4 import Dataset
import yaml
from S0_ridge_core import link
from S1_identify_year import CONFIG, year_days


def build_event_catalogue(daily, cfg):
    """Use the same peak-day core center used by the tracking links."""
    events=[];lookup={};event_id=0
    min_area = cfg['identification'].get('minimum_daily_area_km2')
    if min_area is not None:
        assert np.isfinite(daily.area_km2).all()
    for tid,group in daily.groupby('track_id',sort=True):
        group=group.sort_values('date');duration=len(group)
        if duration<cfg['identification']['minimum_duration_days']:continue
        if min_area is not None and group.area_km2.min() < min_area:
            continue
        dates=pd.to_datetime(group.date);assert (dates.iloc[-1]-dates.iloc[0]).days+1==duration
        peak=group.loc[group.maximum_eddy_anomaly_gpm.idxmax()];date=pd.Timestamp(peak.date)
        hemi=('NH' if peak.core_centroid_lat>=0 else 'SH') if np.isfinite(peak.core_centroid_lat) else 'unassigned'
        summer=hemi!='unassigned' and date.month in cfg['selection'][hemi]['months']
        season=('DJF' if date.month in [12,1,2] else 'MAM' if date.month in [3,4,5] else 'JJA' if date.month in [6,7,8] else 'SON')
        event_id+=1;lookup[tid]=event_id
        events.append(dict(event_id=event_id,track_id=tid,start=group.date.iloc[0],end=group.date.iloc[-1],duration_days=duration,
            peak_date=peak.date,peak_core_centroid_lat=peak.core_centroid_lat,peak_core_centroid_lon=peak.core_centroid_lon,peak_intensity_gpm=peak.maximum_eddy_anomaly_gpm,
            peak_full_area_centroid_lat=peak.centroid_lat,peak_full_area_centroid_lon=peak.centroid_lon,
            peak_integrated_intensity_gpm_km2=peak.intensity_gpm_km2,maximum_area_km2=group.area_km2.max(),
            hemisphere=hemi,season=season,summer_selected=summer,season_year=date.year+int(hemi=='SH' and date.month>=11),
            left_censored=group.date.iloc[0]==cfg['time']['start'],right_censored=group.date.iloc[-1]==cfg['time']['end']))
    catalogue = pd.DataFrame(events)
    if min_area is not None:
        minimum_areas = daily.loc[daily.track_id.isin(lookup)].groupby('track_id').area_km2.min()
        catalogue['minimum_area_km2'] = catalogue.track_id.map(minimum_areas)
        assert catalogue.minimum_area_km2.ge(min_area).all()
    return catalogue, lookup


def link_historical_objects(cfg, out):
    source_name = cfg.get('historical_objects_config')
    if not source_name:
        return {}
    source = yaml.safe_load((CONFIG.parent/source_name).read_text())
    for key in ('input','resolution','identification'):
        if cfg[key] != source[key]:
            raise ValueError(f'Historical ridge objects use different {key} settings')
    source_scope = source['output']['directory']
    source_root = Path(source['output']['root'])/source_scope
    first = pd.Timestamp(cfg['time']['start'])
    last = min(pd.Timestamp(cfg['time']['end']), pd.Timestamp(source['time']['end']))
    reused = {}
    for year in range(first.year, last.year+1):
        days = year_days(cfg, year)
        if not pd.Timestamp(source['time']['start']) <= days[0] <= days[-1] <= last:
            continue
        for extension in ('csv', 'nc'):
            historical = source_root/f'objects_{source_scope}_{year}.{extension}'
            target = out/f'objects_{out.name}_{year}.{extension}'
            if not historical.is_file():
                raise FileNotFoundError(historical)
            if target.is_symlink() and target.resolve() == historical.resolve():
                continue
            target.symlink_to(historical)
        reused[year] = source
    return reused


def run():
    cfg=yaml.safe_load(CONFIG.read_text());scope=cfg['output']['directory'];out=Path(cfg['output']['root'])/scope
    historical = link_historical_objects(cfg, out)
    allrows=[];prev=[];prevcores=[];last=None;next_track=0;edges_out=[]
    start_year = pd.Timestamp(cfg['time']['start']).year
    end_year = pd.Timestamp(cfg['time']['end']).year
    for year in range(start_year, end_year+1):
        rows=pd.read_csv(out/f'objects_{scope}_{year}.csv');rows['track_id']=0
        with Dataset(out/f'objects_{scope}_{year}.nc') as src:
            assert src.complete==1
            assert json.loads(src.configuration) == historical.get(year, cfg)
            days = year_days(cfg, year)
            expected_time = (days-pd.Timestamp('1980-01-01')).days
            np.testing.assert_array_equal(src['time'][:], expected_time)
            assert pd.to_datetime(rows.date).isin(days).all()
            for date in days:
                indices=rows.index[rows.date.eq(str(date.date()))]
                current=rows.loc[indices].to_dict('records')
                cores=[np.asarray(src['core_grid_index'][int(r['core_start']):int(r['core_start'])+int(r['core_grid_count'])]) for r in current]
                if last is not None:assert date-last==pd.Timedelta(days=1)
                chosen,edges=link(prev,current,prevcores,cores,cfg['identification'])
                for j,r in enumerate(current):
                    if j in chosen:tid=prev[chosen[j]]['track_id']
                    else:next_track+=1;tid=next_track
                    r['track_id']=tid;rows.loc[indices[j],'track_id']=tid
                for i,j,n,d in edges:
                    edge = dict(date=str(date.date()),previous_track_id=prev[i]['track_id'],track_id=current[j]['track_id'],previous_node_id=prev[i]['node_id'],previous_year=prev[i]['year'],node_id=current[j]['node_id'],overlap_gridpoints=n,longitude_displacement_deg=d,selected=chosen.get(j)==i)
                    if cfg['identification'].get('match_peak_height_tiebreak'):
                        edge['peak_height_difference_gpm'] = abs(prev[i]['local_peak_gpm'] - current[j]['local_peak_gpm'])
                    edges_out.append(edge)
                prev=current;prevcores=cores;last=date
        allrows.append(rows);print(f'Tracked {year}; {next_track} tracks',flush=True)
    daily=pd.concat(allrows,ignore_index=True)
    events,lookup=build_event_catalogue(daily,cfg)
    daily['event_id']=daily.track_id.map(lookup).fillna(0).astype(int)
    daily.to_csv(out/f'all_objects_{scope}.csv',index=False)
    retained=daily[daily.event_id>0].copy().sort_values(['date','event_id']).reset_index(drop=True)
    events.to_csv(out/f'events_{scope}.csv',index=False)
    pd.DataFrame(edges_out).to_csv(out/f'links_{scope}.csv',index=False)
    # Indexed-ragged masks retain overlapping area/core memberships exactly.
    target=out/f'event_masks_{scope}.nc';tmp=target.with_suffix('.partial.nc')
    with Dataset(tmp,'w') as dst:
        dst.createDimension('observation',len(retained));dst.createDimension('core_pixel',None);dst.createDimension('area_pixel',None)
        dst.createDimension('lat',145);dst.createDimension('lon',288)
        for key,values in [('lat',np.arange(-90,90.01,1.25)),('lon',np.arange(0,360,1.25))]:dst.createVariable(key,'f8',(key,))[:]=values
        for key in ['event_id','year','node_id']:
            dst.createVariable(key,'i4',('observation',))[:]=retained[key].values
        tv=dst.createVariable('time','i4',('observation',));tv.units='days since 1980-01-01';tv.calendar='standard';tv[:]=(pd.to_datetime(retained.date)-pd.Timestamp('1980-01-01')).dt.days
        for kind in ['core','area']:
            for field in ['start','count']:dst.createVariable(f'{kind}_{field}','i8',('observation',))
            dst.createVariable(f'{kind}_grid_index','i4',(f'{kind}_pixel',),zlib=True,complevel=4)
        offsets={'core':0,'area':0};source=None;opened_year=None
        try:
            for obs,r in enumerate(retained.itertuples()):
                if r.year!=opened_year:
                    if source is not None:source.close()
                    source=Dataset(out/f'objects_{scope}_{r.year}.nc');opened_year=r.year
                core=np.asarray(source['core_grid_index'][r.core_start:r.core_start+r.core_grid_count])
                full=np.asarray(source['area_component_id'][r.time_index]);area=np.flatnonzero(full.ravel()==r.area_component_id)
                if cfg['identification'].get('restrict_core_to_watershed_area'):
                    assert np.isin(core, area, assume_unique=True).all()
                for kind,ix in [('core',core),('area',area)]:
                    start=offsets[kind];dst[f'{kind}_start'][obs]=start;dst[f'{kind}_count'][obs]=len(ix);dst[f'{kind}_grid_index'][start:start+len(ix)]=ix;offsets[kind]+=len(ix)
        finally:
            if source is not None:source.close()
        dst['lat'].units='degrees_north';dst['lon'].units='degrees_east'
        dst.configuration=json.dumps(cfg);dst.ridge_center_definition='core_centroid';dst.mask_definition='Indexed ragged memberships, flat index=lat_index*288+lon_index; overlapping events allowed; observation references event_id and date'
    tmp.replace(target)
    retained['mask_observation']=np.arange(len(retained));retained.to_csv(out/f'event_days_{scope}.csv',index=False)
    for hemi in ['NH','SH']:
        selected=events[events.hemisphere.eq(hemi)&events.summer_selected]
        selected.to_csv(out/f'events_{hemi}_summer_{scope}.csv',index=False)
        retained[retained.event_id.isin(selected.event_id)].to_csv(out/f'event_days_{hemi}_summer_{scope}.csv',index=False)
    report={'ridge_center_definition':'core_centroid','persistent_events':len(events),'summer_counts':events[events.summer_selected].hemisphere.value_counts().to_dict(),'event_days':len(retained),'complete':True,'mask_file':str(target)}
    (out/f'validation_{scope}.json').write_text(json.dumps(report,indent=2));print(report,flush=True)

def rebuild_catalogues():
    cfg = yaml.safe_load(CONFIG.read_text())
    scope = cfg['output']['directory']
    out = Path(cfg['output']['root']) / scope
    days = pd.read_csv(out/f'event_days_{scope}.csv', float_precision='round_trip')
    primary = out/f'events_{scope}.csv'
    old = pd.read_csv(primary, float_precision='round_trip')
    events, _ = build_event_catalogue(days, cfg)
    for key in ['event_id', 'track_id', 'start', 'end', 'duration_days', 'peak_date']:
        pd.testing.assert_series_equal(events[key], old[key], check_dtype=False)
    products = {primary: events}
    for hemisphere in ['NH', 'SH']:
        subset = events[events.hemisphere.eq(hemisphere) & events.summer_selected]
        products[out/f'events_{hemisphere}_summer_{scope}.csv'] = subset
        products[out/f'event_days_{hemisphere}_summer_{scope}.csv'] = days[days.event_id.isin(subset.event_id)]
        print(hemisphere, len(subset), flush=True)
    for path, table in products.items():
        temporary = path.with_suffix('.core.partial.csv')
        table.to_csv(temporary, index=False)
        temporary.replace(path)
    print(f'Published {len(events)} core-centered events using the saved tracks.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--catalogue-only', action='store_true')
    if parser.parse_args().catalogue_only:
        rebuild_catalogues()
    else:
        run()
