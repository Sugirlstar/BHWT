"""Independent year workers: raw Z500 -> daily eddy, cores and full regions."""
from contextlib import ExitStack
from pathlib import Path
import argparse,json,os
import numpy as np
import pandas as pd
from netCDF4 import Dataset,num2date,date2num
import yaml
from S0_ridge_core import identify
ROOT=Path(__file__).resolve().parents[1]
CONFIG = Path(os.environ.get('RIDGE_CONFIG', ROOT/'config/variations/Ridgecentered_global_1980_2025.yaml'))

def year_days(cfg, year):
    start = max(pd.Timestamp(cfg['time']['start']), pd.Timestamp(year, 1, 1))
    end = min(pd.Timestamp(cfg['time']['end']), pd.Timestamp(year, 12, 31))
    if start > end:
        raise ValueError(f'{year} lies outside the configured ridge period')
    return pd.date_range(start, end)


def run(year):
    cfg=yaml.safe_load(CONFIG.read_text());out=Path(cfg['output']['root'])/cfg['output']['directory'];out.mkdir(parents=True,exist_ok=True)
    days = year_days(cfg, year)
    scope=cfg['output']['directory'];target=out/f'objects_{scope}_{year}.nc';tmp=target.with_suffix('.partial.nc')
    rows=[];node=0;offset=0
    with Dataset(tmp,'w') as dst:
        for k,n in [('time',None),('lat',145),('lon',288),('core_pixel',None)]:dst.createDimension(k,n)
        time=dst.createVariable('time','i4',('time',));time.units='days since 1980-01-01';time.calendar='standard'
        latvar=dst.createVariable('lat','f8',('lat',));latvar.units='degrees_north'
        lonvar=dst.createVariable('lon','f8',('lon',));lonvar.units='degrees_east'
        zvar=dst.createVariable('Z500','f4',('time','lat','lon'),zlib=True,complevel=4,chunksizes=(1,145,288));zvar.units='gpm'
        edvar=dst.createVariable('Z500_eddy','f4',zvar.dimensions,zlib=True,complevel=4,chunksizes=(1,145,288));edvar.units='gpm';edvar.definition='daily Z500 minus same-day full-longitude mean at each latitude; no climatology removed'
        labels=dst.createVariable('area_component_id','i4',zvar.dimensions,zlib=True,complevel=4,chunksizes=(1,145,288))
        pixels=dst.createVariable('core_grid_index','i4',('core_pixel',),zlib=True,complevel=4);pixels.definition='flattened lat*288+lon; overlapping core membership retained'
        ti=0
        for month in days.month.unique():
            stamp=f'{year}{month:02d}';files=sorted(Path(cfg['input']['raw_root'],stamp).glob('*hgt-pres-an-ll125.*.nc'))
            if not files:raise FileNotFoundError(stamp)
            with ExitStack() as stack:
                lookup={}
                for file in files:
                    src=stack.enter_context(Dataset(file));v=src[cfg['input']['variable']]
                    assert v.units=='gpm'
                    levels=np.asarray(src['pressure_level'][:]);level=np.flatnonzero(levels==500);assert len(level)==1
                    lat=np.asarray(src['lat'][:]);lon=np.asarray(src['lon'][:]);yo=np.argsort(lat);xo=np.argsort(lon);lat=lat[yo];lon=lon[xo]
                    np.testing.assert_allclose(lat,np.arange(-90,90.01,1.25));np.testing.assert_allclose(lon,np.arange(0,360,1.25))
                    times=num2date(src['time'][:],src['time'].units,only_use_cftime_datetimes=False)
                    for k,t in enumerate(times):
                        date=pd.Timestamp(str(t));assert date not in lookup;lookup[date]=(v,k,int(level[0]),yo,xo)
                latvar[:]=lat;lonvar[:]=lon
                for date in days[days.month == month]:
                    samples=[]
                    for hour in cfg['input']['daily_hours_utc']:
                        stamp_utc = date+pd.Timedelta(hours=hour)
                        if stamp_utc not in lookup:
                            raise ValueError(f'Missing Z500 analysis at {stamp_utc} UTC')
                        v,k,lev,yo,xo=lookup[stamp_utc]
                        sample = np.ma.asarray(v[k,lev],dtype='float64').filled(np.nan)[np.ix_(yo,xo)]
                        missing = np.count_nonzero(~np.isfinite(sample))
                        if missing:
                            raise ValueError(f'{stamp_utc} UTC: {missing} nonfinite Z500 grid cells')
                        samples.append(sample)
                    z=np.mean(samples,axis=0);eddy=z-z.mean(axis=1,keepdims=True)
                    objects,cores,full=identify(eddy,lat,lon,cfg['identification'])
                    for row,core in zip(objects,cores):
                        node+=1;row.update(date=str(date.date()),node_id=node,year=year,time_index=ti,core_start=offset)
                        pixels[offset:offset+len(core)]=core;offset+=len(core);rows.append(row)
                    time[ti]=date2num(date.to_pydatetime(),time.units);zvar[ti]=z;edvar[ti]=eddy;labels[ti]=full;ti+=1
            print(f'{stamp}: {node} daily peaks',flush=True)
        assert ti == len(days)
        dst.configuration=json.dumps(cfg);dst.complete=1
    pd.DataFrame(rows).to_csv(out/f'objects_{scope}_{year}.csv',index=False)
    os.replace(tmp,target)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--year',type=int,required=True);a=p.parse_args();run(a.year)
