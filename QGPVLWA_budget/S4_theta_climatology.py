"""Full-period, per-calendar-day actual potential-temperature climatology."""
from theta_Fh_common import *
import argparse,calendar

def month_climatology(month):
    path=clim_path(month);path.parent.mkdir(parents=True,exist_ok=True);fp=fingerprint()
    if path.exists():
        with Dataset(path) as ds:
            if getattr(ds,'complete',0)==1 and ds.fingerprint==fp:print('Reused',path,flush=True);return
        raise ValueError('Incomplete/stale climatology')
    n=calendar.monthrange(2000,month)[1];total=np.zeros((n,len(Z),len(LAT),len(LON)));count=np.zeros(n,dtype=int)
    for year in range(1980,2026):
        for day in range(1,calendar.monthrange(year,month)[1]+1):
            date=pd.Timestamp(year,month,day);raw,p=read_fields(date,['T'])
            # Fixed-coordinate linear operations commute: identical to averaging four interpolated theta fields.
            theta=theta_from_temperature(raw['T'].mean(axis=0),p)
            if not np.isfinite(theta).all():raise ValueError('Invalid theta')
            total[day-1]+=theta;count[day-1]+=1
        print(f'Climatology month {month:02d}: {year}',flush=True)
    expected=np.full(n,46);expected[-1]=12 if month==2 else 46;np.testing.assert_array_equal(count,expected)
    tmp=path.with_suffix('.tmp.nc')
    with Dataset(tmp,'w') as ds:
        add_coordinates(ds);ds.createDimension('dayofyear',n);d=ds.createVariable('dayofyear','i2',('dayofyear',));d[:]=[doy(pd.Timestamp(2000,month,i)) for i in range(1,n+1)]
        v=ds.createVariable('theta_clim','f8',('dayofyear','height_full','lat','lon'),zlib=True,complevel=4,chunksizes=(1,1,len(LAT),len(LON)));v.units='K';v[:]=total/count[:,None,None,None]
        ds.createVariable('year_count','i2',('dayofyear',))[:]=count;ds.fingerprint=fp;ds.month=month;ds.complete=1
        ds.definition='1980-2025 equal-year mean of daily four-analysis mean theta; actual theta, no zonal removal, no smoothing; leap day separate; leap-year-2000 calendar index'
    tmp.replace(path);print('Saved',path,flush=True)

def merge():
    CLIM.mkdir(parents=True,exist_ok=True);target=CLIM/'theta_clim_JRA3Q_19800101_20251231_daily_1p25deg_AS.nc';fp=fingerprint()
    with Dataset(target.with_suffix('.tmp.nc'),'w') as dst:
        add_coordinates(dst);dst.createDimension('dayofyear',366);dst.createVariable('dayofyear','i2',('dayofyear',))[:]=np.arange(1,367)
        v=dst.createVariable('theta_clim','f8',('dayofyear','height_full','lat','lon'),zlib=True,complevel=4,chunksizes=(1,1,len(LAT),len(LON)));v.units='K'
        count=dst.createVariable('year_count','i2',('dayofyear',));seen=[]
        for month in range(1,13):
            with Dataset(clim_path(month)) as src:
                if src.fingerprint!=fp or src.complete!=1:raise ValueError('Stale climate shard')
                ids=np.asarray(src['dayofyear'][:],int)-1;v[ids]=src['theta_clim'][:];count[ids]=src['year_count'][:];seen.extend(ids.tolist())
        np.testing.assert_array_equal(sorted(seen),np.arange(366));dst.fingerprint=fp;dst.complete=1
        dst.definition='Calendar month/day groups mapped to leap-year 2000 DOY; February 29 has 12 years, other days 46; no smoothing or zonal removal'
    target.with_suffix('.tmp.nc').replace(target);print(target,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--month',type=int);p.add_argument('--merge',action='store_true');a=p.parse_args()
    if a.merge:merge()
    elif a.month in range(1,13):month_climatology(a.month)
    else:p.error('Provide --month 1..12 or --merge')
