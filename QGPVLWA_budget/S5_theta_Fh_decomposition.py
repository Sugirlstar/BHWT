"""Save six-hourly theta decomposition and daily Fh1/Fh2, with exact reconstruction checks."""
from theta_Fh_common import *
import argparse,multiprocessing as mp
from concurrent.futures import ProcessPoolExecutor
from netCDF4 import date2index


def original_daily(day,name):
    p=Path(CFG['input']['original_budget_root'])/f"{name}_{CFG['input']['original_period']}.nc"
    with Dataset(p) as ds:
        i=int(date2index(pd.Timestamp(day).to_pydatetime(),ds['time'],select='exact'))
        return np.ma.asarray(ds[name][i],dtype='float64').filled(np.nan)


def calculate_day(day):
    day=str(pd.Timestamp(day).date());target=state_path(day);target.parent.mkdir(parents=True,exist_ok=True);fp=fingerprint()
    if target.exists():
        with Dataset(target) as d:
            if getattr(d,'complete',0)==1 and d.fingerprint==fp:return {'day':day,'reused':True,'path':str(target)}
        raise ValueError(f'Stale/incomplete final output: {target}')
    with Dataset(clim_path(pd.Timestamp(day).month)) as ds:
        if ds.complete!=1 or ds.fingerprint!=fp:raise ValueError('Incompatible theta climatology')
        ii=np.flatnonzero(np.asarray(ds['dayofyear'][:])==doy(day))
        if len(ii)!=1:raise ValueError('Missing calendar-day climatology')
        theta_clim=np.asarray(ds['theta_clim'][int(ii[0])],dtype='float64')
    data,pressure=read_fields(day,['U','V','T']);tmp=target.with_suffix('.tmp.nc')
    daily={name:np.zeros((len(HEIGHT),len(LAT),len(LON)) if not name.endswith('column') else (len(LAT),len(LON))) for name in ['Fh1_div','Fh2_div','Fh1_div_column','Fh2_div_column']}
    total_div=np.zeros((len(HEIGHT),len(LAT),len(LON)));total_column=np.zeros((len(LAT),len(LON)))
    errors={'theta_identity_max_K':0.,'snapshot_Fh_identity_max':0.,'snapshot_column_identity_max':0.}
    with Dataset(tmp,'w') as dst:
        add_coordinates(dst,pd.date_range(day,periods=4,freq='6h'),full=True,inner=True)
        state={}
        for name in ['theta_prime','delta_theta','theta_clim_minus_tref']:
            state[name]=dst.createVariable(name,'f4',('time','height_full','lat','lon'),zlib=True,complevel=4,chunksizes=(1,1,len(LAT),len(LON)),fill_value=np.float32(np.nan));state[name].units='K'
        state['tref']=dst.createVariable('tref','f8',('time','height_full','lat'),zlib=True,complevel=4,chunksizes=(1,len(Z),len(LAT)),fill_value=np.nan);state['tref'].units='K';state['tref'].long_name='QGPV balanced reference potential temperature, zonally symmetric'
        for hour in range(4):
            fields={n:data[n][hour] for n in ['U','V','T']}
            theta,tref,v,theta0,term1,cos2,sin2=reference_snapshot(fields,pressure)
            prime=theta-tref[:,:,None];delta=theta-theta_clim;base=theta_clim-tref[:,:,None]
            err=float(np.nanmax(np.abs(prime-(delta+base))));errors['theta_identity_max_K']=max(errors['theta_identity_max_K'],err)
            np.testing.assert_allclose(prime,delta+base,rtol=0,atol=CFG['validation']['theta_identity_atol_K'],equal_nan=True)
            # All three calls use the same v, static stability and reference-domain mask.
            full,fullcol=fh_operator(v,prime,theta0,term1,cos2,sin2,tref)
            f1,c1=fh_operator(v,delta,theta0,term1,cos2,sin2,tref)
            f2,c2=fh_operator(v,base,theta0,term1,cos2,sin2,tref)
            for actual,want,key in [(f1+f2,full,'snapshot_Fh_identity_max'),(c1+c2,fullcol,'snapshot_column_identity_max')]:
                np.testing.assert_allclose(actual,want,rtol=CFG['validation']['Fh_identity_rtol'],atol=CFG['validation']['Fh_identity_atol'],equal_nan=True)
                errors[key]=max(errors[key],float(np.nanmax(np.abs(actual-want))))
            for name,a in [('Fh1_div',f1),('Fh2_div',f2),('Fh1_div_column',c1),('Fh2_div_column',c2)]:daily[name]+=a/4
            total_div+=full/4;total_column+=fullcol/4
            for name,a in [('theta_prime',prime),('delta_theta',delta),('theta_clim_minus_tref',base),('tref',tref)]:state[name][hour]=a
            print(f'{day} {hour*6:02d} UTC reference/decomposition done',flush=True)
        olddiv=original_daily(day,'Fh_div');oldcol=original_daily(day,'Fh_div_column')
        for a,b,key in [(total_div,olddiv,'original_Fh_max_abs_difference'),(total_column,oldcol,'original_column_max_abs_difference')]:
            np.testing.assert_allclose(a,b,rtol=CFG['validation']['original_daily_Fh_rtol'],atol=CFG['validation']['original_daily_Fh_atol'],equal_nan=True)
            errors[key]=float(np.nanmax(np.abs(a-b)))
        for name,a in daily.items():
            dims=('lat','lon') if name.endswith('column') else ('height','lat','lon')
            chunks=(len(LAT),len(LON)) if name.endswith('column') else (1,len(LAT),len(LON))
            vv=dst.createVariable(name,'f4',dims,zlib=True,complevel=4,chunksizes=chunks,fill_value=np.float32(np.nan));vv[:]=a;vv.units='m s-2';vv.cell_methods='time: mean (four independently diagnosed six-hour samples)'
        dst.fingerprint=fp;dst.daily_date=day;dst.complete=1;dst.validation=json.dumps(errors)
        dst.climatology_file=str(clim_path(pd.Timestamp(day).month));dst.climatology_doy=doy(day)
        dst.definition='theta_prime=theta-tref; delta_theta=theta-theta_clim; theta_clim_minus_tref=theta_clim-tref; Fh1/Fh2 use original operator, instantaneous v and stability, common reference mask'
        dst.reference_domain='same as original budget; reference-state NaNs near equator preserved'
        dst.boundary_note='49 state levels include original 0/48km boundary approximations; Fh 3D tendencies use only 47 interior levels; column preserves separate lower-boundary formula'
        dst.storage_note='state float32; tref/climatology float64; exact identities verified in float64 before storage'
    tmp.replace(target);return {'day':day,'reused':False,'path':str(target),**errors}


def main():
    p=argparse.ArgumentParser();p.add_argument('--year',type=int);p.add_argument('--date');p.add_argument('--workers',type=int,default=16);a=p.parse_args()
    if a.date:
        print(json.dumps(calculate_day(a.date),indent=2),flush=True);return
    if a.year not in range(1980,2026) or a.workers<1:p.error('Provide --year 1980..2025 and positive workers')
    days=pd.date_range(f'{a.year}-01-01',f'{a.year}-12-31').strftime('%Y-%m-%d').tolist();results=[]
    with ProcessPoolExecutor(max_workers=a.workers,mp_context=mp.get_context('spawn')) as pool:
        for result in pool.map(calculate_day,days,chunksize=1):results.append(result);print('SAVED',result['day'],flush=True)
    if len(results)!=len(days):raise ValueError('Incomplete year')
    report={'year':a.year,'status':'complete','fingerprint':fingerprint(),'days':len(days),'results':results}
    STATE.mkdir(parents=True,exist_ok=True);(STATE/f'year{a.year}_complete.json').write_text(json.dumps(report,indent=2));print(f'Year {a.year} complete: {len(days)} days',flush=True)

if __name__=='__main__':main()
