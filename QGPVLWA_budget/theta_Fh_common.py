"""Coordinates and raw U/V/T reads for the theta/Fh decomposition."""
import os
os.environ['MPI4PY_RC_INITIALIZE']='0'
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from netCDF4 import Dataset
from metpy.interpolate import log_interpolate_1d
from S1_physics import Z,HEIGHT,H,cal,ref,flux
ROOT=Path(__file__).resolve().parents[1]
CONFIG_PATH=ROOT/'config/variations/QGPVLWA_theta_Fh_decomposition.yaml'
CFG=yaml.safe_load(CONFIG_PATH.read_text())
RAW_PATH=(CONFIG_PATH.parent/CFG['input']['raw_dataset_config']).resolve()
RAW=yaml.safe_load(RAW_PATH.read_text())
LAT=np.arange(-90.,90.01,1.25);LON=np.arange(0.,360.,1.25)
PRESSURE=1000*np.exp(-Z/H)
BASE=Path(CFG['output']['root']);STATE=BASE/CFG['output']['state_scope'];CLIM=BASE/CFG['output']['climatology_scope']
TIME_UNITS='hours since 1980-01-01 00:00:00'

def fingerprint():
    paths=[CONFIG_PATH,RAW_PATH,Path(__file__),ROOT/'QGPVLWA_budget/S4_theta_climatology.py',ROOT/'QGPVLWA_budget/S5_theta_Fh_decomposition.py']
    paths+=sorted((ROOT/'upstream/budget_Merra2_analysis').glob('lwa_qgpv_budget_*.py'))
    return hashlib.sha256(''.join(hashlib.sha256(p.read_bytes()).hexdigest() for p in paths).encode()).hexdigest()

def doy(date):return pd.Timestamp('2000-'+pd.Timestamp(date).strftime('%m-%d')).dayofyear

def clim_path(month):return CLIM/f'theta_clim_month{int(month):02d}.nc'

def state_path(day):
    d=pd.Timestamp(day);return STATE/f'{d.year}'/f'theta_Fh_decomposition_JRA3Q_{d:%Y%m%d}_6hourly_1p25deg_AS.nc'

def read_fields(day,names):
    day=str(pd.Timestamp(day).date());expected=pd.date_range(day,periods=4,freq='6h');fields={};pressure=None
    for name in names:
        spec=next(v for v in RAW['variables'].values() if v['outputname']==name)
        paths=sorted(Path(RAW['input']['root']).glob(spec['file_pattern'].replace('/*/','/'+day[:7].replace('-','')+'/',1)))
        pieces=[]
        for p in paths:
            with xr.open_dataset(p) as ds:
                part=ds[spec['variable']].sel(time=slice(day,day+'T23:59:59'))
                if part.sizes['time']:
                    if part.attrs['units']!=spec['units']:raise ValueError('Unexpected native units')
                    pieces.append(part.load())
        if not pieces:raise FileNotFoundError(f'{day}: {name}')
        a=xr.concat(pieces,dim='time').sortby('time').sortby('lat').sortby('lon').sortby('pressure_level',ascending=False)
        np.testing.assert_array_equal(a.time.values,expected.values);np.testing.assert_array_equal(a.lat,LAT);np.testing.assert_array_equal(a.lon,LON)
        if pressure is None:pressure=a.pressure_level.values
        np.testing.assert_array_equal(a.pressure_level.values,pressure)
        values=np.asarray(a.values,dtype='float64')
        if not np.isfinite(values).all():raise ValueError(f'{day}: missing {name}')
        fields[name]=values
    return fields,pressure

def theta_from_temperature(temperature,pressure):
    t=log_interpolate_1d(PRESSURE,np.asarray(pressure)[:,None,None],temperature,axis=0)
    return t*np.exp((287/1004)*Z[:,None,None]/H)

def add_coordinates(ds,times=None,full=True,inner=False):
    for name,a,unit in [('lat',LAT,'degrees_north'),('lon',LON,'degrees_east')]:
        ds.createDimension(name,len(a));v=ds.createVariable(name,'f8',(name,));v[:]=a;v.units=unit
    if times is not None:
        ds.createDimension('time',len(times));v=ds.createVariable('time','f8',('time',));v.units=TIME_UNITS;v.calendar='proleptic_gregorian';v[:]=(pd.DatetimeIndex(times)-pd.Timestamp('1980-01-01')).total_seconds()/3600
    for dim,a in ([('height_full',Z)] if full else [])+([('height',HEIGHT)] if inner else []):
        ds.createDimension(dim,len(a));v=ds.createVariable(dim,'f8',(dim,));v[:]=a;v.units='m';v.long_name='pseudoheight z=-7000 ln(p/1000 hPa)'
    ds.scale_height_m=H

def reference_snapshot(fields,pressure):
    # Same constants, reference boundaries and solver calls as S1_physics.calculate_snapshot.
    a,r,cp,omega=6.378e6,287.,1004.,7.292e-5;kappa=r/cp;dz=1000.;nz=len(Z);ny=len(LAT);nx=len(LON);mid=ny//2
    dlat,dlon=np.deg2rad([1.25,1.25]);jb=int(round(2.5/1.25));jd=len(LAT[mid:])-jb
    cos2=np.broadcast_to(np.abs(np.cos(np.deg2rad(LAT)))[:,None],(ny,nx));sin2=np.broadcast_to(np.sin(np.deg2rad(LAT))[:,None],(ny,nx))
    cos3=np.broadcast_to(cos2,(nz,ny,nx));sin3=np.broadcast_to(sin2,(nz,ny,nx));dphi=a*dlat*cos2;area=a*a*cos2*dlat*dlon
    (term1,term2,theta0,q,avort,tbar,ubar,sn,ss,tn,ts,u,v,theta,temperature)=cal.qgpv(a,H,omega,kappa,jb,fields['U'],fields['V'],fields['T'],pressure,PRESSURE,Z,nz,LON,LAT,sin3,cos3,cos2,dlat,dlon)
    _,_,_,qref,circulation,fawa,_=cal.lwa_qgpv_cal(a,q,avort,nz,LON,LAT,dphi,area)
    tref=np.full((nz,ny),np.nan)
    for hemi,src,dest,stability,background in [(1,slice(mid,None),slice(mid+jb,None),sn,tn),(2,slice(0,mid+1),slice(0,mid-jb+1),ss,ts)]:
        _,tref[:,dest]=ref.direct_solver(a,r,kappa,H,omega,1,jb,jd,fawa[:,src],ubar[:,src],tbar[:,src],background,qref[:,src],stability,circulation[:,src],Z,dz,nz,LAT,hemi)
    return theta,tref,v,theta0,term1,cos2,sin2

def fh_operator(v,perturbation,theta0,term1,cos2,sin2,valid_reference):
    # Retain the same reference-domain NaNs for both components.
    zero=np.where(np.isfinite(valid_reference),0.,np.nan)
    _,div,column=flux.eddy_heat_flux(7.292e-5,zero,v,perturbation,theta0,cos2,sin2,term1,LAT,LON,np.exp(-Z/H),1000.,len(Z))
    return div,column
