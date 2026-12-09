"""Paired peak/end heating on a fixed peak footprint and a fixed 5-degree circle."""
import os
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[key]='1'
import argparse
from pathlib import Path
from contextlib import ExitStack
import sys,json
import numpy as np
import pandas as pd
import xarray as xr
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'Heatwave'))
from heating_som_common import average_profiles,PROCESSES

CONFIG=ROOT/'config/variations/HWcentered_fourclasses_peak_end_heating.yaml'
TAG='som2x3_fourclasses_heating_peak_end'


def circle_indices(lat,lon,lat0,lon0,radius=5):
    yy,xx=np.meshgrid(np.deg2rad(lat),np.deg2rad(lon),indexing='ij')
    cosine=np.sin(yy)*np.sin(np.deg2rad(lat0))+np.cos(yy)*np.cos(np.deg2rad(lat0))*np.cos(xx-np.deg2rad(lon0))
    return np.flatnonzero(cosine>=np.cos(np.deg2rad(radius))-1e-12)


def global_areas(lat,lon):
    edges=np.clip(np.r_[lat[0]-.625,(lat[:-1]+lat[1:])/2,lat[-1]+.625],-90,90)
    return 6371.**2*np.diff(np.sin(np.deg2rad(edges)))[:,None]*np.deg2rad(1.25)*np.ones((1,len(lon)))


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--year',required=True,type=int);parser.add_argument('--config',type=Path,default=CONFIG)
    args=parser.parse_args();cfg=yaml.safe_load(args.config.read_text())
    heating=yaml.safe_load((ROOT/'config/variations'/cfg['heating_config']).read_text())
    lat=np.arange(-90,90.01,1.25);lon=np.arange(0,360,1.25);area=global_areas(lat,lon)
    groups=[];requests={}
    for hemi,season in [('NH','MJJAS'),('SH','NDJFM')]:
        hc=yaml.safe_load((ROOT/'config/variations'/cfg['input'][hemi+'_heatwave_config']).read_text())
        scope=hc['output']['directory'];out=Path(cfg['output']['root'])/scope
        table=pd.read_csv(out/'som2x3_fourclasses_lonpm30_latpm20_lag4_events.csv')
        hwfolder=Path(hc['output']['data_root'])/scope;stem=f"heatwave_{scope}_{hc['output']['suffix']}"
        catalogue=pd.read_csv(hwfolder/f'{stem}.csv')
        table=table.merge(catalogue[['event_id','end']],on='event_id',validate='one_to_one')
        table=table[table.peak_date.str.startswith(str(args.year))].reset_index(drop=True)
        if not len(table):raise ValueError('No annual events; expected complete catalogue coverage')
        target=out/f'{TAG}_year{args.year}.nc'
        if target.exists():
            with xr.open_dataset(target) as cached:np.testing.assert_array_equal(cached.event,table.event_id)
            print(f'Reusing {target}',flush=True);continue
        group={'table':table,'out':out,'hemi':hemi,'profiles':np.full((len(table),2,2,4,45),np.nan),'coverage':np.full((len(table),2,2,45),np.nan),'count':np.zeros((len(table),2),int)}
        gi=len(groups);groups.append(group)
        with xr.open_dataset(hwfolder/f'{stem}.nc') as ds:
            ids=ds.event_id.sel(time=str(args.year)).load()
            yi=pd.Index(lat).get_indexer(ds.lat.values);xi=pd.Index(lon).get_indexer(ds.lon.values)
            if (yi<0).any() or (xi<0).any():raise ValueError('HW/global grid mismatch')
            for index,row in table.iterrows():
                mask=np.zeros(area.shape,bool);mask[np.ix_(yi,xi)]=ids.sel(time=row.peak_date).values==row.event_id
                footprint=np.flatnonzero(mask)
                circle=circle_indices(lat,lon,row.center_lat,row.center_lon,cfg['heating_composite']['radius_angular_degrees'])
                regions=[footprint,circle]
                if not all(len(r) for r in regions):raise ValueError('Empty region')
                group['count'][index]=[len(r) for r in regions]
                for di,date in enumerate([row.peak_date,row.end]):requests.setdefault(date,[]).append((gi,index,di,regions))
    if not groups:return
    for month in sorted({date[:7] for date in requests}):
        with ExitStack() as stack:
            arrays=[]
            for variable in heating['input']['variables']:
                files=sorted(Path(heating['input']['heating_root']).glob(variable['pattern'].format(month=month.replace('-',''))))
                if not files:raise FileNotFoundError(str(variable)+' '+month)
                parts=[stack.enter_context(xr.open_dataset(p))[variable['name']] for p in files]
                field=xr.concat(parts,dim='time').sortby('time').sortby('lat').sortby('lon').sortby('pressure_level',ascending=False)
                if field.attrs.get('units')!='K s-1':raise ValueError('Heating must be K/s')
                np.testing.assert_array_equal(field.lat,lat);np.testing.assert_array_equal(field.lon,lon)
                if arrays:np.testing.assert_array_equal(field.pressure_level,arrays[0].pressure_level)
                arrays.append(field)
            pressure=arrays[0].pressure_level.values
            if len(pressure)!=45:raise ValueError('Expected 45 native pressure levels')
            for date in sorted(date for date in requests if date.startswith(month)):
                expected=pd.date_range(date,periods=4,freq='6h');samples=[]
                for field in arrays:
                    part=field.sel(time=expected);np.testing.assert_array_equal(part.time,expected.values)
                    samples.append(part.transpose('time','pressure_level','lat','lon').values)
                raw=np.stack(samples);valid=np.isfinite(raw).all(axis=(0,1))
                daily=np.where(np.isfinite(raw),raw,0).mean(axis=1,dtype='float64')
                for gi,index,di,regions in requests[date]:
                    for ri,indices in enumerate(regions):
                        profile,coverage=average_profiles(daily,valid,indices,area)
                        groups[gi]['profiles'][index,di,ri]=profile;groups[gi]['coverage'][index,di,ri]=coverage
            print(f'Peak/end heating extraction: {args.year} events, {month}',flush=True)
    for g in groups:
        t=g['table']
        result=xr.Dataset({'heating_profile':(('event','day','region','process','pressure_level'),g['profiles']),
            'valid_area_fraction':(('event','day','region','pressure_level'),g['coverage']),
            'region_gridcell_count':(('event','region'),g['count'])},coords={'event':t.event_id.values,'day':['peak','end'],
            'region':['peak_footprint','peak_center_radius5deg'],'process':PROCESSES,'pressure_level':pressure,
            'class_name':('event',t.class_name.values),'peak_date':('event',pd.to_datetime(t.peak_date).values),'end_date':('event',pd.to_datetime(t.end).values)})
        result.heating_profile.attrs['units']='K day-1';result.pressure_level.attrs.update(units='hPa',positive='down')
        result.attrs.update(configuration=json.dumps(cfg),hemisphere=g['hemi'],fixed_regions='Both days use peak-day footprint and peak-day center 5deg spherical circle')
        target=g['out']/f'{TAG}_year{args.year}.nc';temp=target.with_suffix('.tmp.nc');result.to_netcdf(temp);temp.replace(target)
        print(f'Saved {target}',flush=True)


if __name__=='__main__':main()
