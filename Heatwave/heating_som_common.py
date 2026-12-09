"""Settings and transparent profile averaging for process-specific heating SOM."""
from pathlib import Path
import argparse
import numpy as np
import yaml
ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'config/variations/Heatwave_heating_SOM3x4.yaml'
PROCESSES=['VDF','convective','large_scale_condensation','radiative']


def settings(year=False):
    p=argparse.ArgumentParser()
    p.add_argument('--config',type=Path,default=DEFAULT)
    if year:p.add_argument('--year',type=int,required=True)
    a=p.parse_args();c=yaml.safe_load(a.config.read_text());return a,c


def catalogues(cfg):
    # Production heating analysis uses only the >=1e6 km2 HW catalogue.
    for hemi,season in [('NH','MJJAS'),('SH','NDJFM')]:
        path=ROOT/f'config/variations/Heatwave_{hemi}_daily_{season}_1980_2025.yaml'
        heat=yaml.safe_load(path.read_text())
        yield hemi,'1e6',heat,heat['output']['directory'],'heating_area1e6km2_som3x4'


def region_indices(mask,anomaly):
    indices=np.flatnonzero(mask)
    if not np.isfinite(anomaly.ravel()[indices]).all():raise ValueError('Missing T2m anomaly in event footprint')
    count=max(1,int(np.ceil(.25*len(indices))))
    order=np.argsort(-anomaly.ravel()[indices],kind='stable')
    return [indices,indices[order[:count]]]


def average_profiles(daily,valid,indices,area):
    # daily=(5,pressure,lat,lon); support identical for all processes.
    levels=daily.shape[1]
    support=valid.reshape(levels,-1)[:,indices]
    weights=area.ravel()[indices][None,:]*support
    denominator=weights.sum(axis=1)
    raw=daily.reshape(5,levels,-1)[:,:,indices]
    numerator=(np.where(support[None,:,:],raw,0)*weights[None,:,:]).sum(axis=-1)
    profile=np.full((5,levels),np.nan)
    np.divide(numerator,denominator,out=profile,where=denominator>0)
    result=np.stack([profile[0],profile[1],profile[2],profile[3]+profile[4]])*86400
    return result,denominator/area.ravel()[indices].sum()
