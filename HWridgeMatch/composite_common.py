"""Shared ridge-centered coordinates, weighting, and existing budget vertical grid."""
from pathlib import Path
import argparse,hashlib,json,sys
import numpy as np
import pandas as pd
import xarray as xr
import yaml

ROOT=Path(__file__).resolve().parents[1]
DEFAULT=ROOT/'config/variations/HWridgeMatch_ridgecentered_budget.yaml'
sys.path.insert(0,str(ROOT))
from HWcentered.common import sample_domain
from HWcentered.S7_extract_class_heating import global_areas
sys.path.insert(0,str(ROOT/'QGPVLWA_budget'))
from S1_physics import HEIGHT,WEIGHT,H


def settings(year=False):
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,default=DEFAULT)
    if year:p.add_argument('--year',required=True,type=int)
    args=p.parse_args();cfg=yaml.safe_load(args.config.read_text())
    out=Path(cfg['output']['root'])/cfg['output']['directory'];out.mkdir(parents=True,exist_ok=True)
    return args,cfg,out


def temporal_reference(cfg):
    reference=cfg['alignment'].get('temporal_reference','hw_peak_date')
    if reference not in ['hw_peak_date','hw_end_date']:
        raise ValueError('Unsupported temporal reference')
    return reference


def alignment_label(cfg):
    return 'HW end' if temporal_reference(cfg)=='hw_end_date' else 'HW peak'


def tag(cfg):
    d=cfg['domain'];lag=max(abs(x) for x in cfg['alignment']['day_offsets'])
    alignment='_HWend' if temporal_reference(cfg)=='hw_end_date' else ''
    return f"ridgecentered{alignment}_lonpm{d['longitude_half_width']}_latpm{d['latitude_half_width']}_lag{lag}_{cfg['input']['matching_variant']}"


def group_metadata(cfg):
    groups=[];hemis=[];names=[];labels=[]
    for hemi in ['NH','SH']:
        for name in cfg['selection'][hemi+'_classes']:
            groups.append(f'{hemi}_{name}');hemis.append(hemi);names.append(name)
            labels.append(cfg['selection']['class_display'].get(name,name))
    return groups,hemis,names,labels


def coordinates(cfg):
    groups,hemis,names,labels=group_metadata(cfg);d=cfg['domain'];r=d['resolution_degrees']
    return {'group':groups,'hemisphere':('group',hemis),'hw_class':('group',names),'class_label':('group',labels),
        'lag':np.array(cfg['alignment']['day_offsets'],int),
        'relative_lat':np.arange(-d['latitude_half_width'],d['latitude_half_width']+r/2,r),
        'relative_lon':np.arange(-d['longitude_half_width'],d['longitude_half_width']+r/2,r),
        'height':HEIGHT.copy(),'pressure':('height',1000*np.exp(-HEIGHT/H)),
        'column_weight':('height',WEIGHT.copy()),'process':cfg['processes']}


def source_fingerprint(cfg,out):
    return hashlib.sha256((json.dumps(cfg,sort_keys=True)+(out/f'{tag(cfg)}_anchors.csv').read_text()).encode()).hexdigest()


def sample_geometry(lat0,lon0,cfg):
    # Exact spherical-centroid-centered relative grid, including off-grid origins.
    step=cfg['domain']['resolution_degrees'];d=cfg['domain']
    dy=np.arange(-d['latitude_half_width'],d['latitude_half_width']+step/2,step)
    dx=np.arange(-d['longitude_half_width'],d['longitude_half_width']+step/2,step)
    y,x=np.meshgrid(lat0+dy,lon0+dx,indexing='ij')
    north=y>90;south=y< -90;y[north]=180-y[north];y[south]=-180-y[south];x[north|south]+=180
    fy=np.clip((y+90)/step,0,144);fx=(x%360)/step
    y0=np.floor(fy).astype(int);y1=np.minimum(y0+1,144);wy=fy-y0
    x0=np.floor(fx).astype(int)%288;x1=(x0+1)%288;wx=fx-np.floor(fx)
    if np.all(np.abs(wy)<1e-12) and np.all(np.abs(wx)<1e-12):geometry=y0*288+x0
    else:geometry={'indices':np.stack([y0*288+x0,y0*288+x1,y1*288+x0,y1*288+x1]),'weights':np.stack([(1-wy)*(1-wx),(1-wy)*wx,wy*(1-wx),wy*wx])}
    areas=6371.**2*(np.sin(np.deg2rad(np.minimum(y+step/2,90)))-np.sin(np.deg2rad(np.maximum(y-step/2,-90))))*np.deg2rad(step)
    return geometry,areas


def sample_patch(values,geometry):
    """Bilinear interpolation; positive-weight missing corners propagate, no renormalization."""
    values=np.asarray(values);flat=values.reshape(*values.shape[:-2],-1)
    if not isinstance(geometry,dict):return flat[...,geometry]
    indices=geometry['indices'];weights=geometry['weights']
    return np.sum(np.where(weights>0,flat[...,indices],0)*weights,axis=-3)


def latitude_mean(values,areas):
    valid=np.isfinite(values);weights=areas*valid
    denominator=weights.sum(axis=-2)
    numerator=(np.where(valid,values,0)*areas).sum(axis=-2)
    result=np.full_like(numerator,np.nan,dtype=float)
    np.divide(numerator,denominator,out=result,where=denominator>0)
    return result


def interpolation_weights(pressure):
    # This is the identical interpolation used upstream in dqdt_diabatic.
    from metpy.interpolate import log_interpolate_1d
    target=1000*np.exp(-HEIGHT/H)
    matrix=np.asarray(log_interpolate_1d(target,np.asarray(pressure)[:,None],np.eye(len(pressure)),axis=0))
    if not np.isfinite(matrix).all():raise ValueError('Heating interpolation outside native pressure range')
    first=[];second=[];fraction=[]
    for row in matrix:
        indices=np.flatnonzero(np.abs(row)>1e-12)
        if len(indices) not in [1,2]:raise ValueError('Unexpected log-pressure interpolation support')
        np.testing.assert_allclose(row.sum(),1)
        first.append(indices[0]);second.append(indices[-1]);fraction.append(row[indices[-1]] if len(indices)==2 else 0)
    return np.array(first),np.array(second),np.array(fraction)


def interpolate_heating(values,operator):
    first,second,fraction=operator
    return values[first]*(1-fraction[:,None,None])+values[second]*fraction[:,None,None]


def field_shapes(cfg):
    c=coordinates(cfg);g=len(c['group']);l=len(c['lag']);y=len(c['relative_lat']);x=len(c['relative_lon']);z=len(HEIGHT);p=len(c['process'])
    shapes={}
    for name in ['heating','tendency','heating_fill_fraction']:
        shapes[name+'_latlon']=(p,g,l,y,x);shapes[name+'_lonheight']=(p,g,l,z,x)
    for name in ['Fh_div_column','LWA_column','t2m_anomaly','z500_anomaly']:shapes[name]=(g,l,y,x)
    return shapes


def dimensions(name):
    if name.endswith('_lonheight'):return ('process','group','lag','height','relative_lon')
    if name.endswith('_latlon'):return ('process','group','lag','relative_lat','relative_lon')
    return ('group','lag','relative_lat','relative_lon')


def add_weighted(sums,denominators,name,group,lag,value,weight):
    key=(slice(None),group,lag) if name.endswith(('_latlon','_lonheight')) else (group,lag)
    valid=np.isfinite(value)
    sums[name][key]+=np.where(valid,value,0)*weight
    denominators[name][key]+=valid*weight
