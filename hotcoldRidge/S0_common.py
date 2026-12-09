"""Shared geometry and output contract for temperature-ranked ridge events.

Geometry/vertical operators reuse the established HWridgeMatch implementation.
The Ridgecentered module is read-only input; every new result stays here.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'HWridgeMatch'))
from composite_common import sample_geometry,sample_patch,latitude_mean,interpolation_weights,interpolate_heating,HEIGHT,WEIGHT,H
CONFIG=ROOT/'config/variations/hotcoldRidge.yaml'
PROCESSES=['CNVHR','LRGHR','VDFHR']


def settings():
    cfg=yaml.safe_load(CONFIG.read_text())
    ridge=yaml.safe_load((CONFIG.parent/cfg['ridge_config']).read_text())
    out=Path(cfg['output']['root'])/cfg['output']['directory'];out.mkdir(parents=True,exist_ok=True)
    return cfg,ridge,out


def groups(cfg):return [h+'_'+name for h in cfg['selection']['hemispheres'] for name in ['colder','hotter']]


def geometry_config(cfg):
    s=cfg['sampling'];return {'domain':{'longitude_half_width':s['longitude_half_width'],'latitude_half_width':s['latitude_half_width'],'resolution_degrees':s['resolution_degrees']}}


def coords(cfg):
    gs=groups(cfg);s=cfg['sampling'];dy=np.arange(-s['latitude_half_width'],s['latitude_half_width']+.01,s['resolution_degrees']);dx=np.arange(-s['longitude_half_width'],s['longitude_half_width']+.01,s['resolution_degrees'])
    return {'group':gs,'class_label':('group',[g[3:] for g in gs]),'hemisphere':('group',[g[:2] for g in gs]),'lag':cfg['alignment']['map_lags'],'relative_lat':dy,'relative_lon':dx,'process':PROCESSES,'height':HEIGHT,'pressure':('height',1000*np.exp(-HEIGHT/H))}


def fingerprint(cfg,out):return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()+(out/'hotcold_ridge_analysis_events.csv').read_bytes()).hexdigest()


def requests(cfg,out):return pd.read_csv(out/'hotcold_ridge_target_dates.csv',float_precision='round_trip')


def shapes(cfg):
    c=coords(cfg);g=len(c['group']);l=len(c['lag']);ny=len(c['relative_lat']);nx=len(c['relative_lon']);result={}
    for prefix in ['heating','tendency','heating_fill_fraction']:
        result[prefix+'_latlon']=(3,g,l,ny,nx);result[prefix+'_lonheight']=(3,g,l,47,nx)
    for name in ['F_div_column','Fm_div_column','Fh_div_column','Fh1_div_column','Fh2_div_column','Fh_total_common','LWA_column','t2m_anomaly','z500_anomaly','TTSWR_tendency','TTLWR_tendency']:result[name]=(g,l,ny,nx)
    return result


def dimensions(name):
    if name.endswith('_lonheight'):return ('process','group','lag','height','relative_lon')
    if name.endswith('_latlon'):return ('process','group','lag','relative_lat','relative_lon')
    return ('group','lag','relative_lat','relative_lon')
