"""Ridge-peak budget geometry and immutable unique-date request registry."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import yaml
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'HWridgeMatch'))
from composite_common import sample_geometry,sample_patch,latitude_mean,interpolation_weights,interpolate_heating,HEIGHT,WEIGHT,H
from S10_fourclass_distribution import settings
PROCESSES=['CNVHR','LRGHR','VDFHR']


def geometry_config(cfg):
    s=cfg['sampling']
    return {'domain':{'longitude_half_width':s['longitude_half_width'],'latitude_half_width':s['latitude_half_width'],'resolution_degrees':s['resolution_degrees']}}


def groups(cfg):return [h+'_'+c for h in ['NH','SH'] for c in cfg['class_nodes'][h].values()]


def coords(cfg):
    gs=groups(cfg);return {'group':gs,'class_label':('group',[g[3:] for g in gs]),'hemisphere':('group',[g[:2] for g in gs]),
        'lag':cfg['alignment']['map_lags'],'relative_lat':np.arange(-20,20.01,1.25),'relative_lon':np.arange(-30,30.01,1.25),
        'process':PROCESSES,'height':HEIGHT,'pressure':('height',1000*np.exp(-HEIGHT/H))}


def fingerprint(cfg,out):
    return hashlib.sha256(json.dumps(cfg,sort_keys=True).encode()+(out/'ridge_fourclasses_analysis_events.csv').read_bytes()).hexdigest()


def requests(cfg,out):
    path=out/'ridge_fourclasses_target_dates.csv'
    return pd.read_csv(path,float_precision='round_trip')


def shapes(cfg):
    g=len(groups(cfg));l=len(cfg['alignment']['map_lags']);result={}
    for prefix in ['heating','tendency','heating_fill_fraction']:
        result[prefix+'_latlon']=(3,g,l,33,49);result[prefix+'_lonheight']=(3,g,l,47,49)
    for name in ['F_div_column','Fm_div_column','Fh_div_column','Fh1_div_column','Fh2_div_column','Fh_total_common','LWA_column','t2m_anomaly','z500_anomaly','TTSWR_tendency','TTLWR_tendency']:
        result[name]=(g,l,33,49)
    return result


def dimensions(name):
    if name.endswith('_lonheight'):return ('process','group','lag','height','relative_lon')
    if name.endswith('_latlon'):return ('process','group','lag','relative_lat','relative_lon')
    return ('group','lag','relative_lat','relative_lon')
