"""Settings shared by peak extraction, batch SOM and plotting."""
import argparse
from pathlib import Path
import yaml
import numpy as np

HERE=Path(__file__).resolve().parent


def settings():
    parser=argparse.ArgumentParser()
    parser.add_argument('--config',type=Path,default=HERE.parent/'config/variations/HWcentered_SOM3x3_1980_2025.yaml')
    parser.add_argument('--hemisphere',choices=['NH','SH'],required=True)
    args=parser.parse_args()
    cfg=yaml.safe_load(args.config.read_text())
    heatpath=args.config.resolve().parent/cfg['input'][args.hemisphere+'_heatwave_config']
    heat=yaml.safe_load(heatpath.read_text())
    scope=heat['output']['directory']
    out=Path(cfg['output']['root'])/scope
    out.mkdir(parents=True,exist_ok=True)
    return cfg,heat,args.hemisphere,out


def suffix(window, som=None):
    topology = f"{som['rows']}x{som['columns']}" if som else "3x4"
    return f"lonpm{window['longitude_half_width']}_latpm{window['latitude_half_width']}_som{topology}"


def sample_offsets(field,lat0,lon0,dy,dx,resolution=1.25):
    """Bilinear samples about an exact (potentially off-grid) spherical centroid."""
    y,x=np.meshgrid(lat0+dy,lon0+dx,indexing='ij')
    north=y>90;south=y< -90
    y[north]=180-y[north];y[south]=-180-y[south];x[north|south]+=180
    fy=np.clip((y-float(field.lat[0]))/resolution,0,field.sizes['lat']-1)
    fx=((x-float(field.lon[0]))%360)/resolution
    y0=np.floor(fy).astype(int);y1=np.minimum(y0+1,field.sizes['lat']-1);wy=fy-y0
    x0=np.floor(fx).astype(int)%field.sizes['lon'];x1=(x0+1)%field.sizes['lon'];wx=fx-np.floor(fx)
    v=field.values
    values=(1-wy)*((1-wx)*v[y0,x0]+wx*v[y0,x1])+wy*((1-wx)*v[y1,x0]+wx*v[y1,x1])
    if not np.isfinite(values).all():raise ValueError('Missing anomaly inside centroid-centered domain')
    return values


def sample_domain(field,lat0,lon0,window,resolution):
    dy=np.arange(-window['latitude_half_width'],window['latitude_half_width']+resolution/2,resolution)
    dx=np.arange(-window['longitude_half_width'],window['longitude_half_width']+resolution/2,resolution)
    return sample_offsets(field,lat0,lon0,dy,dx,resolution),dy,dx
