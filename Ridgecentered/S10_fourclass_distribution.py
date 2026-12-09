"""Freeze user-defined SOM2x2 classes and plot centers/frequency before budgets."""
from pathlib import Path
import json,hashlib,argparse
import numpy as np
import pandas as pd
import xarray as xr
import yaml
from netCDF4 import Dataset
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import cartopy.crs as ccrs
from cartopy.util import add_cyclic_point
from scipy.ndimage import gaussian_filter
ROOT=Path(__file__).resolve().parents[1]
CONFIG=ROOT/'config/variations/Ridgecentered_fourclasses_budget.yaml'
DPI=150
COLORS=['#d73027','#777777','#e69f00','#0072b2']
MARKERS=['o','s','^','D']
DENSITY_SIGMA_DEG=2.5


def settings():
    cfg=yaml.safe_load(CONFIG.read_text());ridge=yaml.safe_load((CONFIG.parent/cfg['ridge_config']).read_text())
    out=Path(cfg['output']['root'])/cfg['output']['directory'];out.mkdir(parents=True,exist_ok=True)
    return cfg,ridge,out


def prepare(cfg,ridge,out):
    tables=[];sources=[]
    for hemi,season in [('NH','MJJAS'),('SH','NDJFM')]:
        scope=f'JRA3Q_{hemi}_19800101_20251231_daily_1p25deg_{season}'
        folder=Path(cfg['output']['root'])/scope;path=folder/cfg['classification'];table=pd.read_csv(path,float_precision='round_trip')
        with xr.open_dataset(folder/cfg['source_model']) as model:
            assert model.attrs.get('ridge_center_definition') == 'core_centroid'
            np.testing.assert_array_equal(model.event,table.event_id);np.testing.assert_array_equal(model.bmu,table.som_node)
        mapping=cfg['class_nodes'][hemi];table['class_name']=table.som_node.map(mapping);assert table.class_name.notna().all()
        table['hemisphere']=hemi;table['group']=hemi+'_'+table.class_name;table['origin_date']=table.peak_date
        table['origin_lat']=table.peak_core_centroid_lat;table['origin_lon']=table.peak_core_centroid_lon
        table['analysis_eligible']=(pd.to_datetime(table.peak_date)>=pd.Timestamp(ridge['time']['start'])+pd.Timedelta(days=5))&(pd.to_datetime(table.peak_date)<=pd.Timestamp(ridge['time']['end'])-pd.Timedelta(days=5))
        tables.append(table);sources.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    table=pd.concat(tables,ignore_index=True);assert table.event_id.is_unique
    table.to_csv(out/'ridge_fourclasses_events.csv',index=False)
    table[table.analysis_eligible].to_csv(out/'ridge_fourclasses_analysis_events.csv',index=False)
    manifest={'sources':sources,'class_nodes':cfg['class_nodes'],'counts':table.groupby('group').size().to_dict(),'analysis_counts':table[table.analysis_eligible].groupby('group').size().to_dict(),'hw_matching':False,'event_weighting':'equal per ridge event'}
    (out/'ridge_fourclasses_manifest.json').write_text(json.dumps(manifest,indent=2));return table


def count_days(table,cfg,out):
    daily=pd.read_csv(out/f'event_days_{cfg["output"]["directory"]}.csv');daily=daily[daily.event_id.isin(table.event_id)]
    groups=[h+'_'+c for h in ['NH','SH'] for c in cfg['class_nodes'][h].values()];groupmap=table.set_index('event_id').group.to_dict()
    counts=np.zeros((len(groups),145*288),dtype='int32');union=np.zeros(145*288,dtype='int32')
    with Dataset(out/f'event_masks_{cfg["output"]["directory"]}.nc') as src:
        starts=np.asarray(src['area_start'][:]);sizes=np.asarray(src['area_count'][:])
        for date,rows in daily.groupby('date',sort=True):
            members={}
            for r in rows.itertuples():
                start=int(starts[r.mask_observation]);n=int(sizes[r.mask_observation]);pixels=np.asarray(src['area_grid_index'][start:start+n])
                members.setdefault(groupmap[r.event_id],[]).append(pixels)
            allpixels=[]
            for group,values in members.items():
                indices=np.unique(np.concatenate(values));counts[groups.index(group),indices]+=1;allpixels.append(indices)
            union[np.unique(np.concatenate(allpixels))]+=1
    assert (counts.max(axis=0)<=union).all()
    # Classes may share a ridge area on one date; their sum need not equal union.
    ds=xr.Dataset({'ridge_days':(('group','lat','lon'),counts.reshape(-1,145,288)),'all_class_union_days':(('lat','lon'),union.reshape(145,288))},coords={'group':groups,'lat':np.arange(-90,90.01,1.25),'lon':np.arange(0,360,1.25)})
    ds.attrs.update(counting='Unique calendar dates per gridpoint within each class; overlapping events counted once per class/day; overlaps between classes allowed',configuration=json.dumps(cfg))
    ds.ridge_days.attrs['units']='days';ds.to_netcdf(out/'ridge_fourclasses_frequency.nc');return ds


def map_axes(ax,hemi,na):
    ax.set_extent([-160,-50,25,75] if na else [-180,180,0 if hemi=='NH' else -90,90 if hemi=='NH' else 0],crs=ccrs.PlateCarree())
    ax.coastlines(linewidth=.5);g=ax.gridlines(draw_labels=True,linewidth=.25);g.top_labels=False;g.right_labels=False


def plot_maps(table,frequency,cfg,out):
    paths=[]
    for hemi in ['NH','SH']:
        labels=list(cfg['class_nodes'][hemi].values());ht=table[table.hemisphere.eq(hemi)]
        scope=f'JRA3Q_{hemi}_19800101_20251231_daily_1p25deg_{"MJJAS" if hemi=="NH" else "NDJFM"}';dest=Path(cfg['output']['figure_root'])/scope;dest.mkdir(parents=True,exist_ok=True)
        for na in ([False,True] if hemi=='NH' else [False]):
            name='NorthAmerica' if na else hemi;projection=ccrs.PlateCarree(central_longitude=255 if na else 180)
            plotted=ht[(ht.peak_core_centroid_lon>=200)&(ht.peak_core_centroid_lon<=310)&(ht.peak_core_centroid_lat>=25)&(ht.peak_core_centroid_lat<=75)] if na else ht
            fig,ax=plt.subplots(figsize=(13,6),subplot_kw={'projection':projection})
            for label,color,marker in zip(labels,COLORS,MARKERS):
                t=plotted[plotted.class_name.eq(label)];ax.scatter(t.peak_core_centroid_lon,t.peak_core_centroid_lat,s=15,c=color,marker=marker,alpha=.55,transform=ccrs.PlateCarree(),label=f'{label}: {len(t)} ({len(t)/max(len(plotted),1)*100:.1f}%)')
            map_axes(ax,hemi,na);ax.legend(loc='upper center',bbox_to_anchor=(.5,-.12),ncol=2);ax.set_title(f'JRA3Q {name}: ridge peak-day centers | joint SOM2×2 classes')
            path=dest/f'ridge_fourclasses_centers_{name}.png';fig.savefig(path,dpi=DPI,bbox_inches='tight');plt.close(fig);paths.append(str(path))
            for kind in ['frequency','center_density']:
                fig,axes=plt.subplots(4,1,figsize=(13,19),subplot_kw={'projection':projection},constrained_layout=True)
                fields=[]
                for label in labels:
                    if kind=='frequency':field=frequency.ridge_days.sel(group=hemi+'_'+label).values.astype(float)
                    else:
                        t=plotted[plotted.class_name.eq(label)];hist=np.histogram2d(t.peak_core_centroid_lat,t.peak_core_centroid_lon,bins=[np.arange(-90,91.25,1.25),np.arange(0,361.25,1.25)])[0]
                        field=gaussian_filter(hist,sigma=DENSITY_SIGMA_DEG/1.25,mode=('reflect','wrap'))
                        latc=np.arange(-89.375,90,1.25);area=6371**2*(np.sin(np.deg2rad(latc+.625))-np.sin(np.deg2rad(latc-.625)))[:,None]*np.deg2rad(1.25)
                        lonc=np.arange(.625,360,1.25)
                        region=np.broadcast_to(((latc>= (25 if na else 0 if hemi=='NH' else -90))&(latc<= (75 if na else 90 if hemi=='NH' else 0)))[:,None],field.shape).copy()
                        if na:region &= (lonc[None,:]>=200)&(lonc[None,:]<=310)
                        field=np.where(region,100*field/max(field[region].sum(),1e-12)/area*1e6,np.nan)
                    fields.append(field)
                vmax=max(np.nanmax(f[(np.arange(-90,90.01,1.25)>=25)&(np.arange(-90,90.01,1.25)<=75)][:,160:249]) if na and kind=='frequency' else np.nanmax(f) for f in fields);levels=np.linspace(0,max(vmax,1e-6),11)
                for i,(ax,label,field) in enumerate(zip(axes,labels,fields)):
                    if kind=='center_density':lat=np.arange(-89.375,90,1.25);lon=np.arange(.625,360,1.25)
                    else:lat=frequency.lat.values;lon=frequency.lon.values
                    v,x=add_cyclic_point(field,coord=lon);im=ax.contourf(x,lat,v,levels=levels,cmap='YlOrRd',extend='max',transform=ccrs.PlateCarree())
                    t=plotted[plotted.class_name.eq(label)]
                    if kind=='frequency':ax.scatter(t.peak_core_centroid_lon,t.peak_core_centroid_lat,s=3,c='navy',alpha=.3,transform=ccrs.PlateCarree())
                    map_axes(ax,hemi,na);ax.set_title(f'{label}: n={len(t)} peak-day centers')
                unit='Ridge days (daily union within class)' if kind=='frequency' else 'Within-class peak-center density (% per million km²)'
                fig.colorbar(im,ax=axes.tolist(),orientation='horizontal',shrink=.8,label=unit)
                fig.suptitle(f'JRA3Q {name}: ridge {kind} by SOM2×2 class'+(' | dots = peak-day centers' if kind=='frequency' else f' | Gaussian σ={DENSITY_SIGMA_DEG}°'))
                path=dest/f'ridge_fourclasses_{kind}_{name}.png';fig.savefig(path,dpi=DPI);plt.close(fig);paths.append(str(path))
    (out/'ridge_fourclasses_distribution_figures.json').write_text(json.dumps({'complete':True,'figures':paths},indent=2));print('Distribution figures complete:',len(paths),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--plot-only',action='store_true');args=parser.parse_args()
    cfg,ridge,out=settings()
    if args.plot_only:
        table=pd.read_csv(out/'ridge_fourclasses_events.csv')
        with xr.open_dataset(out/'ridge_fourclasses_frequency.nc',decode_timedelta=False) as source:ds=source.load()
    else:table=prepare(cfg,ridge,out);ds=count_days(table,cfg,out)
    plot_maps(table,ds,cfg,out)
