# Adapted from Ridgecentered/S19_plot_class_evolution.py; temperature-ranked members, independent outputs.
"""Colder/hotter tendency time series and term-by-term Day-3…+3 evolution."""
from pathlib import Path
import argparse, html, json
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from S0_common import settings
DPI=140
LAGS=np.arange(-3,4)
TERMS=['F_div_column','Fm_div_column','CNVHR','LRGHR','VDFHR','Fh_div_column']
TERM_COLORS=['black','#ce7b25','#d62728','#1f77b4','#2ca02c','#9467bd']
TERM_LABELS=['F divergence','Fm divergence','Convective','Large-scale condensation','Vertical diffusion','Fh lower boundary']


def destination(cfg,hemi):
    season='MJJAS' if hemi=='NH' else 'NDJFM'
    path=Path(cfg['output']['figure_root'])/f'JRA3Q_{hemi}_19800101_20251231_daily_1p25deg_{season}'
    path.mkdir(parents=True,exist_ok=True)
    return path


def plot_tendency_timeseries(cfg,out,hemi):
    """Preserve all existing six curves and -3…+5 days; change layout only."""
    stats=pd.read_csv(out/'hotcold_ridge_peak_timeseries_composites.csv')
    labels=list(cfg['class_nodes'][hemi].values())
    fig,axes=plt.subplots(1,len(labels),figsize=(5*len(labels),5.5),sharex=True,sharey=True)
    for ax,label in zip(axes,labels):
        group=stats[stats.group.eq(hemi+'_'+label)]
        for name,color,title in zip(TERMS,TERM_COLORS,TERM_LABELS):
            rows=group[group.variable.eq(name)].sort_values('lag')
            np.testing.assert_array_equal(rows.lag,cfg['alignment']['timeseries_lags'])
            ax.plot(rows.lag,rows['mean'],'o-',color=color,label=title,ms=3)
        ax.axvline(0,color='.4',ls='--');ax.axhline(0,color='.4',lw=.6)
        ax.set_xticks(cfg['alignment']['timeseries_lags']);ax.set_xlabel('Days from ridge peak')
        ax.set_title(f'{label}: n={int(group.event_count.iloc[0])}');ax.grid(alpha=.2)
    axes[0].set_ylabel('Domain area-mean LWA tendency (m s⁻¹ day⁻¹)')
    handles,legend=axes[0].get_legend_handles_labels()
    fig.legend(handles,legend,loc='lower center',ncol=3,fontsize=10,frameon=False)
    fig.suptitle(f'JRA3Q {hemi}: ridge peak-centered LWA tendencies\nFixed lon±30°/lat±20° domain; equal ridge-event weights')
    fig.subplots_adjust(left=.065,right=.99,top=.80,bottom=.23,wspace=.12)
    path=destination(cfg,hemi)/'hotcold_ridge_peak_timeseries_tendencies.png'
    fig.savefig(path,dpi=DPI);plt.close(fig)
    assert path.stat().st_size>10000
    # Delete superseded individual panels only after the replacement exists.
    for label in labels:
        old=path.parent/f'ridge_peak_{label}_timeseries_tendencies.png'
        if old.exists():old.unlink()
    print('Saved',path,flush=True)
    return path


def gallery(path,paths,root,title):
    body=''.join(f'<h3>{html.escape(Path(p).name)}</h3><a href="{Path(p).relative_to(root)}"><img loading="lazy" style="width:100%;max-width:1400px" src="{Path(p).relative_to(root)}"></a>' for p in paths)
    path.write_text('<!doctype html><meta charset="utf-8"><h1>'+title+'</h1>'+body)


def update_timeseries_links(cfg,out,paths):
    manifest=out/'hotcold_ridge_peak_budget_figures.json'
    report=json.loads(manifest.read_text())
    retained=[p for p in report['figures'] if not Path(p).name.endswith('_timeseries_tendencies.png')]
    retained += [str(p) for p in paths]
    assert len(retained)==len(set(retained))
    report.update(figures=retained,figure_count=len(retained))
    manifest.write_text(json.dumps(report,indent=2))
    root=Path(cfg['output']['figure_root'])
    gallery(root/'hotcold_ridge_peak_budget_review.html',retained,root,'Ridge peak colder/hotter LWA budgets')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--timeseries-only',action='store_true');args=parser.parse_args()
    cfg,ridge,out=settings();root=Path(cfg['output']['figure_root'])
    timeseries=[plot_tendency_timeseries(cfg,out,h) for h in cfg['selection']['hemispheres']]
    update_timeseries_links(cfg,out,timeseries)
    if args.timeseries_only:return
    with xr.open_dataset(out/'hotcold_ridge_peak_budget_composites.nc') as source:base=source.sel(lag=LAGS).load()
    with xr.open_dataset(out/'hotcold_evolution_profiles_composites.nc') as source:profiles=source.sel(lag=LAGS).load()
    np.testing.assert_array_equal(base.group,profiles.group)
    np.testing.assert_array_equal(base.event_count,profiles.event_count)
    keep=profiles.pressure.values>=100
    # Each entry has real lat-lon and lon-height fields. Fh profiles use the
    # genuine 3-D source; its lat-lon counterpart remains the lower boundary.
    fields=[]
    processes=[('CNVHR','Convective'),('LRGHR','Large-scale condensation'),('VDFHR','Vertical diffusion')]
    for name,title in processes:
        fields.append((name+'_heating',title+' heating rate','K day⁻¹',base.heating_latlon.sel(process=name),base.heating_lonheight.sel(process=name)))
        fields.append((name+'_tendency',title+' LWA tendency','m s⁻¹ day⁻¹',base.tendency_latlon.sel(process=name),base.tendency_lonheight.sel(process=name)))
    for key,title,col,profile in [
        ('F_div','Zonal LWA flux convergence','F_div_column','F_div'),
        ('Fm_div','Meridional momentum-flux term','Fm_div_column','Fm_div'),
        ('Fh_div','Fh LWA tendency','Fh_div_column','Fh_div'),
        ('TTSWR_tendency','Shortwave LWA tendency','TTSWR_tendency','dAdt_TTSWR'),
        ('TTLWR_tendency','Longwave LWA tendency','TTLWR_tendency','dAdt_TTLWR')]:
        fields.append((key,title,'m s⁻¹ day⁻¹',base[col],profiles[profile]))
    for name,title in [('Fh1_div_column','Fh₁: θ−θ_clim'),('Fh2_div_column','Fh₂: θ_clim−θ_ref')]:
        fields.append((name,title,'m s⁻¹ day⁻¹',base[name],None))
    paths=[];scales={}
    for key,title,unit,latlon,lonheight in fields:
        for geometry,field in [('latlon',latlon),('lonheight',lonheight)]:
            if field is None:continue
            if geometry=='lonheight':field=field.isel(height=keep)
            values=np.abs(field.values);values=values[np.isfinite(values)]
            bound=max(float(np.percentile(values,99.5)),1e-9)
            levels=MaxNLocator(nbins=16,symmetric=True).tick_values(-bound,bound)
            scales[key+'_'+geometry]=levels.tolist()
            for hemi in cfg['selection']['hemispheres']:
                labels=list(cfg['class_nodes'][hemi].values())
                fig,axes=plt.subplots(7,len(labels),figsize=(4.5*len(labels),20),sharex=True,sharey=True,constrained_layout=True)
                y=field.height.values/1000 if geometry=='lonheight' else field.relative_lat.values
                x=field.relative_lon.values
                for col,label in enumerate(labels):
                    group=hemi+'_'+label
                    for row,lag in enumerate(LAGS):
                        ax=axes[row,col];a=field.sel(group=group,lag=lag)
                        im=ax.contourf(x,y,a,levels=levels,cmap='RdBu_r',extend='both')
                        ax.axvline(0,color='.5',lw=.4);ax.set_xlim(-30,30)
                        if geometry=='latlon':ax.axhline(0,color='.5',lw=.4);ax.plot(0,0,'k+',ms=4);ax.set_ylim(-20,20)
                        else:ax.set_ylim(y[0],y[-1])
                        if col==0:ax.set_ylabel(f'Day {lag:+d}\n'+('Pseudoheight (km)' if geometry=='lonheight' else 'Latitude offset (°)'))
                        if row==0:ax.set_title(f'{label}: n={int(base.event_count.sel(group=group,lag=0))}')
                        if row==6:ax.set_xlabel('Longitude offset (°)')
                fig.colorbar(im,ax=list(axes.flat),orientation='horizontal',shrink=.8,pad=.015,label=unit,ticks=np.linspace(levels[0],levels[-1],5),format='%.3g')
                detail='Latitude-area mean over ±20°; shown to 100 hPa' if geometry=='lonheight' else 'Full-column / lower-boundary diagnostic'
                if key=='Fh_div':detail='Genuine 3-D Fh_div; latitude-area mean; shown to 100 hPa' if geometry=='lonheight' else 'Original lower-boundary Fh_div_column'
                fig.suptitle(f'JRA3Q {hemi}: {title} | {geometry} | Day −3…+3\nColumns = colder/hotter ridge classes; fixed ridge peak-day center; lon±30°/lat±20°\n{detail}; equal-event means; common scale across both hemispheres')
                path=destination(cfg,hemi)/f'hotcold_ridge_peak_{key}_{geometry}_lagm3p3.png'
                fig.savefig(path,dpi=DPI);plt.close(fig);paths.append(str(path));print('Saved',path,flush=True)
    gallery(root/'hotcold_ridge_term_evolution_review.html',list(map(str,timeseries))+paths,root,'Colder/hotter ridges: individual heating and tendency evolutions')
    report={'complete':True,'figure_count':len(paths),'figures':paths,'lags':LAGS.tolist(),'layout':'7 lag rows x 2 temperature classes','scales':scales,'Fh_note':'Real 3-D Fh_div profile; original boundary-column lat-lon; Fh1/Fh2 decomposition available in lat-lon only'}
    (out/'hotcold_ridge_term_evolution_figures.json').write_text(json.dumps(report,indent=2))
    print('COMPLETE:',len(paths),'evolution maps and 2 combined tendency time series',flush=True)

if __name__=='__main__':main()
