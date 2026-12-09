# Adapted from Ridgecentered/S14_plot_budget.py; temperature-ranked members, independent outputs.
"""Ridge-peak colder/hotter analogues of HWridgeMatch budget panels and series."""
from pathlib import Path
import json,html
import numpy as np
import pandas as pd
import xarray as xr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from S0_common import settings,PROCESSES
DPI=130
CMAP='RdBu_r'
LEVELS=19
COLORS=['#2166ac','#b2182b']
PROCESS_TITLES=['Convective (CNVHR)','Large-scale condensation (LRGHR)','Vertical diffusion (VDFHR)']
T_CONTOURS=np.r_[np.arange(-12,0,1),np.arange(1,13,1)]


def levels(a):
    a=np.abs(np.asarray(a));a=a[np.isfinite(a)];limit=float(np.percentile(a,99.5)) if len(a) else 1
    if limit<=0:limit=1
    step=10**np.floor(np.log10(limit))/2;limit=np.ceil(limit/step)*step
    return np.linspace(-limit,limit,LEVELS)


def axes_style(ax,lag,is_profile,height,first,last):
    ax.axvline(0,color='.5',lw=.4);ax.set_xlim(-30,30)
    if is_profile:ax.set_ylim(height[0],height[-1])
    else:ax.axhline(0,color='.5',lw=.4);ax.plot(0,0,'k+',ms=4);ax.set_ylim(-20,20)
    if first:ax.set_ylabel(f'Day {int(lag):+d}\n'+('Pseudoheight (km)' if is_profile else 'Latitude offset (°)'))
    if last:ax.set_xlabel('Longitude offset (°)')
    ax.tick_params(labelsize=7)


def overlay_t(ax,x,y,a):
    a=np.asarray(a);finite=a[np.isfinite(a)]
    if not len(finite):return
    lev=T_CONTOURS[(T_CONTOURS>finite.min())&(T_CONTOURS<finite.max())]
    if len(lev):cs=ax.contour(x,y,a,levels=lev,colors='black',linewidths=.5);ax.clabel(cs,fmt='%g',fontsize=6)


def main():
    cfg,ridge,out=settings()
    with xr.open_dataset(out/'hotcold_ridge_peak_budget_composites.nc') as src:ds=src.load()
    profile=ds.pressure.values>=100;height=ds.height.values[profile]/1000;x=ds.relative_lon.values;y=ds.relative_lat.values
    scales={}
    for kind in ['heating','tendency']:
        for geometry in ['latlon','lonheight']:
            a=ds[kind+'_'+geometry]
            if geometry=='lonheight':a=a.isel(height=profile)
            scales[(kind,geometry)]=[levels(a.isel(process=i)) for i in range(3)]
    fh_levels=levels(ds.Fh_div_column);decomp_levels=levels(np.stack([ds.Fh1_div_column.values,ds.Fh2_div_column.values]))
    extra=['F_div_column','Fm_div_column','TTSWR_tendency','TTLWR_tendency'];extra_titles=['Zonal LWA flux convergence','Meridional momentum-flux term','Shortwave LWA tendency','Longwave LWA tendency'];extra_levels={n:levels(ds[n]) for n in extra}
    tlevels=levels(ds.t2m_anomaly);lwa_max=float(np.nanpercentile(ds.LWA_column,99.5));lwa_levels=np.linspace(0,max(lwa_max,1),8)[1:];zlevels=np.r_[np.arange(-400,0,40),np.arange(40,401,40)]
    paths=[]

    def save(fig,dest,name):
        p=dest/(name+'.png');fig.savefig(p,dpi=DPI);plt.close(fig);paths.append(str(p));print(f'Saved {p}',flush=True)

    for hemi in cfg['selection']['hemispheres']:
        gs=[g for g in ds.group.values if str(g).startswith(hemi+'_')];scope=f'JRA3Q_{hemi}_19800101_20251231_daily_1p25deg_{"MJJAS" if hemi=="NH" else "NDJFM"}';dest=Path(cfg['output']['figure_root'])/scope;dest.mkdir(parents=True,exist_ok=True)
        # Colder/hotter Day0 comparison panels, preserving the reference row layout.
        for kind in ['heating','tendency']:
            for geometry in ['latlon','lonheight']:
                fig,ax=plt.subplots(len(gs),4,figsize=(19,3.4*len(gs)+1),squeeze=False,constrained_layout=True);images=[None]*4
                for ri,g in enumerate(gs):
                    s=ds.sel(group=g,lag=0)
                    for col in range(4):
                        is_profile=geometry=='lonheight' and col<3
                        field=s[kind+'_'+geometry].isel(process=col) if col<3 else s.Fh_div_column
                        if is_profile:field=field.isel(height=profile)
                        yy=height if is_profile else y;lev=scales[(kind,geometry)][col] if col<3 else fh_levels
                        images[col]=ax[ri,col].contourf(x,yy,field,levels=lev,cmap=CMAP,extend='both')
                        if kind=='tendency' and geometry=='latlon':overlay_t(ax[ri,col],x,y,s.t2m_anomaly)
                        axes_style(ax[ri,col],0,is_profile,height,col==0,ri==len(gs)-1)
                        if col==0:ax[ri,col].set_ylabel(f'{str(s.class_label.item())}: n={int(s.event_count)}\n'+('Pseudoheight (km)' if is_profile else 'Latitude offset (°)'))
                        if ri==0:ax[ri,col].set_title(PROCESS_TITLES[col] if col<3 else 'Fh: lower-boundary tendency')
                for col in range(4):fig.colorbar(images[col],ax=list(ax[:,col]),orientation='horizontal',shrink=.9,pad=.02,label='K day⁻¹' if kind=='heating' and col<3 else 'm s⁻¹ day⁻¹',format='%.2g',ticks=np.linspace(images[col].levels[0],images[col].levels[-1],5))
                fig.suptitle(f'JRA3Q {hemi}: ridge peak Day0 | colder/hotter ridges | {kind} {geometry}\nFixed ridge peak-day centers; lon±30°/lat±20°; equal ridge-event weights; no HW matching')
                save(fig,dest,f'hotcold_ridge_peak_Day0_{kind}_{geometry}')
        for label,names,title in [('Fh_theta_decomposition',['Fh1_div_column','Fh2_div_column'],'Fh₁: θ−θ_clim | Fh₂: θ_clim−θ_ref'),('additionalTerms',extra,'Additional dynamical and radiative LWA tendencies')]:
            cols=len(names);fig,ax=plt.subplots(len(gs),cols,figsize=(4.5*cols,3.4*len(gs)+1),squeeze=False,constrained_layout=True);images=[None]*cols
            for ri,g in enumerate(gs):
                s=ds.sel(group=g,lag=0)
                for col,n in enumerate(names):
                    lev=decomp_levels if label=='Fh_theta_decomposition' else extra_levels[n]
                    images[col]=ax[ri,col].contourf(x,y,s[n],levels=lev,cmap=CMAP,extend='both');axes_style(ax[ri,col],0,False,height,col==0,ri==len(gs)-1)
                    if col==0:ax[ri,col].set_ylabel(f'{str(s.class_label.item())}: n={int(s.event_count)}\nLatitude offset (°)')
                    if ri==0:ax[ri,col].set_title(['Fh₁: θ−θ_clim','Fh₂: θ_clim−θ_ref'][col] if cols==2 else extra_titles[col])
            for col in range(cols):fig.colorbar(images[col],ax=list(ax[:,col]),orientation='horizontal',shrink=.9,label='m s⁻¹ day⁻¹',format='%.2g',ticks=np.linspace(images[col].levels[0],images[col].levels[-1],5))
            fig.suptitle(f'JRA3Q {hemi}: ridge peak Day0 | {title}\nFixed peak centers; equal event weights; original lower-boundary Fh formula')
            save(fig,dest,f'hotcold_ridge_peak_Day0_{label}_latlon')
        # Colder/hotter together at Day0 for the state panels.
        fig,ax=plt.subplots(len(gs),2,figsize=(10,3.4*len(gs)+1),squeeze=False,constrained_layout=True)
        for ri,g in enumerate(gs):
            s=ds.sel(group=g,lag=0)
            for col,name in enumerate(['LWA_column','z500_anomaly']):
                im=ax[ri,col].contourf(x,y,s.t2m_anomaly,levels=tlevels,cmap=CMAP,extend='both');v=s[name].values;lev=lwa_levels if col==0 else zlevels;finite=v[np.isfinite(v)];active=lev[(lev>finite.min())&(lev<finite.max())] if len(finite) else []
                if len(active):cs=ax[ri,col].contour(x,y,v,levels=active,colors='black',linewidths=.6);ax[ri,col].clabel(cs,fmt='%g',fontsize=7)
                axes_style(ax[ri,col],0,False,height,col==0,ri==len(gs)-1)
                if col==0:ax[ri,col].set_ylabel(str(s.class_label.item())+'\nLatitude offset (°)')
                if ri==0:ax[ri,col].set_title('LWA column contours' if col==0 else 'Z500 anomaly contours')
        fig.colorbar(im,ax=list(ax.flat),orientation='horizontal',shrink=.8,label='T2m anomaly (K)');fig.suptitle(f'JRA3Q {hemi}: ridge peak Day0 atmosphere')
        save(fig,dest,'hotcold_ridge_peak_Day0_LWA_Z500_T2m_evolution')
    # Domain time series: entire SOM domain, no threshold/area mask.
    stats=pd.read_csv(out/'hotcold_ridge_peak_timeseries_composites.csv')
    for hemi in cfg['selection']['hemispheres']:
        dest=Path(cfg['output']['figure_root'])/f'JRA3Q_{hemi}_19800101_20251231_daily_1p25deg_{"MJJAS" if hemi=="NH" else "NDJFM"}';labels=list(cfg['class_nodes'][hemi].values())
        fig,ax=plt.subplots(1,len(labels),figsize=(5*len(labels),4.5),sharex=True,sharey=True,constrained_layout=True)
        for a,label,color in zip(ax,labels,COLORS):
            s=stats[stats.group.eq(hemi+'_'+label)&stats.variable.eq('domain_LWA_sum')].sort_values('lag');a.plot(s.lag,s['mean'],'o-',color=color,lw=2);a.axvline(0,color='.4',ls='--');a.set_xticks(cfg['alignment']['timeseries_lags']);a.set_xlabel('Days from ridge peak');a.set_title(f'{label}: n={int(s.event_count.iloc[0])}');a.grid(alpha=.2);a.ticklabel_format(axis='y',style='sci',scilimits=(0,0))
        ax[0].set_ylabel('Full-domain LWA grid-value sum (m s⁻¹)');fig.suptitle(f'JRA3Q {hemi}: LWA sum over fixed SOM domain lon±30°/lat±20°\nNo Z500/ridge/HW mask; equal ridge-event means')
        save(fig,dest,'hotcold_ridge_peak_timeseries_LWA_sum')
        from S6_plot_evolution import plot_tendency_timeseries
        paths.append(str(plot_tendency_timeseries(cfg,out,hemi)))
    root=Path(cfg['output']['figure_root']);body=''.join(f'<h3>{html.escape(Path(p).name)}</h3><a href="{html.escape(str(Path(p).relative_to(root)))}"><img loading="lazy" src="{html.escape(str(Path(p).relative_to(root)))}" style="max-width:1200px;width:100%"></a>' for p in paths)
    (root/'hotcold_ridge_peak_budget_review.html').write_text('<!doctype html><meta charset="utf-8"><h1>Ridge peak colder/hotter LWA budgets</h1><p>Day0=ridge peak; fixed peak-day centroid; equal ridge-event weights; no HW matching.</p>'+body)
    (out/'hotcold_ridge_peak_budget_figures.json').write_text(json.dumps({'complete':True,'figures':paths,'figure_count':len(paths)},indent=2));print('ALL FIGURES COMPLETE:',len(paths),flush=True)

if __name__=='__main__':main()
