"""Daily four-pressure-level temperature budget for the Tian surface-pressure experiment."""
import argparse
from contextlib import ExitStack
import os
from pathlib import Path

import netCDF4 as nc
import numpy as np
import pandas as pd
import xarray as xr
import yaml

import S57_eulerian_temperature as base

CFG = yaml.safe_load((base.CONFIG/"AGUA_analysis_eulerian_temperature_tian2024.yaml").read_text())
LEVELS = np.array(CFG["pressure_hpa"])
P = LEVELS*100.
TP = np.array(sorted(set(LEVELS) | {550} | {q for tri in CFG["vertical_stencil_hpa"].values() for q in tri}))*100.
CUTS = np.array(CFG["surface_pressure_threshold_hpa"])*100.
POS = np.searchsorted(TP, P)
RAW = ("T", "TEND", "HADV", "VADV", "ADIAB", *base.HEATING)
TERMS = (*base.TERMS, "VADV", "ADIAB")
DEST = base.FIGURES/CFG["figure_subdirectory"]
TAG = CFG["suffix"]
METHOD = ("Tian et al. (2024) daily surface pressure bins; separately computed pressure-level anomalies; "
          "higher valid level fallback, identical pressure and grid-day mask across terms; "
          "JRA-3Q 00–00 UTC anomalies, original Simpson quadrature and model heating")
YEARS = range(base.CFG["years"][0], base.CFG["years"][1]+1)


def path_for(product, year=None, pilot=False):
    return base.path_for(f"{product}_{TAG}", year, root=base.PILOT if pilot else base.SCRATCH)


def describe(key, anomaly=False):
    attrs = base.field_attrs(key, anomaly) if key in base.TERMS else {
        "long_name": {"VADV":"Vertical temperature advection", "ADIAB":"Adiabatic pressure-work heating"}[key]
        + (" anomaly" if anomaly else ""), "units":"K day-1"}
    if key=="T":
        attrs["long_name"] = "Pressure-level air temperature"+(" anomaly" if anomaly else "")
    return attrs


def full_thermodynamics(archive, date, lat, sp_key):
    sp = archive.read(sp_key,date)
    temperature = archive.read("T",date)[np.searchsorted(archive.pressure_read["T"], TP)]
    temperature = np.where(TP[:,None,None] <= sp, temperature, np.nan)
    t = temperature[POS]
    dx, dy = base.derivatives(t,lat,base.LON)
    uvw = [archive.read(k,date) for k in ("U","V","OMEGA")]
    u,v,omega = [x[np.searchsorted(archive.pressure_read[k],P),:240]
                 for x,k in zip(uvw,("U","V","OMEGA"))]
    dp = np.empty_like(t)
    for i,level in enumerate(LEVELS):
        three = np.array(CFG["vertical_stencil_hpa"][int(level)])*100.
        tri = np.searchsorted(TP,three)
        center = np.flatnonzero(three == P[i])[0]
        slope = np.gradient(temperature[tri],three,axis=0,edge_order=2)[center]
        above = np.where(TP<P[i])[0][-2:]
        upper = np.r_[above,POS[i]]
        substitute = np.gradient(temperature[upper],TP[upper],axis=0,edge_order=2)[-1]
        dp[i] = np.where(np.isfinite(slope),slope,substitute)
    t = t[:,:240]
    return (t, -u*dx[:,:240]-v*dy[:,:240], -omega*dp[:,:240],
            omega*(base.CFG["gas_constant"]/base.CFG["specific_heat"])*t/P[:,None,None],sp[:240])


def check(path, days):
    if not path.is_file():
        return False
    with xr.open_dataset(path) as ds:
        assert ds.attrs["complete"] == 1
        np.testing.assert_array_equal(ds.time,days)
    return True


def calculate(year, pilot=False):
    days = (pd.date_range(base.CFG["pilot"]["start"],base.CFG["pilot"]["end"]) if pilot
            else base.dates_for_year(year,base.HALF))
    target = path_for("pressure_level_budget",year,pilot)
    if check(target,days):
        print("Existing complete",target,flush=True)
        return
    target.parent.mkdir(parents=True,exist_ok=True)
    # Metadata reader accepts contiguous slices; each selected level remains
    # separate in the output. The pressure range includes derivative padding.
    needed = np.array([550,600,650,700,750,775,800,825,850,875,900,925,950,975])*100.
    options = dict(pressure_levels=needed, temperature_levels=needed)
    dt = pd.Timedelta(hours=base.DT)
    tmp = target.with_suffix(".tmp.nc")
    with base.Archive(**options) as analysis, base.Archive(**options,**base.FORECAST) as forecast, nc.Dataset(tmp,"w") as out:
        analysis.read("T",days[0])
        lat = analysis.active["T"][2]["lat"][:241].data.astype("float64")
        for name, vals, dtype, units in (
                ("time",(days-base.TIME_ORIGIN).days,"f8","days since 1900-01-01 00:00:00"),
                ("pressure",LEVELS,"i2","hPa"),("lat",base.LAT,"f8","degrees_north"),
                ("lon",base.LON,"f8","degrees_east")):
            out.createDimension(name,len(vals))
            v=out.createVariable(name,dtype,(name,))
            v[:],v.units=vals,units
        out["time"].calendar="gregorian"
        out.createDimension("bounds",2)
        b=out.createVariable("time_bounds","f8",("time","bounds"))
        b[:]=np.column_stack(((days-base.TIME_ORIGIN).days,(days-base.TIME_ORIGIN).days+1))
        out["time"].bounds="time_bounds"
        kw=dict(zlib=True,complevel=1,chunksizes=(1,1,30,240))
        for name in RAW:
            out.createVariable(name,"f4",("time","pressure","lat","lon"),fill_value=np.nan,**kw).setncatts(describe(name))
        out.createVariable("valid_intervals","u1",("time","pressure","lat","lon"),fill_value=False,**kw)
        out.createVariable("surface_pressure","f4",("time","lat","lon"),zlib=True,complevel=1,
                           chunksizes=(1,30,240),fill_value=np.nan).units="Pa"
        previous = full_thermodynamics(analysis,days[0],lat,"PS")
        n_valid = np.zeros(4,dtype="int64")
        residual_moments = np.zeros((4,3))
        for j,day in enumerate(days):
            valid_count = np.zeros((4,240,960),dtype="uint8")
            total = np.zeros((len(RAW),*valid_count.shape),dtype="float64")
            daily_ps = np.zeros((240,960),dtype="float64")
            for hr in (0,6,12,18):
                stamp = day+pd.Timedelta(hours=hr)
                nxt = full_thermodynamics(analysis,stamp+dt,lat,"PS")
                mid = full_thermodynamics(forecast,stamp+dt/2,lat,"PS_FC")
                rates = np.stack([analysis.read(key,stamp)[:,:240] for key in base.HEATING])
                heat = base.interp_heating(rates,mid[-1],*analysis.hybrid,P, P[0])
                values = np.stack([(previous[0]+nxt[0])/2,(nxt[0]-previous[0])*4,
                    *((previous[k]+4*mid[k]+nxt[k])*(base.SECONDS/6) for k in (1,2,3)),
                    *(item*base.SECONDS for item in heat)])
                valid = np.isfinite(values).all(axis=0)
                total += np.where(valid,values,0)
                valid_count += valid
                daily_ps += (previous[-1]+nxt[-1])/8
                previous = nxt
            output = np.where(valid_count==4,total/4,np.nan)
            for key,field in zip(RAW,output):
                out[key][j]=field
            n_valid += (valid_count==4).sum(axis=(1,2))
            if pilot:
                residual = output[1]-output[2:].sum(axis=0)
                residual_moments[:,0] += np.isfinite(residual).sum(axis=(1,2))
                residual_moments[:,1] += np.nansum(residual,axis=(1,2))
                residual_moments[:,2] += np.nansum(residual**2,axis=(1,2))
            out["valid_intervals"][j]=valid_count
            out["surface_pressure"][j]=daily_ps
            if pilot or j%28==0:
                print(day.date(),"valid by pressure",(valid_count==4).sum(axis=(1,2)),flush=True)
        if any(analysis.absent.values()) or any(forecast.absent.values()):
            raise ValueError(f"Missing source times {analysis.absent} {forecast.absent}")
        out.method=METHOD
        out.pbs_job_id=os.environ.get("PBS_JOBID","interactive")
        out.complete=1
    tmp.replace(target)
    base.atomic_json(target.with_suffix(".json"),{"valid_cell_days":n_valid.tolist(),
        "analysis_missing":analysis.source_missing,"forecast_missing":forecast.source_missing,
        "pilot_residual_count_sum_sumsq":residual_moments.tolist() if pilot else None})
    print(target,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("year",type=int)
    p.add_argument("--pilot",action="store_true")
    args=p.parse_args()
    calculate(args.year,args.pilot)


if __name__=="__main__":
    main()
