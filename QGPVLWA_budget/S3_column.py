"""Reduce each daily field over height, reading and writing one day at a time."""
import argparse
from pathlib import Path
import numpy as np
from netCDF4 import Dataset

VARIABLES = ['QGPV', 'LWA', 'F_div', 'Fm_div', 'dAdt_LRGHR',
             'dAdt_CNVHR', 'dAdt_TTSWR', 'dAdt_TTLWR', 'dAdt_VDFHR']

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('variable', choices=VARIABLES)
    parser.add_argument('--root', type=Path, default=Path('/glade/derecho/scratch/yanjunhu/BHWT/data'))
    args = parser.parse_args()
    name = args.variable
    column_name = name + '_column'
    stamp = '19800101_20251231'
    source = args.root / f'{name}_{stamp}.nc'
    output = args.root / f'{column_name}_{stamp}.nc'

    with Dataset(source) as src, Dataset(output, 'w', format='NETCDF4') as dst:
        dst.setncatts({k: src.getncattr(k) for k in src.ncattrs()})
        for key in ['time', 'lat', 'lon']:
            dst.createDimension(key, None if key == 'time' else len(src.dimensions[key]))
            v = src[key]
            coord = dst.createVariable(key, v.dtype, (key,))
            coord.setncatts({k: v.getncattr(k) for k in v.ncattrs() if k != '_FillValue'})
            coord[:] = v[:]
        var = dst.createVariable(column_name, 'f4', ('time', 'lat', 'lon'),
                                 zlib=True, complevel=4, shuffle=True,
                                 chunksizes=(1, len(src.dimensions['lat']), len(src.dimensions['lon'])),
                                 fill_value=np.float32(np.nan))
        var.units = src[name].units
        var.long_name = column_name
        var.cell_methods = 'time: mean height: mean'
        formula = 'mean(field, height)' if name == 'QGPV' else 'sum(field * column_weight, height)'
        dst.column_formula = formula + '; NaNs propagate (skipna=False)'
        dst.source_file = str(source)
        dst.vertical_range_m = [float(src['height'][0]), float(src['height'][-1])]
        if name != 'QGPV':
            weights = np.asarray(src['column_weight'][:], dtype='float64')
            var.comment = 'Density-weighted mean using source column_weight; no renormalization for missing levels'
        else:
            var.comment = 'Arithmetic mean over saved pseudoheight levels'
        for i in range(len(src.dimensions['time'])):
            field = np.ma.asarray(src[name][i], dtype='float64').filled(np.nan)
            column = field.mean(axis=0) if name == 'QGPV' else (field * weights[:, None, None]).sum(axis=0)
            var[i] = column.astype('float32')
            if (i + 1) % 365 == 0:
                print(f'{name}: {i + 1}/{len(src.dimensions["time"])} days', flush=True)
    print(f'SAVED {output}', flush=True)
