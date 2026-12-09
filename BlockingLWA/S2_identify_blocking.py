"""Track daily blocking and seeding over the entire requested period; one hemisphere/event combination per job."""
import os
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
import pickle
import numpy as np
import pandas as pd
import xarray as xr
from common import settings, event_file, data_directory_name

from ref_blocking_core import identify


RESULT_NAMES = [
    'peaking_date', 'peaking_lon', 'peaking_lat', 'freq',
    'diversity_date', 'diversity_label', 'Total_date', 'Total_label', 'TypeI',
    'diversity_peaking_date', 'diversity_peaking_lon', 'diversity_peaking_lat',
]


def run_event(hemisphere, event, start, end, output, parameters):
    import cv2
    cv2.setNumThreads(1)
    print(f'{hemisphere} {event}: started (PID {os.getpid()})', flush=True)
    directory = output / data_directory_name(hemisphere, start, end)
    path = directory / f'LWA_{directory.name}.nc'
    with xr.open_dataset(path) as ds:
        # Preserve the reference SH slice, including the zero-valued equator.
        daily = ds.sel(lat=slice(1.25, 90) if hemisphere == 'NH' else slice(-90, 0)).load()
    dates = pd.date_range(start, end, freq='D')
    np.testing.assert_array_equal(daily.time.values, dates.values)
    result = identify(daily.LWA.values, daily.LWA_A.values, daily.LWA_C.values,
                      daily.lat.values, daily.lon.values, list(dates),
                      parameters[event.lower()], stationary=(event == 'Blocking'))
    # Match the reference: one pickle.dump per original return value, no conversion.
    for field, obj in zip(RESULT_NAMES, result):
        path = event_file(output, event, field, hemisphere, start, end)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('wb') as f:
            pickle.dump(obj, f)
    print(f'{hemisphere}: {len(result[6])} {event.lower()} events saved', flush=True)
    del result


def main():
    cfg, dataset, start, end, workers, output = settings(__doc__)
    hemisphere = os.environ['HEMISPHERE']
    event = os.environ['EVENT']
    if hemisphere not in ['NH', 'SH'] or event not in ['Blocking', 'Seeding']:
        raise ValueError('Use HEMISPHERE=NH/SH and EVENT=Blocking/Seeding')
    run_event(hemisphere, event, start, end, output, cfg)



if __name__ == '__main__':
    main()
