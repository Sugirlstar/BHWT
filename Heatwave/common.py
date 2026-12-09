"""JRA3Q adaptation of upstream/HWidentify_NorthAmerica.ipynb."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import yaml
from scipy import ndimage

DEFAULT = Path(__file__).resolve().parents[1] / 'config/variations/Heatwave_NH_daily_MJJAS_1980_2025.yaml'


def settings():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=Path, default=DEFAULT)
    cfg = yaml.safe_load(parser.parse_args().config.read_text())
    out = Path(cfg['output']['data_root']) / cfg['output']['directory']
    out.mkdir(parents=True, exist_ok=True)
    return cfg, out


def filename(cfg, stem):
    return f"{stem}_{cfg['output']['directory']}_{cfg['output']['suffix']}.nc"


def calendar_days(time):
    dates = pd.DatetimeIndex(time)
    days = dates.dayofyear.to_numpy().copy()
    days[(dates.month == 2) & (dates.day == 29)] = 59
    days[dates.is_leap_year & (dates.month > 2)] -= 1
    return days


def cell_areas(lat, lon, radius):
    # Latitude centers include the poles; clip inferred edges to +/-90.
    edges = np.clip(np.r_[lat[0] - np.diff(lat)[0]/2,
                          (lat[:-1]+lat[1:])/2, lat[-1]+np.diff(lat)[-1]/2], -90, 90)
    strip = radius**2 * np.diff(np.sin(np.deg2rad(edges)))
    return strip[:, None] * np.deg2rad(np.diff(lon)[0]) * np.ones((1, len(lon)))


def clusters(mask, lat, lon, area, minimum_area):
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    parent = np.arange(count + 1)

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    # Join all 8-neighbor pairs across the periodic seam.
    for y in range(len(lat)):
        for yy in range(max(0, y-1), min(len(lat), y+2)):
            a, b = labels[y, 0], labels[yy, -1]
            if a and b:
                parent[root(b)] = root(a)
    lookup = np.array([root(i) for i in range(count+1)])
    labels = lookup[labels]
    sizes = np.bincount(labels.ravel(), weights=area.ravel(), minlength=count+1)
    result = []
    for label in np.flatnonzero(sizes >= minimum_area):
        if label == 0:
            continue
        indices = np.flatnonzero(labels.ravel() == label)
        y, x = np.unravel_index(indices, labels.shape)
        # Ordinary gridpoint center upstream; circular longitude at global seam.
        angle = np.deg2rad(lon[x])
        cx = np.rad2deg(np.arctan2(np.sin(angle).mean(), np.cos(angle).mean())) % 360
        result.append({'indices': indices, 'center': (lat[y].mean(), cx),
                       'area': float(sizes[label])})
    return result


def track(daily, shift, duration):
    """Preserve upstream greedy visitation, including rejected short tracks."""
    used = [set() for _ in daily]
    events = []
    for day, components in enumerate(daily):
        for ci, component in enumerate(components):
            if ci in used[day]:
                continue
            used[day].add(ci)
            event = [(day, component)]
            for following in range(day+1, len(daily)):
                candidates = []
                lat0, lon0 = event[-1][1]['center']
                for cj, nxt in enumerate(daily[following]):
                    if cj in used[following]:
                        continue
                    dy = abs(nxt['center'][0] - lat0)
                    dx = abs((nxt['center'][1] - lon0 + 180) % 360 - 180)
                    if dy < shift and dx < shift:
                        candidates.append((np.hypot(dy, dx), cj))
                if not candidates:
                    break
                _, cj = min(candidates)
                used[following].add(cj)
                event.append((following, daily[following][cj]))
            if len(event) >= duration:
                events.append(event)
    return events


def season_mask(dates, identification):
    dates = pd.DatetimeIndex(dates)
    selected = dates.month.isin(identification['months'])
    if 'season_start' in identification:
        selected &= dates >= pd.Timestamp(identification['season_start'])
    if 'season_end' in identification:
        selected &= dates <= pd.Timestamp(identification['season_end'])
    return selected
