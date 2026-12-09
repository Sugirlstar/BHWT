"""Readable ridge identification and consecutive-day matching on a periodic grid.

Peak detection, area segmentation, and core handling are selected by configuration.
"""
import heapq
from itertools import count

import numpy as np
from scipy import ndimage


def components(mask, connectivity=8):
    """Connected labels, periodic longitude; no latitude wrapping."""
    labels,n=ndimage.label(mask,structure=ndimage.generate_binary_structure(2,2 if connectivity==8 else 1))
    parent=np.arange(n+1)
    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for y in range(mask.shape[0]):
        for dy in ([-1,0,1] if connectivity==8 else [0]):
            yy=y+dy
            if 0<=yy<mask.shape[0]:
                a,b=labels[y,0],labels[yy,-1]
                if a and b:parent[root(b)]=root(a)
    lookup=np.array([root(i) for i in range(n+1)])
    ids=np.unique(lookup[labels]);mapping={v:i+1 for i,v in enumerate(ids[ids>0])}
    remap=np.zeros(n+1,int)
    for i in range(1,n+1):remap[i]=mapping[lookup[i]]
    return remap[labels].astype('int32')


def cell_areas(lat,lon,radius=6371.):
    dy=abs(lat[1]-lat[0]);dx=abs(lon[1]-lon[0])
    band=np.sin(np.deg2rad(np.minimum(lat+dy/2,90)))-np.sin(np.deg2rad(np.maximum(lat-dy/2,-90)))
    return np.broadcast_to(radius**2*band[:,None]*np.deg2rad(dx),(len(lat),len(lon)))


def statistics(indices,eddy,lat,lon,area):
    y,x=np.unravel_index(indices,eddy.shape);a=area[y,x];v=eddy[y,x];w=a*v
    phi=np.deg2rad(lat[y]);lam=np.deg2rad(lon[x])
    xx=np.sum(w*np.cos(phi)*np.cos(lam));yy=np.sum(w*np.cos(phi)*np.sin(lam));zz=np.sum(w*np.sin(phi))
    norm=np.sqrt(xx*xx+yy*yy+zz*zz)
    clat=float(np.rad2deg(np.arctan2(zz,np.hypot(xx,yy)))) if norm>1e-12*np.sum(abs(w)) else np.nan
    clon=float(np.rad2deg(np.arctan2(yy,xx))%360) if norm>1e-12*np.sum(abs(w)) else np.nan
    # Smallest longitude arc containing the mask; west/east may straddle 0.
    unique=np.unique(lon[x]);gaps=np.diff(np.r_[unique,unique[0]+360]);k=int(np.argmax(gaps))
    return dict(centroid_lat=clat,centroid_lon=clon,maximum_eddy_anomaly_gpm=float(v.max()),
                mean_eddy_anomaly_gpm=float(np.sum(a*v)/a.sum()),intensity_gpm_km2=float(w.sum()),
                area_km2=float(a.sum()),grid_count=len(indices),south=float(lat[y].min()),north=float(lat[y].max()),
                west=float(unique[(k+1)%len(unique)]),east=float(unique[k]),longitude_span_deg=float(360-gaps[k]))


def periodic_watershed(eddy, mask, markers, connectivity):
    """Flood a component that touches every longitude, with periodic neighbors."""
    offsets = np.argwhere(ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1)) - 1
    offsets = [(dy, dx) for dy, dx in offsets.tolist() if dy or dx]
    ny, nx = mask.shape
    order = count()
    queue = [(-eddy[y, x], next(order), y, x, markers[y, x])
             for y, x in np.argwhere(markers)]
    heapq.heapify(queue)
    labels = markers.copy()
    visited = np.zeros_like(mask)
    while queue:
        level, _, y, x, label = heapq.heappop(queue)
        if visited[y, x] or (labels[y, x] and labels[y, x] != label):
            continue
        visited[y, x] = True
        labels[y, x] = label
        for dy, dx in offsets:
            yy, xx = y+dy, (x+dx) % nx
            if 0 <= yy < ny and mask[yy, xx] and not visited[yy, xx] and not labels[yy, xx]:
                heapq.heappush(queue, (max(level, -eddy[yy, xx]), next(order), yy, xx, label))
    assert np.array_equal(labels > 0, mask)
    return labels


def segment_peak_areas(eddy, full, peaks, connectivity):
    from skimage.segmentation import watershed

    markers = np.zeros(full.shape, dtype=np.int32)
    markers[peaks] = np.arange(1, peaks.sum()+1)
    segmented = np.zeros_like(full)
    footprint = ndimage.generate_binary_structure(2, 2 if connectivity == 8 else 1)
    for component in np.unique(full[peaks]):
        mask = full == component
        seeds = np.where(mask, markers, 0)
        ids = seeds[peaks & mask]
        if len(ids) == 1:
            segmented[mask] = ids[0]
            continue
        empty_columns = np.flatnonzero(~mask.any(axis=0))
        if len(empty_columns):
            # Cut in an empty longitude column to preserve seam-crossing connections.
            cut = empty_columns[0]
            local = watershed(np.roll(-eddy, -cut, axis=1),
                              np.roll(seeds, -cut, axis=1), connectivity=footprint,
                              mask=np.roll(mask, -cut, axis=1))
            labels = np.roll(local, cut, axis=1)
        else:
            labels = periodic_watershed(eddy, mask, seeds, connectivity)
        assert (labels[mask] > 0).all()
        segmented[mask] = labels[mask]
    np.testing.assert_array_equal(segmented[peaks], markers[peaks])
    return segmented


def local_peaks(eddy, threshold, strict, plateaus=None):
    """Return one marker per local maximum, including flat tops when enabled."""
    neighbors = np.maximum.reduce([
        np.roll(np.roll(eddy, dy, axis=0), dx, axis=1)
        for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx
    ])
    peaks = (eddy >= threshold) & (eddy > neighbors)
    peaks[[0, -1], :] = False
    if strict:
        return peaks

    ny, nx = eddy.shape
    checked = set()
    for y, x in np.argwhere((eddy >= threshold) & (eddy == neighbors)):
        start = (int(y), int(x))
        if start in checked:
            continue
        height = eddy[start]
        plateau = [start]
        checked.add(start)
        is_maximum = True
        for yy, xx in plateau:
            for dy in (-1, 0, 1):
                if not 0 <= yy+dy < ny:
                    continue
                for dx in (-1, 0, 1):
                    neighbor = (yy+dy, (xx+dx) % nx)
                    value = eddy[neighbor]
                    if value > height:
                        is_maximum = False
                    if value == height and neighbor not in checked:
                        checked.add(neighbor)
                        plateau.append(neighbor)
        interior = [cell for cell in plateau if 0 < cell[0] < ny-1]
        if is_maximum and interior:
            marker = min(interior)
            peaks[marker] = True
            if plateaus is not None:
                plateaus[marker] = interior
    return peaks


def suppress_nearby_peaks(eddy, full, peaks, lat, lon, separation):
    """Keep the strongest peak within the angular exclusion radius per region."""
    y, x = np.nonzero(peaks)
    phi, lam = np.deg2rad(lat[y]), np.deg2rad(lon[x])
    vectors = np.column_stack((np.cos(phi)*np.cos(lam), np.cos(phi)*np.sin(lam), np.sin(phi)))
    cutoff = np.cos(np.deg2rad(separation))
    retained = np.zeros_like(peaks)
    for region in np.unique(full[y, x]):
        candidates = np.flatnonzero(full[y, x] == region)
        candidates = candidates[np.argsort(-eddy[y[candidates], x[candidates]], kind='stable')]
        kept = []
        for i in candidates:
            if not kept or (vectors[kept] @ vectors[i] < cutoff-1e-14).all():
                retained[y[i], x[i]] = True
                kept.append(i)
    return retained


def identify(eddy,lat,lon,params):
    """Identify daily peaks and their associated area and tracking core."""
    if not np.isfinite(eddy).all():raise ValueError('Missing Z500: no silent filling')
    threshold = params['threshold_gpm']
    connectivity = params['connectivity']
    grouped = params.get('average_local_maxima_per_area', False)
    plateaus = {} if grouped else None
    peaks = local_peaks(eddy, threshold, params.get('strict_eight_neighbor_maximum', True), plateaus)
    full = components(eddy >= threshold, connectivity)
    area = cell_areas(lat, lon, params['earth_radius_km'])
    if params.get('area_segmentation') == 'watershed':
        separation = params.get('minimum_watershed_peak_separation_deg')
        if separation is not None:
            peaks = suppress_nearby_peaks(eddy, full, peaks, lat, lon, separation)
        full = segment_peak_areas(eddy, full, peaks, connectivity)
    objects=[];cores=[]
    for y,x in np.argwhere(peaks):
        cutoff=eddy[y,x]-params['core_drop_gpm']
        if params['core_floor_at_area_threshold']:cutoff=max(threshold,cutoff)
        region = int(full[y, x])
        core_mask = eddy >= cutoff
        if params.get('restrict_core_to_watershed_area'):
            core_mask &= full == region
        labels = components(core_mask, connectivity)
        core=np.flatnonzero(labels.ravel()==labels[y,x])
        ix=np.flatnonzero(full.ravel()==region)
        row=statistics(ix,eddy,lat,lon,area)
        c=statistics(core,eddy,lat,lon,area)
        row.update(core_centroid_lat=c['centroid_lat'],core_centroid_lon=c['centroid_lon'],core_grid_count=len(core),
                   core_threshold_gpm=float(cutoff),area_component_id=region,peak_lat=float(lat[y]),peak_lon=float(lon[x]),
                   local_peak_gpm=float(eddy[y,x]))
        # Track/peak intensity belongs to this local peak, not a different peak
        # elsewhere in the shared full threshold component.
        row['maximum_eddy_anomaly_gpm']=float(eddy[y,x])
        objects.append(row);cores.append(core)
    if grouped:
        merged_objects, merged_cores = [], []
        by_region = {}
        for i, row in enumerate(objects):
            by_region.setdefault(row['area_component_id'], []).append(i)
        for indices in by_region.values():
            strongest = max(indices, key=lambda i: objects[i]['local_peak_gpm'])
            row = objects[strongest].copy()
            vectors = []
            for i in indices:
                obj = objects[i]
                y = np.searchsorted(lat, obj['peak_lat'])
                x = np.searchsorted(lon, obj['peak_lon'])
                ys, xs = np.asarray(plateaus.get((y, x), [(y, x)])).T
                phi, lam = np.deg2rad(lat[ys]), np.deg2rad(lon[xs])
                vector = np.array([np.mean(np.cos(phi)*np.cos(lam)),
                                   np.mean(np.cos(phi)*np.sin(lam)), np.mean(np.sin(phi))])
                vectors.append(vector/np.linalg.norm(vector))
            x, y, z = np.mean(vectors, axis=0)
            core = np.unique(np.concatenate([cores[i] for i in indices]))
            row.update(core_centroid_lat=float(np.rad2deg(np.arctan2(z, np.hypot(x, y)))),
                       core_centroid_lon=float(np.rad2deg(np.arctan2(y, x)) % 360),
                       core_grid_count=len(core),
                       core_threshold_gpm=min(objects[i]['core_threshold_gpm'] for i in indices))
            merged_objects.append(row)
            merged_cores.append(core)
        return merged_objects, merged_cores, full
    return objects,cores,full


def link(previous,current,previous_cores,current_cores,params):
    """One-to-one eligible links; greedy overlap priority, then longitude drift.

    Splits/merges are recorded as candidate edges; an unselected child starts
    a new event. Tracking uses core centroids, never expanded-area centroids.
    """
    edges=[]
    for i,a in enumerate(previous):
        for j,b in enumerate(current):
            drift=abs((b['core_centroid_lon']-a['core_centroid_lon']+180)%360-180)
            if not np.isfinite(drift) or drift>params['maximum_longitude_displacement_deg']:continue
            overlap=int(np.intersect1d(previous_cores[i],current_cores[j],assume_unique=True).size)
            if overlap>=params['minimum_overlap_gridpoints']:edges.append((i,j,overlap,float(drift)))
    chosen={};used=set()
    def priority(edge):
        i, j, overlap, drift = edge
        peak_gap = 0
        if params.get('match_peak_height_tiebreak'):
            peak_gap = abs(previous[i]['local_peak_gpm'] - current[j]['local_peak_gpm'])
        return -overlap, drift, peak_gap, i, j

    for i,j,n,d in sorted(edges,key=priority):
        if i not in used and j not in chosen:chosen[j]=i;used.add(i)
    return chosen,edges


def event_mask(mask_file, observation, kind='area'):
    """Load one event-day boolean mask using event_days.csv mask_observation.

    kind='area' or 'core'. Ragged storage supports multiple events sharing pixels.
    This helper reads only the selected membership, not the full time series.
    """
    from netCDF4 import Dataset
    if kind not in ['area','core']:raise ValueError(kind)
    with Dataset(mask_file) as ds:
        start=int(ds[f'{kind}_start'][observation]);count=int(ds[f'{kind}_count'][observation])
        indices=np.asarray(ds[f'{kind}_grid_index'][start:start+count])
        mask=np.zeros((len(ds.dimensions['lat']),len(ds.dimensions['lon'])),bool)
        mask.ravel()[indices]=True
    return mask
