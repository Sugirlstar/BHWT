"""Compute one JRA-3Q time sample with the original LWA budget algorithms."""
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'upstream/budget_Merra2_analysis'))
import lwa_qgpv_budget_cal as cal
import lwa_qgpv_budget_ref as ref
import lwa_qgpv_budget_flux as flux

HEATING = ['LRGHR', 'CNVHR', 'TTSWR', 'TTLWR', 'VDFHR']
FIELDS = ['QGPV', 'LWA', 'F_div', 'Fm_div', 'Fh_div'] + ['dAdt_' + n for n in HEATING]
H = 7000.0
Z = np.arange(0.0, 48001.0, 1000.0)
HEIGHT = Z[1:-1]
RHO = np.exp(-HEIGHT / H)
WEIGHT = RHO / RHO.sum()


def calculate_snapshot(fields, pressure, lat, lon):
    """Input arrays: (pressure, lat, lon); output arrays: (height, lat, lon)."""
    a, omega, r, cp = 6.378e6, 7.292e-5, 287.0, 1004.0
    kappa, dz, nz = r / cp, 1000.0, len(Z)
    plev, rho = 1000 * np.exp(-Z / H), np.exp(-Z / H)
    ny, nx, mid = len(lat), len(lon), len(lat) // 2
    dlat, dlon = np.deg2rad([lat[1] - lat[0], lon[1] - lon[0]])
    # Preserve the physical 2.5-degree boundary of the tested MERRA-2 setup.
    jb = int(round(2.5 / (lat[1] - lat[0])))
    jd = len(lat[mid:]) - jb
    cos2 = np.broadcast_to(np.abs(np.cos(np.deg2rad(lat)))[:, None], (ny, nx))
    sin2 = np.broadcast_to(np.sin(np.deg2rad(lat))[:, None], (ny, nx))
    cos3 = np.broadcast_to(cos2, (nz, ny, nx))
    sin3 = np.broadcast_to(sin2, (nz, ny, nx))
    dphi, area = a * dlat * cos2, a**2 * cos2 * dlat * dlon

    (term1, term2, theta0, q, avort, tbar, ubar, sn, ss, tn, ts,
     u, v, theta, temperature) = cal.qgpv(
        a, H, omega, kappa, jb, fields['U'], fields['V'], fields['T'],
        pressure, plev, Z, nz, lon, lat, sin3, cos3, cos2, dlat, dlon)
    lwa, _, _, qref, circulation, fawa, _ = cal.lwa_qgpv_cal(
        a, q, avort, nz, lon, lat, dphi, area)

    uref = np.full((nz, ny), np.nan)
    tref = np.full((nz, ny), np.nan)
    for hemisphere, source, target, stability, background in [
        (1, slice(mid, None), slice(mid + jb, None), sn, tn),
        (2, slice(0, mid + 1), slice(0, mid - jb + 1), ss, ts),
    ]:
        uref[:, target], tref[:, target] = ref.direct_solver(
            a, r, kappa, H, omega, 1, jb, jd, fawa[:, source], ubar[:, source],
            tbar[:, source], background, qref[:, source], stability,
            circulation[:, source], Z, dz, nz, lat, hemisphere)

    inner = slice(1, -1)
    horizontal = flux.horizontal_flux(
        a, r, H, lwa[inner], uref[inner], tref[inner], qref[inner], q[inner],
        u[inner], v[inner], theta[inner], sn[inner], ss[inner], cos3[inner],
        cos2, term2[inner], lat, lon, rho[inner], dphi, nz)
    _, fh_div, fh_column = flux.eddy_heat_flux(
        omega, tref, v, theta, theta0, cos2, sin2, term1, lat, lon, rho, dz, nz)
    result = dict(QGPV=q[inner], LWA=lwa[inner], F_div=horizontal[8],
                  Fm_div=horizontal[12], Fh_div=fh_div, Fh_div_column=fh_column)

    for name in HEATING:
        _, dq = cal.dqdt_diabatic(
            omega, fields[name].copy(), pressure, plev, term1, term2,
            theta0, nx, ny, sin3, nz)
        da, _, _ = cal.dAdt_diabatic_cal(q, qref, dq, nz, lon, lat, dphi, area)
        result['dAdt_' + name] = da[inner]
    return result
