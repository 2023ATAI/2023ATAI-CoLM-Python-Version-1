import numpy as np
import math
from numba import njit
from ..utils import global_cache

_TFRZ = 273.16
_C_WATER = 4.188e6
_C_ICE = 1.94153e6
_K_AIR = 0.024
_K_WATER = 0.57
_K_ICE = 2.29


@njit(cache=True, fastmath=True)
def _soil_hcap_cond_core(vf_gravels_s, vf_om_s, vf_sand_s, vf_pores_s,
                         wf_gravels_s, wf_sand_s, k_solids, csol, kdry,
                         ksat_u, ksat_f, BA_alpha, BA_beta, temperature,
                         vf_water, vf_ice, scheme):
    hcap = csol + vf_water * _C_WATER + vf_ice * _C_ICE
    a = vf_gravels_s + vf_sand_s
    sr = (vf_water + vf_ice) / vf_pores_s
    if sr > 1.0:
        sr = 1.0

    thk = 0.0

    if sr >= 1.0e-10:
        ke = 0.0
        if scheme == 1:
            if temperature > _TFRZ:
                ke = math.log10(sr) + 1.0
            else:
                ke = sr
        elif scheme == 2:
            if temperature > _TFRZ:
                if a > 0.4:
                    ke = 0.7 * math.log10(max(sr, 0.05)) + 1.0
                else:
                    ke = math.log10(max(sr, 0.1)) + 1.0
            else:
                ke = sr
        elif scheme == 3:
            if temperature > _TFRZ:
                if a > 0.40:
                    kappa = 4.60
                elif a > 0.25:
                    kappa = 3.55
                elif a > 0.01:
                    kappa = 1.90
                else:
                    kappa = 0.60
            else:
                if a > 0.40:
                    kappa = 1.70
                elif a > 0.25:
                    kappa = 0.95
                elif a > 0.01:
                    kappa = 0.85
                else:
                    kappa = 0.25
            ke = kappa * sr / (1.0 + (kappa - 1.0) * sr)
        elif scheme == 4:
            if temperature > _TFRZ:
                inner = (1.0 / (1.0 + math.exp(-BA_beta * sr))) ** 3 - ((1.0 - sr) / 2.0) ** 3
                ke = sr ** (0.5 * (1.0 + vf_om_s - BA_alpha * vf_sand_s - vf_gravels_s)) * inner ** (1.0 - vf_om_s)
            else:
                ke = sr ** (1.0 + vf_om_s)
        elif scheme == 5:
            if a > 0.4:
                alpha = 0.728
                beta = 1.165
            else:
                alpha = 0.37
                beta = 1.29
            if temperature > _TFRZ:
                ke = math.exp(alpha * (1.0 - sr ** (alpha - beta)))
            else:
                ke = sr
    else:
        ke = 0.0

    if 1 <= scheme <= 5:
        if ke < 0.0:
            ke = 0.0
        if ke > 1.0:
            ke = 1.0
        if temperature > _TFRZ:
            thk = (ksat_u - kdry) * ke + kdry
        else:
            thk = (ksat_f - kdry) * ke + kdry

    if scheme == 6:
        a = wf_gravels_s + wf_sand_s
        aa = 0.0237 - 0.0175 * a ** 3
        nwm = 0.088 - 0.037 * a ** 3
        x = 0.6 - 0.3 * a ** 3
        if sr < 1.0e-6:
            nw_nwm = 0.0
        else:
            nw_nwm = math.exp(1.0 - sr ** (-x))

        if temperature > _TFRZ:
            thk = k_solids * aa + (1.0 - vf_pores_s - aa + nwm) ** 2 \
                  / ((1.0 - vf_pores_s - aa) / k_solids + nwm / (_K_WATER * nw_nwm + _K_AIR * (1.0 - nw_nwm))) \
                  + _K_WATER * (vf_pores_s * sr - nwm * nw_nwm) \
                  + _K_AIR * (vf_pores_s * (1.0 - sr) - nwm * (1.0 - nw_nwm))
        else:
            thk = k_solids * aa + (1.0 - vf_pores_s - aa + nwm) ** 2 \
                  / ((1.0 - vf_pores_s - aa) / k_solids + nwm / (_K_ICE * nw_nwm + _K_AIR * (1.0 - nw_nwm))) \
                  + _K_ICE * (vf_pores_s * sr - nwm * nw_nwm) \
                  + _K_AIR * (vf_pores_s * (1.0 - sr) - nwm * (1.0 - nw_nwm))

    if scheme == 7:
        if sr * vf_pores_s <= 0.09:
            ga = 0.013 + 0.944 * sr * vf_pores_s
        else:
            ga = 0.333 - (1.0 - sr) * vf_pores_s / vf_pores_s * (0.333 - 0.035)
        gc = 1.0 - 2.0 * ga

        if temperature > _TFRZ:
            aa = (2.0 / (1.0 + (_K_AIR / _K_WATER - 1.0) * ga) +
                  1.0 / (1.0 + (_K_AIR / _K_WATER - 1.0) * gc)) / 3.0
            aaa = (2.0 / (1.0 + (k_solids / _K_WATER - 1.0) * 0.125) +
                   1.0 / (1.0 + (k_solids / _K_WATER - 1.0) * (1.0 - 2.0 * 0.125))) / 3.0
            thk = (sr * vf_pores_s * _K_WATER + (1.0 - sr) * vf_pores_s * aa * _K_AIR
                   + (1.0 - vf_pores_s) * aaa * k_solids) \
                  / (sr * vf_pores_s + (1.0 - sr) * vf_pores_s * aa + (1.0 - vf_pores_s) * aaa)
        else:
            aa = (2.0 / (1.0 + (_K_AIR / _K_ICE - 1.0) * ga) +
                  1.0 / (1.0 + (_K_AIR / _K_ICE - 1.0) * gc)) / 3.0
            aaa = (2.0 / (1.0 + (k_solids / _K_ICE - 1.0) * 0.125) +
                   1.0 / (1.0 + (k_solids / _K_ICE - 1.0) * (1.0 - 2.0 * 0.125))) / 3.0
            thk = (sr * vf_pores_s * _K_ICE + (1.0 - sr) * vf_pores_s * aa * _K_AIR
                   + (1.0 - vf_pores_s) * aaa * k_solids) \
                  / (sr * vf_pores_s + (1.0 - sr) * vf_pores_s * aa + (1.0 - vf_pores_s) * aaa)

    if scheme == 8:
        beta = -0.303 * ksat_u - 0.201 * wf_sand_s + 1.532
        if vf_water > 0.01:
            ke = (1.0 + (vf_pores_s / beta) ** (-beta)) / (1.0 + (vf_water / beta) ** (-beta))
        else:
            ke = 0.0
        if ke < 0.0:
            ke = 0.0
        if ke > 1.0:
            ke = 1.0
        if temperature > _TFRZ:
            thk = (ksat_u - kdry) * ke + kdry
        else:
            thk = (ksat_f - kdry) * ke + kdry

    return hcap, thk


def soil_hcap_cond(vf_gravels_s, vf_om_s, vf_sand_s, vf_pores_s,
                   wf_gravels_s, wf_sand_s, k_solids, csol, kdry,
                   ksat_u, ksat_f, BA_alpha, BA_beta, temperature,
                   vf_water, vf_ice, thk):
    scheme = int(global_cache.nl_colm_default['DEF_THERMAL_CONDUCTIVITY_SCHEME'])
    return _soil_hcap_cond_core(float(vf_gravels_s), float(vf_om_s), float(vf_sand_s),
                                float(vf_pores_s), float(wf_gravels_s), float(wf_sand_s),
                                float(k_solids), float(csol), float(kdry),
                                float(ksat_u), float(ksat_f),
                                float(BA_alpha), float(BA_beta), float(temperature),
                                float(vf_water), float(vf_ice), scheme)


@njit(cache=True, fastmath=True, parallel=False)
def _soil_hcap_cond_array_core(vf_gravels_s, vf_om_s, vf_sand_s, vf_pores_s,
                               wf_gravels_s, wf_sand_s, k_solids, csol, kdry,
                               ksat_u, ksat_f, BA_alpha, BA_beta, temperature,
                               vf_water, vf_ice, scheme):
    n = temperature.shape[0]
    hcap = np.empty(n)
    thk = np.empty(n)
    for i in range(n):
        h, t = _soil_hcap_cond_core(
            float(vf_gravels_s[i]) if hasattr(vf_gravels_s, 'shape') else float(vf_gravels_s),
            float(vf_om_s[i]) if hasattr(vf_om_s, 'shape') else float(vf_om_s),
            float(vf_sand_s[i]) if hasattr(vf_sand_s, 'shape') else float(vf_sand_s),
            float(vf_pores_s[i]) if hasattr(vf_pores_s, 'shape') else float(vf_pores_s),
            float(wf_gravels_s[i]) if hasattr(wf_gravels_s, 'shape') else float(wf_gravels_s),
            float(wf_sand_s[i]) if hasattr(wf_sand_s, 'shape') else float(wf_sand_s),
            float(k_solids[i]) if hasattr(k_solids, 'shape') else float(k_solids),
            float(csol[i]) if hasattr(csol, 'shape') else float(csol),
            float(kdry[i]) if hasattr(kdry, 'shape') else float(kdry),
            float(ksat_u[i]) if hasattr(ksat_u, 'shape') else float(ksat_u),
            float(ksat_f[i]) if hasattr(ksat_f, 'shape') else float(ksat_f),
            float(BA_alpha[i]) if hasattr(BA_alpha, 'shape') else float(BA_alpha),
            float(BA_beta[i]) if hasattr(BA_beta, 'shape') else float(BA_beta),
            float(temperature[i]), float(vf_water[i]), float(vf_ice[i]), scheme)
        hcap[i] = h
        thk[i] = t
    return hcap, thk


def _as_array(x, n):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 0:
        a = np.full(n, float(a))
    return a


def soil_hcap_cond_array(vf_gravels_s, vf_om_s, vf_sand_s, vf_pores_s,
                         wf_gravels_s, wf_sand_s, k_solids, csol, kdry,
                         ksat_u, ksat_f, BA_alpha, BA_beta, temperature,
                         vf_water, vf_ice, thk):
    scheme = int(global_cache.nl_colm_default['DEF_THERMAL_CONDUCTIVITY_SCHEME'])
    temperature = np.asarray(temperature, dtype=np.float64)
    n = temperature.shape[0]
    args = [_as_array(x, n) for x in (vf_gravels_s, vf_om_s, vf_sand_s, vf_pores_s,
                                       wf_gravels_s, wf_sand_s, k_solids, csol, kdry,
                                       ksat_u, ksat_f, BA_alpha, BA_beta,
                                       vf_water, vf_ice)]

    hcap = np.empty(n)
    thk_out = np.empty(n)
    for i in range(n):
        h, t = _soil_hcap_cond_core(
            args[0][i], args[1][i], args[2][i], args[3][i],
            args[4][i], args[5][i], args[6][i], args[7][i], args[8][i],
            args[9][i], args[10][i], args[11][i], args[12][i],
            temperature[i], args[13][i], args[14][i], scheme)
        hcap[i] = h
        thk_out[i] = t
    return hcap, thk_out
