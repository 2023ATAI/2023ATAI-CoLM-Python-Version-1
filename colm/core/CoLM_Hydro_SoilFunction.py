import numpy as np
import math
from numba import njit
from ..utils import global_cache

minsmp = -1.0e8


@njit(cache=True, fastmath=True)
def _get_derived_parameters_vGM_core(psi_s, alpha_vgm, n_vgm):
    m_vgm = 1.0 - 1.0 / n_vgm
    sc_vgm = (1.0 + (-alpha_vgm * psi_s) ** n_vgm) ** (-m_vgm)
    fc_vgm = 1.0 - (1.0 - sc_vgm ** (1.0 / m_vgm)) ** m_vgm
    return sc_vgm, fc_vgm


def get_derived_parameters_vGM(psi_s, alpha_vgm, n_vgm):
    return _get_derived_parameters_vGM_core(float(psi_s), float(alpha_vgm), float(n_vgm))


@njit(cache=True, fastmath=True)
def _soil_vliq_from_psi_campbell(psi, porsl, psi_s, prms0):
    if psi >= psi_s:
        return porsl
    return porsl * (psi / psi_s) ** (-1.0 / prms0)


@njit(cache=True, fastmath=True)
def _soil_vliq_from_psi_vGM(psi, porsl, vl_r, psi_s, prms0, prms1, prms3):
    if psi >= psi_s:
        return porsl
    m_vgm = 1.0 - 1.0 / prms1
    esat = (1.0 + (psi * (-prms0)) ** prms1) ** (-m_vgm) / prms3
    return (porsl - vl_r) * esat + vl_r


def soil_vliq_from_psi(psi, porsl, vl_r, psi_s, prms):
    if psi >= psi_s:
        return porsl
    if global_cache.nl_colm_default['Campbell_SOIL_MODEL']:
        return _soil_vliq_from_psi_campbell(float(psi), float(porsl), float(psi_s), float(prms[0]))
    if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
        return _soil_vliq_from_psi_vGM(float(psi), float(porsl), float(vl_r), float(psi_s),
                                        float(prms[0]), float(prms[1]), float(prms[3]))
    return 0.0


@njit(cache=True, fastmath=True)
def _soil_hk_from_psi_campbell(psi, psi_s, hksat, prms0):
    if psi >= psi_s:
        return hksat
    return hksat * (psi / psi_s) ** (-3.0 / prms0 - 2.0)


@njit(cache=True, fastmath=True)
def _soil_hk_from_psi_vGM(psi, psi_s, hksat, prms0, prms1, prms2, prms3, prms4):
    if psi >= psi_s:
        return hksat
    m_vgm = 1.0 - 1.0 / prms1
    term = abs(-prms0 * psi)
    pow_term = term ** prms1
    inner_part = 1.0 + pow_term
    if inner_part < 1e-15:
        inner_part = 1e-15
    inner_pow = inner_part ** (-m_vgm)
    esat = inner_pow / prms3
    return hksat * esat ** prms2 * ((1.0 - (1.0 - (esat * prms3) ** (1.0 / m_vgm)) ** m_vgm) / prms4) ** 2.0


def soil_hk_from_psi(psi, psi_s, hksat, prms):
    if psi >= psi_s:
        return hksat
    if global_cache.nl_colm_default['Campbell_SOIL_MODEL']:
        return _soil_hk_from_psi_campbell(float(psi), float(psi_s), float(hksat), float(prms[0]))
    if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
        return _soil_hk_from_psi_vGM(float(psi), float(psi_s), float(hksat),
                                     float(prms[0]), float(prms[1]), float(prms[2]),
                                     float(prms[3]), float(prms[4]))
    return 0.0


@njit(cache=True, fastmath=True)
def _soil_psi_from_vliq_campbell(vliq, porsl, psi_s, prms0):
    return psi_s * (vliq / porsl) ** (-prms0)


@njit(cache=True, fastmath=True)
def _soil_psi_from_vliq_vGM(vliq, porsl, vl_r, prms0, prms1, prms3):
    m_vgm = 1.0 - 1.0 / prms1
    esat = (vliq - vl_r) / (porsl - vl_r)
    return -((esat * prms3) ** (-1.0 / m_vgm) - 1.0) ** (1.0 / prms1) / prms0


def soil_psi_from_vliq(vliq, porsl, vl_r, psi_s, prms):
    if vliq >= porsl:
        return psi_s
    if vliq <= max(vl_r, 1.0e-8):
        return minsmp

    result = 0.0
    if global_cache.nl_colm_default['Campbell_SOIL_MODEL']:
        result = _soil_psi_from_vliq_campbell(float(vliq), float(porsl), float(psi_s), float(prms[0]))
    if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
        result = _soil_psi_from_vliq_vGM(float(vliq), float(porsl), float(vl_r),
                                         float(prms[0]), float(prms[1]), float(prms[3]))
    return max(result, minsmp)


@njit(cache=True, fastmath=True)
def _soil_psi_from_vliq_array_vGM(vliq, porsl, vl_r, psi_s, prms):
    n = porsl.shape[0]
    out = np.empty(n)
    for j in range(n):
        if vliq[j] >= porsl[j]:
            out[j] = psi_s[j]
        elif vliq[j] <= max(vl_r[j], 1.0e-8):
            out[j] = minsmp
        else:
            m_vgm = 1.0 - 1.0 / prms[j, 1]
            esat = (vliq[j] - vl_r[j]) / (porsl[j] - vl_r[j])
            term = (esat * prms[j, 3]) ** (-1.0 / m_vgm) - 1.0
            val = -term ** (1.0 / prms[j, 1]) / prms[j, 0]
            if val < minsmp:
                val = minsmp
            out[j] = val
    return out


def soil_psi_from_vliq_array(vliq, porsl, vl_r, psi_s, prms):
    vliq = np.asarray(vliq, dtype=np.float64)
    porsl = np.asarray(porsl, dtype=np.float64)
    vl_r = np.asarray(vl_r, dtype=np.float64)
    psi_s = np.asarray(psi_s, dtype=np.float64)
    prms_arr = np.asarray(prms, dtype=np.float64)
    # Original code did `result_prms = np.array(prms).T` — treat prms as (nparms, n) and transpose to (n, nparms).
    if prms_arr.ndim == 2 and prms_arr.shape[0] != porsl.shape[0]:
        prms_arr = prms_arr.T

    if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
        return _soil_psi_from_vliq_array_vGM(vliq, porsl, vl_r, psi_s, prms_arr)

    # Fallback (Campbell or unspecified)
    n = porsl.shape[0]
    out = np.zeros(n)
    for j in range(n):
        if vliq[j] >= porsl[j]:
            out[j] = psi_s[j]
        elif vliq[j] <= max(vl_r[j], 1.0e-8):
            out[j] = minsmp
        else:
            out[j] = psi_s[j] * (vliq[j] / porsl[j]) ** (-prms_arr[j, 0])
            if out[j] < minsmp:
                out[j] = minsmp
    return out
