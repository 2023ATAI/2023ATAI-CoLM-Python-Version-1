import numpy as np
from numba import njit
from . import CoLM_Hydro_SoilFunction
from ..utils import global_cache

# Hardcoded physical constants
_TFRZ = 273.16
_HFUS = 0.3336e6
_GRAV = 9.80616


@njit(cache=True, fastmath=True)
def _meltf_core(patchtype, lb, len_array, nl_soil, deltim,
                fact, brr, hs, hs_soil, hs_snow, fsno, dhsdT,
                t_soisno_bef, t_soisno, wliq_soisno, wice_soisno,
                scv, snowdp, supercool,
                use_supercool, split_soilsnow):
    hm = np.zeros(len_array)
    xm = np.zeros(len_array)
    imelt = np.zeros(len_array)

    wice0 = wice_soisno.copy()
    wliq0 = wliq_soisno.copy()
    wmass0 = wice_soisno + wliq_soisno

    sm = 0.0
    xmf = 0.0

    we = 0.0
    if lb <= 0:
        upper = -lb + 1
        for j in range(upper):
            we += wice_soisno[j] + wliq_soisno[j]

    interface_j = len_array - nl_soil

    # Melt / freeze identification
    for j in range(len_array):
        if wice_soisno[j] > 0.0 and t_soisno[j] > _TFRZ:
            imelt[j] = 1
            t_soisno[j] = _TFRZ

        if lb < 1 and j < interface_j:
            if wliq_soisno[j] > 0.0 and t_soisno[j] < _TFRZ:
                imelt[j] = 2
                t_soisno[j] = _TFRZ
        else:
            if use_supercool:
                if wliq_soisno[j] > supercool[j] and t_soisno[j] < _TFRZ:
                    imelt[j] = 2
                    t_soisno[j] = _TFRZ
            else:
                if wliq_soisno[j] > 0.0 and t_soisno[j] < _TFRZ:
                    imelt[j] = 2
                    t_soisno[j] = _TFRZ

    if lb == 1 and scv > 0.0:
        if t_soisno[0] > _TFRZ:
            imelt[0] = 1
            t_soisno[0] = _TFRZ

    # Energy surplus / deficit
    for j in range(len_array):
        if imelt[j] > 0:
            tinc = t_soisno[j] - t_soisno_bef[j]
            if j > 0:
                if (lb < 1) and (j == interface_j) and split_soilsnow and (patchtype < 3):
                    hm[j] = hs_soil + (1.0 - fsno) * dhsdT * tinc + brr[j] - tinc / fact[j]
                else:
                    hm[j] = brr[j] - tinc / fact[j]
            else:
                if (lb < 1 and j == interface_j) or (not split_soilsnow) or patchtype == 3:
                    hm[j] = hs + dhsdT * tinc + brr[j] - tinc / fact[j]
                else:
                    hm[j] = hs_snow + fsno * dhsdT * tinc + brr[j] - tinc / fact[j]

    for j in range(len_array):
        if imelt[j] == 1 and hm[j] < 0.0:
            hm[j] = 0.0
            imelt[j] = 0
        if imelt[j] == 2 and hm[j] > 0.0:
            hm[j] = 0.0
            imelt[j] = 0

    # Melting / freezing rates and updates
    for j in range(len_array):
        if imelt[j] > 0 and abs(hm[j]) > 0.0:
            xm[j] = hm[j] * deltim / _HFUS

            if j == 1 - lb and lb == 1 and scv > 0.0 and xm[j] > 0.0:
                temp1 = scv
                scv = max(0.0, temp1 - xm[j])
                propor = scv / temp1
                snowdp = propor * snowdp
                heatr = hm[j] - _HFUS * (temp1 - scv) / deltim
                if heatr > 0.0:
                    xm[j] = heatr * deltim / _HFUS
                    hm[j] = heatr
                else:
                    xm[j] = 0.0
                    hm[j] = 0.0
                sm = max(0.0, temp1 - scv) / deltim
                xmf = _HFUS * sm

            heatr = 0.0
            if xm[j] > 0.0:
                wice_soisno[j] = max(0.0, wice0[j] - xm[j])
                heatr = hm[j] - _HFUS * (wice0[j] - wice_soisno[j]) / deltim
            else:
                temp_flag = 0
                if lb < 0:
                    temp_flag = -lb
                if j <= temp_flag:
                    wice_soisno[j] = min(wmass0[j], wice0[j] - xm[j])
                else:
                    if use_supercool:
                        if wmass0[j] < supercool[j]:
                            wice_soisno[j] = 0.0
                        else:
                            sc_idx = j - 1 if j > 0 else 0
                            wice_soisno[j] = min(wmass0[j] - supercool[sc_idx], wice0[j] - xm[j])
                    else:
                        wice_soisno[j] = min(wmass0[j], wice0[j] - xm[j])
                heatr = hm[j] - _HFUS * (wice0[j] - wice_soisno[j]) / deltim

            wliq_soisno[j] = max(0.0, wmass0[j] - wice_soisno[j])

            if abs(heatr) > 0.0:
                if j > 0:
                    if j == 1 - lb and split_soilsnow and patchtype < 3:
                        t_soisno[j] += fact[j] * heatr / (1.0 - fact[j] * (1.0 - fsno) * dhsdT)
                    else:
                        t_soisno[j] += fact[j] * heatr
                else:
                    if j == 1 - lb or (not split_soilsnow) or patchtype == 3:
                        t_soisno[j] += fact[j] * heatr / (1.0 - fact[j] * dhsdT)
                    else:
                        t_soisno[j] += fact[j] * heatr / (1.0 - fact[j] * fsno * dhsdT)

                if wliq_soisno[j] * wice_soisno[j] > 0.0:
                    t_soisno[j] = _TFRZ

            xmf += _HFUS * (wice0[j] - wice_soisno[j]) / deltim

            temp_flag1 = 0
            if lb < 0:
                temp_flag1 = 1 - lb
            if imelt[j] == 1 and j < temp_flag1:
                sm += max(0.0, wice0[j] - wice_soisno[j]) / deltim

    if lb <= 0:
        we_new = 0.0
        upper = -lb + 1
        for j in range(upper):
            we_new += wice_soisno[j] + wliq_soisno[j]
        we = we_new - we

    return t_soisno, wice_soisno, wliq_soisno, scv, snowdp, sm, xmf, imelt, we


def meltf(patchtype, lb, len_array, nl_soil, deltim,
          fact, brr, hs, hs_soil, hs_snow, fsno, dhsdT,
          t_soisno_bef, t_soisno, wliq_soisno, wice_soisno,
          scv, snowdp, porsl, psi0, bsw, theta_r, alpha_vgm, n_vgm, L_vgm,
          sc_vgm, fc_vgm, dz):
    use_supercool = bool(global_cache.nl_colm_default['DEF_USE_SUPERCOOL_WATER'])
    split_soilsnow = bool(global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW'])

    supercool = np.zeros(len_array)
    # Supercool array kept zero unless the (currently commented-out) supercool
    # calculation is enabled in the original code. This preserves original behavior.

    result = _meltf_core(patchtype, lb, len_array, nl_soil, deltim,
                        fact.astype(np.float64), brr.astype(np.float64),
                        float(hs), float(hs_soil), float(hs_snow),
                        float(fsno), float(dhsdT),
                        t_soisno_bef.astype(np.float64), t_soisno,
                        wliq_soisno, wice_soisno,
                        float(scv), float(snowdp), supercool,
                        use_supercool, split_soilsnow)

    t_soisno, wice_soisno, wliq_soisno, scv, snowdp, sm, xmf, imelt, we = result
    if lb <= 0 and abs(we) > 1.e-6:
        print('meltf err :', we)

    return t_soisno, wice_soisno, wliq_soisno, scv, snowdp, sm, xmf, imelt


@njit(cache=True, fastmath=True)
def _meltf_snicar_core(patchtype, lb, nl_soil, deltim, fact, brr,
                       hs, hs_soil, hs_snow, fsno, sabg_snow_lyr, dhsdT,
                       t_soisno_bef, t_soisno, wliq_soisno, wice_soisno,
                       imelt, scv, snowdp, supercool,
                       use_supercool, split_soilsnow):
    n = nl_soil - lb + 1
    hm = np.zeros(n)
    xm = np.zeros(n)
    wice0 = np.zeros(n)
    wliq0 = np.zeros(n)
    wmass0 = np.zeros(n)

    sm = 0.0
    xmf = 0.0

    for j in range(n):
        imelt[j] = 0
        hm[j] = 0.0
        xm[j] = 0.0
        wice0[j] = wice_soisno[j]
        wliq0[j] = wliq_soisno[j]
        wmass0[j] = wice_soisno[j] + wliq_soisno[j]

    we = 0.0
    if lb <= 0:
        for j in range(0, -lb):
            we += wice_soisno[j] + wliq_soisno[j]

    for j in range(lb, nl_soil + 1):
        idx = j - lb
        if wice_soisno[idx] > 0.0 and t_soisno[idx] > _TFRZ:
            imelt[idx] = 1
            t_soisno[idx] = _TFRZ
        if j <= 0:
            if wliq_soisno[idx] > 0.0 and t_soisno[idx] < _TFRZ:
                imelt[idx] = 2
                t_soisno[idx] = _TFRZ
        else:
            sc_idx = j - 1
            if use_supercool:
                if wliq_soisno[idx] > supercool[sc_idx] and t_soisno[idx] < _TFRZ:
                    imelt[idx] = 2
                    t_soisno[idx] = _TFRZ
            else:
                if wliq_soisno[idx] > 0.0 and t_soisno[idx] < _TFRZ:
                    imelt[idx] = 2
                    t_soisno[idx] = _TFRZ

    if lb == 1 and scv > 0.0:
        if t_soisno[1 - lb] > _TFRZ:
            imelt[1 - lb] = 1
            t_soisno[1 - lb] = _TFRZ

    for j in range(lb, nl_soil + 1):
        idx = j - lb
        if imelt[idx] > 0:
            tinc = t_soisno[idx] - t_soisno_bef[idx]
            if j > lb:
                if j == 1 and split_soilsnow and patchtype < 3:
                    hm[idx] = hs_soil + (1.0 - fsno) * dhsdT * tinc + brr[idx] - tinc / fact[idx]
                else:
                    if j < 1 or (j == 1 and patchtype == 3):
                        hm[idx] = brr[idx] - tinc / fact[idx] + sabg_snow_lyr[idx]
                    else:
                        hm[idx] = brr[idx] - tinc / fact[idx]
            else:
                if j == 1 or (not split_soilsnow) or patchtype == 3:
                    hm[idx] = hs + dhsdT * tinc + brr[idx] - tinc / fact[idx]
                else:
                    hm[idx] = hs_snow + fsno * dhsdT * tinc + brr[idx] - tinc / fact[idx]

    for j in range(lb, nl_soil + 1):
        idx = j - lb
        if imelt[idx] == 1 and hm[idx] < 0.0:
            hm[idx] = 0.0
            imelt[idx] = 0
        if imelt[idx] == 2 and hm[idx] > 0.0:
            hm[idx] = 0.0
            imelt[idx] = 0

    for j in range(lb, nl_soil + 1):
        idx = j - lb
        if imelt[idx] > 0 and abs(hm[idx]) > 0.0:
            xm[idx] = hm[idx] * deltim / _HFUS
            if j == 1 and lb == 1 and scv > 0.0 and xm[idx] > 0.0:
                temp1 = scv
                scv = max(0.0, temp1 - xm[idx])
                propor = scv / temp1
                snowdp = propor * snowdp
                heatr = hm[idx] - _HFUS * (temp1 - scv) / deltim
                if heatr > 0.0:
                    xm[idx] = heatr * deltim / _HFUS
                    hm[idx] = heatr
                else:
                    xm[idx] = 0.0
                    hm[idx] = 0.0
                sm = max(0.0, temp1 - scv) / deltim
                xmf = _HFUS * sm

            heatr = 0.0
            if xm[idx] > 0.0:
                wice_soisno[idx] = max(0.0, wice0[idx] - xm[idx])
                heatr = hm[idx] - _HFUS * (wice0[idx] - wice_soisno[idx]) / deltim
            else:
                if j <= 0:
                    wice_soisno[idx] = min(wmass0[idx], wice0[idx] - xm[idx])
                else:
                    sc_idx = j - 1
                    if use_supercool:
                        if wmass0[idx] < supercool[idx]:
                            wice_soisno[idx] = 0.0
                        else:
                            wice_soisno[idx] = min(wmass0[idx] - supercool[sc_idx],
                                                   wice0[idx] - xm[idx])
                    else:
                        wice_soisno[idx] = min(wmass0[idx], wice0[idx] - xm[idx])
                heatr = hm[idx] - _HFUS * (wice0[idx] - wice_soisno[idx]) / deltim

            wliq_soisno[idx] = max(0.0, wmass0[idx] - wice_soisno[idx])

            if abs(heatr) > 0.0:
                if j > lb:
                    if j == 1 and split_soilsnow and patchtype < 3:
                        t_soisno[idx] = t_soisno[idx] + fact[idx] * heatr / (1.0 - fact[idx] * (1.0 - fsno) * dhsdT)
                    else:
                        t_soisno[idx] = t_soisno[idx] + fact[idx] * heatr
                else:
                    if j == 1 or (not split_soilsnow) or patchtype == 3:
                        t_soisno[idx] = t_soisno[idx] + fact[idx] * heatr / (1.0 - fact[idx] * dhsdT)
                    else:
                        t_soisno[idx] = t_soisno[idx] + fact[idx] * heatr / (1.0 - fact[idx] * fsno * dhsdT)

                if use_supercool:
                    if j <= 0 or patchtype == 3:
                        if wliq_soisno[idx] * wice_soisno[idx] > 0.0:
                            t_soisno[idx] = _TFRZ
                else:
                    if wliq_soisno[idx] * wice_soisno[idx] > 0.0:
                        t_soisno[idx] = _TFRZ

            xmf += _HFUS * (wice0[idx] - wice_soisno[idx]) / deltim
            if imelt[idx] == 1:
                sm += wice0[idx] - wice_soisno[idx]

    if lb <= 0:
        we_new = 0.0
        for j in range(0, -lb):
            we_new += wice_soisno[j] + wliq_soisno[j]
        we = we_new - we

    return t_soisno, wliq_soisno, wice_soisno, imelt, sm, xmf, snowdp, scv, we


def meltf_snicar(co_lm, const_physical, patchtype, lb, nl_soil, deltim, fact, brr, hs, hs_soil, hs_snow, fsno,
                 sabg_snow_lyr, dhsdT, t_soisno_bef, t_soisno, wliq_soisno, wice_soisno,
                 imelt, scv, snowdp, sm, xmf, porsl, psi0, dz,
                 bsw=None, theta_r=None, alpha_vgm=None, n_vgm=None, L_vgm=None,
                 sc_vgm=None, fc_vgm=None):
    use_supercool = bool(co_lm['DEF_USE_SUPERCOOL_WATER'])
    split_soilsnow = bool(co_lm['DEF_SPLIT_SOILSNOW'])

    supercool = np.zeros(nl_soil)
    if use_supercool:
        campbell = bool(co_lm.get('Campbell_SOIL_MODEL', False)) if hasattr(co_lm, 'get') else bool(co_lm['Campbell_SOIL_MODEL'])
        for j in range(1, nl_soil + 1):
            if t_soisno[j - lb] < const_physical.tfrz and patchtype <= 2:
                smp = const_physical.hfus * (t_soisno[j - lb] - const_physical.tfrz) / (
                    const_physical.grav * t_soisno[j - lb]) * 1000.0
                if porsl[j - 1] > 0.0:
                    if campbell:
                        supercool[j - 1] = porsl[j - 1] * (smp / psi0[j - 1]) ** (-1.0 / bsw[j - 1])
                    else:
                        supercool[j - 1] = CoLM_Hydro_SoilFunction.soil_vliq_from_psi(
                            smp, porsl[j - 1], theta_r[j - 1], -10.0,
                            [alpha_vgm[j - 1], n_vgm[j - 1], L_vgm[j - 1], sc_vgm[j - 1], fc_vgm[j - 1]])
                supercool[j - 1] = supercool[j - 1] * dz[j - 1] * 1000.0

    result = _meltf_snicar_core(patchtype, lb, nl_soil, float(deltim),
                                fact.astype(np.float64), brr.astype(np.float64),
                                float(hs), float(hs_soil), float(hs_snow), float(fsno),
                                sabg_snow_lyr.astype(np.float64), float(dhsdT),
                                t_soisno_bef.astype(np.float64), t_soisno,
                                wliq_soisno, wice_soisno,
                                imelt.astype(np.float64), float(scv), float(snowdp),
                                supercool, use_supercool, split_soilsnow)

    t_soisno, wliq_soisno, wice_soisno, imelt, sm, xmf, snowdp, scv, we = result
    if lb <= 0 and abs(we) > 1.e-6:
        print('meltf err : ', we)

    return t_soisno, wliq_soisno, wice_soisno, imelt, sm, xmf, snowdp, scv
