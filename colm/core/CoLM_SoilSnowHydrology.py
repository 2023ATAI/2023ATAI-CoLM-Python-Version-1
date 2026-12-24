import numpy as np
import math
from numba import njit
from . import CoLM_Utils
from .CoLM_Hydro_SoilWater import Hydro_SoilWater
from . import CoLM_Runoff
from . import CoLM_Hydro_VIC_Variables
from . import CoLM_Hydro_VIC
from ..utils import global_cache


@njit(cache=True, fastmath=True)
def _snowwater_core(count, deltim, ssi, wimp, pg_rain, qseva, qsdew, qsubl, qfros,
                    dz_soisno, wice_soisno, wliq_soisno):
    denice = 917.0
    denh2o = 1000.0

    wgdif = wice_soisno[0] + (qfros - qsubl) * deltim
    wice_soisno[0] = wgdif
    if wgdif < 0.0:
        wice_soisno[0] = 0.0
        wliq_soisno[0] += wgdif
    wliq_soisno[0] += (pg_rain + qsdew - qseva) * deltim
    if wliq_soisno[0] < 0.0:
        wliq_soisno[0] = 0.0

    vol_ice = np.empty(count)
    eff_porosity = np.empty(count)
    vol_liq = np.empty(count)
    for j in range(count):
        vi = wice_soisno[j] / (dz_soisno[j] * denice)
        if vi > 1.0:
            vi = 1.0
        vol_ice[j] = vi
        ep = 1.0 - vi
        if ep < 0.01:
            ep = 0.01
        eff_porosity[j] = ep
        vl = wliq_soisno[j] / (dz_soisno[j] * denh2o)
        if vl > ep:
            vl = ep
        vol_liq[j] = vl

    qin = 0.0
    qout = 0.0
    for j in range(count):
        wliq_soisno[j] += qin
        if j < count - 1:
            if eff_porosity[j] < wimp or eff_porosity[j + 1] < wimp:
                qout = 0.0
            else:
                qout = (vol_liq[j] - ssi * eff_porosity[j]) * dz_soisno[j]
                if qout < 0.0:
                    qout = 0.0
                cap = (1.0 - vol_ice[j + 1] - vol_liq[j + 1]) * dz_soisno[j + 1]
                if qout > cap:
                    qout = cap
        else:
            qout = (vol_liq[j] - ssi * eff_porosity[j]) * dz_soisno[j]
            if qout < 0.0:
                qout = 0.0

        qout = qout * 1000.0
        wliq_soisno[j] -= qout
        qin = qout

    qout_snowb = qout / deltim
    return wice_soisno, wliq_soisno, qout_snowb


def snowwater(lb, deltim, ssi, wimp, pg_rain, qseva, qsdew, qsubl, qfros,
              dz_soisno, wice_soisno, wliq_soisno):
    count = 1 - lb
    return _snowwater_core(int(count), float(deltim), float(ssi), float(wimp),
                           float(pg_rain), float(qseva), float(qsdew),
                           float(qsubl), float(qfros),
                           np.asarray(dz_soisno, dtype=np.float64),
                           np.asarray(wice_soisno, dtype=np.float64),
                           np.asarray(wliq_soisno, dtype=np.float64))


@njit(cache=True, fastmath=True)
def _snow_water_snicar_inner_loop(count, deltim, ssi, wimp,
                                  dz_soisno, wice_soisno, wliq_soisno,
                                  mss_bcphi, mss_bcpho, mss_ocphi, mss_ocpho,
                                  mss_dst1, mss_dst2, mss_dst3, mss_dst4,
                                  vol_ice, eff_porosity, vol_liq):
    scvng_fct_mlt_bcphi = 0.20
    scvng_fct_mlt_bcpho = 0.03
    scvng_fct_mlt_ocphi = 0.20
    scvng_fct_mlt_ocpho = 0.03
    scvng_fct_mlt_dst1 = 0.02
    scvng_fct_mlt_dst2 = 0.02
    scvng_fct_mlt_dst3 = 0.01
    scvng_fct_mlt_dst4 = 0.01

    qin = 0.0
    qin_bc_phi = 0.0
    qin_bc_pho = 0.0
    qin_oc_phi = 0.0
    qin_oc_pho = 0.0
    qin_dst1 = 0.0
    qin_dst2 = 0.0
    qin_dst3 = 0.0
    qin_dst4 = 0.0
    qout = 0.0

    for j in range(count):
        wliq_soisno[j] += qin
        mss_bcphi[j] += qin_bc_phi
        mss_bcpho[j] += qin_bc_pho
        mss_ocphi[j] += qin_oc_phi
        mss_ocpho[j] += qin_oc_pho
        mss_dst1[j] += qin_dst1
        mss_dst2[j] += qin_dst2
        mss_dst3[j] += qin_dst3
        mss_dst4[j] += qin_dst4

        if j < count - 1:
            if eff_porosity[j] < wimp or eff_porosity[j + 1] < wimp:
                qout = 0.0
            else:
                qout = (vol_liq[j] - ssi * eff_porosity[j]) * dz_soisno[j]
                if qout < 0.0:
                    qout = 0.0
                cap = (1.0 - vol_ice[j + 1] - vol_liq[j + 1]) * dz_soisno[j + 1]
                if qout > cap:
                    qout = cap
        else:
            qout = (vol_liq[j] - ssi * eff_porosity[j]) * dz_soisno[j]
            if qout < 0.0:
                qout = 0.0

        qout *= 1000.0
        wliq_soisno[j] -= qout
        qin = qout

        mss_liqice = wliq_soisno[j] + wice_soisno[j]
        if mss_liqice < 1e-30:
            mss_liqice = 1e-30

        qout_bc_phi = qout * scvng_fct_mlt_bcphi * (mss_bcphi[j] / mss_liqice)
        if qout_bc_phi > mss_bcphi[j]:
            qout_bc_phi = mss_bcphi[j]
        mss_bcphi[j] -= qout_bc_phi
        qin_bc_phi = qout_bc_phi

        qout_bc_pho = qout * scvng_fct_mlt_bcpho * (mss_bcpho[j] / mss_liqice)
        if qout_bc_pho > mss_bcpho[j]:
            qout_bc_pho = mss_bcpho[j]
        mss_bcpho[j] -= qout_bc_pho
        qin_bc_pho = qout_bc_pho

        qout_oc_phi = qout * scvng_fct_mlt_ocphi * (mss_ocphi[j] / mss_liqice)
        if qout_oc_phi > mss_ocphi[j]:
            qout_oc_phi = mss_ocphi[j]
        mss_ocphi[j] -= qout_oc_phi
        qin_oc_phi = qout_oc_phi

        qout_oc_pho = qout * scvng_fct_mlt_ocpho * (mss_ocpho[j] / mss_liqice)
        if qout_oc_pho > mss_ocpho[j]:
            qout_oc_pho = mss_ocpho[j]
        mss_ocpho[j] -= qout_oc_pho
        qin_oc_pho = qout_oc_pho

        qout_dst1 = qout * scvng_fct_mlt_dst1 * (mss_dst1[j] / mss_liqice)
        if qout_dst1 > mss_dst1[j]:
            qout_dst1 = mss_dst1[j]
        mss_dst1[j] -= qout_dst1
        qin_dst1 = qout_dst1

        qout_dst2 = qout * scvng_fct_mlt_dst2 * (mss_dst2[j] / mss_liqice)
        if qout_dst2 > mss_dst2[j]:
            qout_dst2 = mss_dst2[j]
        mss_dst2[j] -= qout_dst2
        qin_dst2 = qout_dst2

        qout_dst3 = qout * scvng_fct_mlt_dst3 * (mss_dst3[j] / mss_liqice)
        if qout_dst3 > mss_dst3[j]:
            qout_dst3 = mss_dst3[j]
        mss_dst3[j] -= qout_dst3
        qin_dst3 = qout_dst3

        qout_dst4 = qout * scvng_fct_mlt_dst4 * (mss_dst4[j] / mss_liqice)
        if qout_dst4 > mss_dst4[j]:
            qout_dst4 = mss_dst4[j]
        mss_dst4[j] -= qout_dst4
        qin_dst4 = qout_dst4

    return qout / deltim

def snow_water_snicar(lb, deltim, ssi, wimp, pg_rain, qseva, qsdew, qsubl, qfros, dz_soisno, wice_soisno, wliq_soisno, forc_aer, mss_bcpho, mss_bcphi, mss_ocpho, mss_ocphi, mss_dst1, mss_dst2, mss_dst3, mss_dst4):
    denice = 917.0
    denh2o = 1000.0
    count = 1 - lb

    wgdif = wice_soisno[0] + (qfros - qsubl) * deltim
    wice_soisno[0] = wgdif
    if wgdif < 0.0:
        wice_soisno[0] = 0.0
        wliq_soisno[0] += wgdif

    wliq_soisno[0] += (pg_rain + qsdew - qseva) * deltim
    wliq_soisno[0] = max(0.0, wliq_soisno[0])
    vol_ice = np.minimum(1.0, wice_soisno[:count] / (dz_soisno[:count] * denice))
    eff_porosity = np.maximum(0.01, 1.0 - vol_ice[:count])
    vol_liq = np.minimum(eff_porosity[:count], wliq_soisno[:count] / (dz_soisno[:count] * denh2o))

    dz64 = np.ascontiguousarray(dz_soisno[:count].astype(np.float64))
    wice64 = np.ascontiguousarray(wice_soisno[:count].astype(np.float64))
    wliq64 = np.ascontiguousarray(wliq_soisno[:count].astype(np.float64))
    bcphi64 = np.ascontiguousarray(mss_bcphi[:count].astype(np.float64))
    bcpho64 = np.ascontiguousarray(mss_bcpho[:count].astype(np.float64))
    ocphi64 = np.ascontiguousarray(mss_ocphi[:count].astype(np.float64))
    ocpho64 = np.ascontiguousarray(mss_ocpho[:count].astype(np.float64))
    dst1_64 = np.ascontiguousarray(mss_dst1[:count].astype(np.float64))
    dst2_64 = np.ascontiguousarray(mss_dst2[:count].astype(np.float64))
    dst3_64 = np.ascontiguousarray(mss_dst3[:count].astype(np.float64))
    dst4_64 = np.ascontiguousarray(mss_dst4[:count].astype(np.float64))

    qout_snowb = _snow_water_snicar_inner_loop(
        int(count), float(deltim), float(ssi), float(wimp),
        dz64, wice64, wliq64,
        bcphi64, bcpho64, ocphi64, ocpho64,
        dst1_64, dst2_64, dst3_64, dst4_64,
        np.ascontiguousarray(vol_ice.astype(np.float64)),
        np.ascontiguousarray(eff_porosity.astype(np.float64)),
        np.ascontiguousarray(vol_liq.astype(np.float64)))

    wice_soisno[:count] = wice64
    wliq_soisno[:count] = wliq64
    mss_bcphi[:count] = bcphi64
    mss_bcpho[:count] = bcpho64
    mss_ocphi[:count] = ocphi64
    mss_ocpho[:count] = ocpho64
    mss_dst1[:count] = dst1_64
    mss_dst2[:count] = dst2_64
    mss_dst3[:count] = dst3_64
    mss_dst4[:count] = dst4_64

    if global_cache.nl_colm_default['MODAL_AER']:
        flx_bc_dep_phi = forc_aer[2]
        flx_bc_dep_pho = forc_aer[0] + forc_aer[1]
        flx_oc_dep_phi = forc_aer[5]
        flx_oc_dep_pho = forc_aer[3] + forc_aer[4]

        flx_dst_dep_wet1 = forc_aer[6]
        flx_dst_dep_dry1 = forc_aer[7]
        flx_dst_dep_wet2 = forc_aer[8]
        flx_dst_dep_dry2 = forc_aer[9]
        flx_dst_dep_wet3 = forc_aer[10]
        flx_dst_dep_dry3 = forc_aer[11]
        flx_dst_dep_wet4 = forc_aer[12]
        flx_dst_dep_dry4 = forc_aer[13]
        # flx_dst_dep = sum(forc_aer[6:14])
    else:
        # Assuming forc_aer is a numpy array or a list
        flx_bc_dep_phi = forc_aer[0] + forc_aer[2]
        flx_bc_dep_pho = forc_aer[1]
        # flx_bc_dep = forc_aer[0] + forc_aer[1] + forc_aer[2]

        flx_oc_dep_phi = forc_aer[3] + forc_aer[5]
        flx_oc_dep_pho = forc_aer[4]
        # flx_oc_dep = forc_aer[3] + forc_aer[4] + forc_aer[5]

        flx_dst_dep_wet1 = forc_aer[6]
        flx_dst_dep_dry1 = forc_aer[7]
        flx_dst_dep_wet2 = forc_aer[8]
        flx_dst_dep_dry2 = forc_aer[9]
        flx_dst_dep_wet3 = forc_aer[10]
        flx_dst_dep_dry3 = forc_aer[11]
        flx_dst_dep_wet4 = forc_aer[12]
        flx_dst_dep_dry4 = forc_aer[13]
        # flx_dst_dep = sum(forc_aer[6:14])

    mss_bcphi[0] += (flx_bc_dep_phi * deltim)
    mss_bcpho[0] += (flx_bc_dep_pho * deltim)
    mss_ocphi[0] += (flx_oc_dep_phi * deltim)
    mss_ocpho[0] += (flx_oc_dep_pho * deltim)

    mss_dst1[0] += (flx_dst_dep_dry1 + flx_dst_dep_wet1) * deltim
    mss_dst2[0] += (flx_dst_dep_dry2 + flx_dst_dep_wet2) * deltim
    mss_dst3[0] += (flx_dst_dep_dry3 + flx_dst_dep_wet3) * deltim
    mss_dst4[0] += (flx_dst_dep_dry4 + flx_dst_dep_wet4) * deltim
    
    if global_cache.nl_colm_default['MODAL_AER']:
        for j in range(count):
            if j >= 0:
                if j == 0:
                    # snow that has sublimated [kg/m2] (top layer only)
                    subsnow = max(0.0, (qsubl * deltim))

                    # fraction of layer mass that has sublimated:
                    if (wliq_soisno[j] + wice_soisno[j]) > 0.0:
                        frc_sub = subsnow / (wliq_soisno[j] + wice_soisno[j])
                    else:
                        frc_sub = 0.0
                else:
                    # prohibit sublimation effect to operate on sub-surface layers:
                    frc_sub = 0.0

                # fraction of layer mass transformed (sublimation only)
                frc_transfer = frc_sub

                # cap the fraction at 1
                if frc_transfer > 1.0:
                    frc_transfer = 1.0

                # transfer proportionate mass of BC and OC:
                dm_int = mss_bcphi[j] * frc_transfer
                mss_bcphi[j] -= dm_int
                mss_bcpho[j] += dm_int

                dm_int = mss_ocphi[j] * frc_transfer
                mss_ocphi[j] -= dm_int
                mss_ocpho[j] += dm_int


    return qout_snowb, mss_bcphi, mss_bcpho, mss_ocphi, mss_ocpho, mss_dst1, mss_dst2, mss_dst3, mss_dst4, wice_soisno, wliq_soisno

def water_vsf(landpft, wetwatmax,
            ipatch,  patchtype,lb, len_array, nl_soil ,deltim ,
              z_soisno    ,dz_soisno   ,zi_soisno                    ,
              bsw         ,theta_r     ,topostd                      ,
              BVIC,                                                  
#ifdef vanGenuchten_Mualem_SOIL_MODEL
              alpha_vgm   ,n_vgm       ,L_vgm       ,sc_vgm  ,fc_vgm ,
#endif
              porsl       ,psi0        ,hksati      ,rootr   ,rootflux,
              t_soisno    ,wliq_soisno ,wice_soisno ,smp     ,hk     ,
              pg_rain     ,sm          ,                              
              etr         ,qseva       ,qsdew       ,qsubl   ,qfros  ,
              qseva_soil  ,qsdew_soil  ,qsubl_soil  ,qfros_soil      ,
              qseva_snow  ,qsdew_snow  ,qsubl_snow  ,qfros_snow      ,
              fsno                                                   ,
              rsur        ,rsur_se     ,rsur_ie     ,rnof            ,
              qinfl       ,wtfact      ,ssi         ,pondmx          ,
              wimp        ,zwt         ,wdsrf       ,wa      ,wetwat ,
              forc_aer    ,
            vic_b_infilt, vic_Dsmax, vic_Ds, vic_Ws, vic_c, fevpg,
              mss_bcpho   ,mss_bcphi   ,mss_ocpho   ,mss_ocphi ,
              mss_dst1    ,mss_dst2    ,mss_dst3    ,mss_dst4 ):

    # Local variables
    eff_porosity = np.zeros(nl_soil)
    gwat = 0.0
    rsubst = 0.0
    vol_liq = np.zeros(nl_soil)
    vol_ice = np.zeros(nl_soil)
    icefrac = np.zeros(nl_soil)
    err_solver = 0.0
    w_sum = 0.0
    wresi = np.zeros(nl_soil)
    qgtop = 0.0
    is_permeable = np.zeros(nl_soil, dtype=bool)

    # 计算土壤层的起始索引
    # Fortran中数组索引从lb开始，Python从0开始
    # 当lb<=1时，没有雪层，土壤从索引0开始
    # 当lb<1时，有雪层，土壤从索引(1-lb)开始
    soil_start = max(0, 1 - lb)
	# 雪层数量
    snow_layers = max(0, 1 - lb)

    nprms = 1

    if global_cache.nl_colm_default.get('vanGenuchten_Mualem_SOIL_MODEL', False):
        nprms = 5
    
    prms = np.zeros((nprms, nl_soil))

    # [1] Update the liquid water within snow layer and the water onto soil
    if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW'] or (patchtype == 1 and global_cache.nl_colm_default['DEF_URBAN_RUN']):
        if lb >= 1:
            gwat = pg_rain + sm - qseva
        else:
            if not global_cache.nl_colm_default['DEF_USE_SNICAR'] or (patchtype == 1 and global_cache.nl_colm_default['DEF_URBAN_RUN']):
                wice_soisno[:snow_layers], wliq_soisno[:snow_layers], gwat = snowwater(
                    lb, deltim, ssi, wimp, pg_rain, qseva, qsdew, qsubl, qfros,
                    dz_soisno[:snow_layers], wice_soisno[:snow_layers], wliq_soisno[:snow_layers])
            else:
                gwat, mss_bcphi, mss_bcpho, mss_ocphi, mss_ocpho, \
                mss_dst1, mss_dst2, mss_dst3, mss_dst4, \
                wice_soisno[:snow_layers], wliq_soisno[:snow_layers] = snow_water_snicar(
                    lb, deltim, ssi, wimp, pg_rain, qseva, qsdew, qsubl, qfros,
                    dz_soisno[:snow_layers], wice_soisno[:snow_layers], wliq_soisno[:snow_layers],
                    forc_aer, mss_bcpho, mss_bcphi, mss_ocpho, mss_ocphi,
                    mss_dst1, mss_dst2, mss_dst3, mss_dst4)
    else:
        if lb >= 1:
            gwat = pg_rain + sm - qseva_soil
        else:
            if not global_cache.nl_colm_default['DEF_USE_SNICAR']:
                wice_soisno[:snow_layers], wliq_soisno[:snow_layers], gwat = snowwater(
                    lb, deltim, ssi, wimp, pg_rain * fsno, qseva_snow, qsdew_snow, qsubl_snow, qfros_snow,
                    dz_soisno[:snow_layers], wice_soisno[:snow_layers], wliq_soisno[:snow_layers])
            else:
                gwat, mss_bcphi, mss_bcpho, mss_ocphi, mss_ocpho, \
                mss_dst1, mss_dst2, mss_dst3, mss_dst4, \
                wice_soisno[:snow_layers], wliq_soisno[:snow_layers] = snow_water_snicar(
                    lb, deltim, ssi, wimp, pg_rain * fsno, qseva_snow, qsdew_snow, qsubl_snow, qfros_snow,
                    dz_soisno[:snow_layers], wice_soisno[:snow_layers], wliq_soisno[:snow_layers],
                    forc_aer, mss_bcpho, mss_bcphi, mss_ocpho, mss_ocphi,
                    mss_dst1, mss_dst2, mss_dst3, mss_dst4)
            gwat += pg_rain * (1 - fsno) - qseva_soil

    # [2] Surface runoff and infiltration
    if patchtype <= 1 or (global_cache.nl_colm_default.get('DEF_USE_Dynamic_Wetland', False) and patchtype==2):
        w_sum = sum(wliq_soisno[soil_start:]) + sum(wice_soisno[soil_start:]) + wa + wdsrf

        wresi = np.zeros(nl_soil)
        # if len(wice_soisno[count:]) != len(porsl):
        #     print(len(porsl), len(wice_soisno),count)

        vol_ice = np.minimum(porsl, wice_soisno[snow_layers:] / (dz_soisno[snow_layers:] * global_cache.const_physical.denice))
        mask_porsl_small = (porsl >= 1e-6)
        # 计算非小porsl的情况：min(1.0, vol_ice[j]/porsl[j])
        # tt = vol_ice[mask_porsl_small] / porsl[mask_porsl_small]
        icefrac[mask_porsl_small] = np.minimum(1.0, vol_ice[mask_porsl_small] / porsl[mask_porsl_small])  # 满足条件时的计算
        eff_porosity = np.maximum(wimp, porsl - vol_ice)
        max_wimp_theta = np.maximum(wimp, theta_r)  # 批量计算max(wimp, theta_r[j])
        is_permeable = (eff_porosity > max_wimp_theta)  # 逐元素比较生成布尔数组

        liq_ratio = wliq_soisno[snow_layers:] / (dz_soisno[snow_layers:] * global_cache.const_physical.denh2o)
        vol_liq[is_permeable] = np.minimum(
            eff_porosity[is_permeable],
            np.maximum(0.0, liq_ratio[is_permeable])
        )

        del mask_porsl_small,liq_ratio

        # 计算wresi（仅有效渗透的元素）
        wresi[is_permeable] = wliq_soisno[soil_start:][is_permeable] - dz_soisno[soil_start:][is_permeable] * global_cache.const_physical.denh2o * vol_liq[is_permeable]

        rsur    = 0.
        rsubst  = 0.
        rsur_ie = 0.
        rsur_se = 0.
        if not global_cache.nl_colm_default['CatchLateralFlow']:
            if global_cache.nl_colm_default['DEF_Runoff_SCHEME'] == 0:
                if gwat > 0:
                    # 假设SurfaceRunoff_SIMTOP是已经定义好的对应Python函数，这里传入参数调用
                    rsur, rsur_se, rsur_ie = CoLM_Runoff.SurfaceRunoff_SIMTOP(nl_soil, wtfact, wimp, porsl, psi0, hksati, z_soisno[soil_start:], dz_soisno[soil_start:], zi_soisno[soil_start:], eff_porosity, icefrac, zwt, gwat)
                else:
                    rsur = 0
                # 假设SubsurfaceRunoff_SIMTOP是已经定义好的对应Python函数，这里传入参数调用
                rsubst = CoLM_Runoff.SubsurfaceRunoff_SIMTOP(nl_soil, icefrac, dz_soisno[snow_layers:], zi_soisno[soil_start:], zwt)

            elif global_cache.nl_colm_default['DEF_Runoff_SCHEME'] == 1:
                # 假设vic_para是已经定义好的对应Python函数，这里传入参数调用
                soil_con, cell = CoLM_Hydro_VIC_Variables.vic_para(global_cache.nl_colm_default, porsl, theta_r, hksati, bsw, wice_soisno, wliq_soisno, fevpg[ipatch], rootflux, vic_b_infilt[ipatch], vic_Dsmax[ipatch], vic_Ds[ipatch], vic_Ws[ipatch], vic_c[ipatch])
                # 假设compute_vic_runoff是已经定义好的对应Python函数，这里传入参数调用
                cell = CoLM_Hydro_VIC.compute_vic_runoff(soil_con, gwat * deltim, soil_con.frost_fract, cell)

                if gwat > 0:
                    rsur = cell.runoff / deltim
                rsubst = cell.baseflow / deltim

            elif global_cache.nl_colm_default['DEF_Runoff_SCHEME'] == 2:
                # 假设Runoff_XinAnJiang是已经定义好的对应Python函数，这里传入参数调用
                rsur, rsubst = CoLM_Runoff.Runoff_XinAnJiang(dz_soisno[:nl_soil], eff_porosity[:nl_soil], vol_liq[:nl_soil], topostd, gwat, deltim)
                rsur_se = rsur
                rsur_ie = 0

            elif global_cache.nl_colm_default['DEF_Runoff_SCHEME'] == 3:
                # 假设Runoff_SimpleVIC是已经定义好的对应Python函数，这里传入参数调用
                rsur, rsubst = CoLM_Runoff.Runoff_SimpleVIC(dz_soisno[:nl_soil], eff_porosity[:nl_soil], vol_liq[:nl_soil], BVIC, gwat, deltim)
                rsur_se = rsur
                rsur_ie = 0

            qgtop = gwat - rsur
        else:
            qgtop = gwat

        # [3] Determine the change of soil water
        zwtmm = zwt * 1000.0
        sp_zc = z_soisno[-nl_soil:] * 1000.0
        sp_zi = zi_soisno[-nl_soil -1:] * 1000.0  # zi_soisno 有 (nl_soil+1) 个元素
        ### 检查地下水位位置与液态水含量的一致性
        if wa < 0:
            if zwtmm <=sp_zi[-1]:
                print("*********************************446line soilsnowhydrology")
        else:
            for j in range(nl_soil):
                if vol_liq[j] < eff_porosity[j] - 1.e-8 and zwtmm <= sp_zi[j]:
                    zwtmm = sp_zi[j+1]

        if global_cache.nl_colm_default['Campbell_SOIL_MODEL']:
            prms[0,:] = bsw[:nl_soil]

        if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
            prms[0, :] = alpha_vgm[:nl_soil]
            prms[1, :] = n_vgm[:nl_soil]
            prms[2, :] = L_vgm[:nl_soil]
            prms[3, :] = sc_vgm[:nl_soil]
            prms[4, :] = fc_vgm[:nl_soil]

        if zwtmm < sp_zi[nl_soil]:
            for j in range(nl_soil-1, -1, -1):
                if zwtmm >= sp_zi[j] and zwtmm < sp_zi[j+1]:
                    if zwtmm > sp_zi[j] and is_permeable[j]:
                        vol_liq[j] = (wliq_soisno[j+soil_start] * 1000.0 / global_cache.const_physical.denh2o - eff_porosity[j] * (sp_zi[j+1] - zwtmm)) / (zwtmm - sp_zi[j])
                        if vol_liq[j] < 0:
                            zwtmm = sp_zi[j+1]
                            vol_liq[j] = wliq_soisno[j+soil_start] * 1000.0 / global_cache.const_physical.denh2o / (sp_zi[j+1] - sp_zi[j])
                        vol_liq[j] = max(0.0, min(eff_porosity[j], vol_liq[j]))
                        wresi[j] = wliq_soisno[j+soil_start] * 1000.0 / global_cache.const_physical.denh2o - eff_porosity[j] * (sp_zi[j+1] - zwtmm) - vol_liq[j] * (zwtmm - sp_zi[j])
                    break

        wdsrf = max(0.0, wdsrf)

        if not is_permeable[0] and qgtop < 0:
            if wdsrf > 0:
                wdsrf += qgtop * deltim
                if wdsrf < 0:
                    wliq_soisno[soil_start] = max(0.0, wliq_soisno[soil_start] + wdsrf)
                    wdsrf = 0
            else:
                wliq_soisno[soil_start] = max(0.0, wliq_soisno[soil_start] + qgtop * deltim)
            qgtop = 0
        HSW = Hydro_SoilWater(global_cache.nl_colm_default)

        qinfl, wdsrf, zwtmm, wa, vol_liq, smp, hk = HSW.soil_water_vertical_movement(
            nl_soil, deltim, sp_zc, sp_zi, is_permeable, eff_porosity, theta_r, psi0, hksati,nprms, prms, porsl[-1], qgtop, etr, rootr, rootflux, rsubst, qinfl, wdsrf, zwtmm, wa, vol_liq, smp, hk, 1e-3)
        del HSW
        # sp_zi_j = sp_zi[-11:-1]  # sp_zi[j]
        # sp_zi_j1 = sp_zi[-10:]  # sp_zi[j+1]
        # condA = (zwtmm < sp_zi_j1[is_permeable]) & (zwtmm >= sp_zi_j[is_permeable])
        # # 条件B：zwtmm < sp_zi[j+1] 且 zwtmm < sp_zi[j]
        # condB = (zwtmm < sp_zi_j1[is_permeable]) & ~condA  # 不满足A但满足zwtmm < sp_zi_j1
        # condC = ~(zwtmm < sp_zi_j1[is_permeable])

        # wliq_soisno[soil_start:][condA] = global_cache.const_physical.denh2o * (
        #         eff_porosity[condA] * (sp_zi_j1[condA] - zwtmm) +
        #         vol_liq[condA] * (zwtmm - sp_zi_j[condA])
        # ) / 1000.0

        # # 条件B的计算
        # wliq_soisno[soil_start:][condB] = global_cache.const_physical.denh2o * (
        #         eff_porosity[condB] * (sp_zi_j1[condB] - sp_zi_j[condB])
        # ) / 1000.0

        # # 条件C的计算
        # wliq_soisno[soil_start:][condC] = global_cache.const_physical.denh2o * (
        #         vol_liq[condC] * (sp_zi_j1[condC] - sp_zi_j[condC])
        # ) / 1000.0

        # wliq_soisno[soil_start:][is_permeable] += wresi[is_permeable]
        # del condA,condB,condC,sp_zi_j,sp_zi_j1

        # for j in range(nl_soil-1, -1, -1):
        #     if is_permeable[j]:
        #         if zwtmm < sp_zi[j+1]:
        #             if zwtmm >= sp_zi[j]:
        #                 wliq_soisno[j+count] = global_cache.const_physical.denh2o * (eff_porosity[j] * (sp_zi[j+1] - zwtmm) + vol_liq[j] * (zwtmm - sp_zi[j])) / 1000.0
        #             else:
        #                 wliq_soisno[j+count] = global_cache.const_physical.denh2o * (eff_porosity[j] * (sp_zi[j+1] - sp_zi[j])) / 1000.0
        #         else:
        #             wliq_soisno[j+count] = global_cache.const_physical.denh2o * (vol_liq[j] * (sp_zi[j+1] - sp_zi[j])) / 1000.0
        #         wliq_soisno[j+count] += wresi[j]
        for j in range(nl_soil):
            if is_permeable[j]:
                if zwtmm < sp_zi[j + 1]:
                    if zwtmm >= sp_zi[j]:
                        wliq_soisno[soil_start + j] = global_cache.const_physical.denh2o * (
                            eff_porosity[j] * (sp_zi[j + 1] - zwtmm) +
                            vol_liq[j] * (zwtmm - sp_zi[j])) / 1000.0
                    else:
                        wliq_soisno[soil_start + j] = global_cache.const_physical.denh2o * (
                            eff_porosity[j] * (sp_zi[j + 1] - sp_zi[j])) / 1000.0
                else:
                    wliq_soisno[soil_start + j] = global_cache.const_physical.denh2o * (
                        vol_liq[j] * (sp_zi[j + 1] - sp_zi[j])) / 1000.0
                wliq_soisno[soil_start + j] += wresi[j]

        zwt = zwtmm / 1000.0

        if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW'] or (patchtype == 1 and global_cache.nl_colm_default['DEF_URBAN_RUN']):
            if lb >= 1:
                wliq_soisno[soil_start] = max(0.0, wliq_soisno[soil_start] + qsdew * deltim)
                wice_soisno[soil_start] = max(0.0, wice_soisno[soil_start] + (qfros - qsubl) * deltim)
        else:
            wliq_soisno[soil_start] = max(0.0, wliq_soisno[soil_start] + qsdew_soil * deltim)
            wice_soisno[soil_start] = max(0.0, wice_soisno[soil_start] + (qfros_soil - qsubl_soil) * deltim)

        if not global_cache.nl_colm_default['CatchLateralFlow']:
            if wdsrf > pondmx:
                rsur = rsur + (wdsrf - pondmx) / deltim
                rsur_ie = rsur_ie + (wdsrf - pondmx) / deltim
                wdsrf = pondmx

            if zwt<=0:
                rsur_ie = 0.
                rsur_se = rsur

            rnof = rsubst + rsur

        if global_cache.nl_colm_default['CoLMDEBUG']:
            if not global_cache.nl_colm_default['CatchLateralFlow']:
                err_solver = (np.sum(wliq_soisno[soil_start:]) + np.sum(wice_soisno[soil_start:]) + wa + wdsrf) - w_sum - (
                            gwat - etr - rsur - rsubst) * deltim
            else:
                err_solver = (np.sum(wliq_soisno[soil_start:]) + np.sum(wice_soisno[soil_start:]) + wa + wdsrf) - w_sum - (
                            gwat - etr - rsur - rsubst) * deltim

            if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW'] or (
                    patchtype == 1 and global_cache.nl_colm_default['DEF_URBAN_RUN']):
                if lb >= 1:
                    err_solver -= (qsdew + qfros - qsubl) * deltim
            else:
                err_solver -= (qsdew_soil + qfros_soil - qsubl_soil) * deltim
            if abs(err_solver) > 1.e-3:
                print(f"Warning (WATER_VSF): water balance violation {err_solver:.5e}")
            if any(wliq_soisno < -1.e-3):
                print(f"Warning (WATER_VSF): negative soil water {wliq_soisno}")
    else:
        if patchtype == 2:  # WETLAND
            qinfl = 0.0
            zwt = 0.0

            if lb >= 1:
                wetwat = wdsrf + wa + wetwat + (gwat - etr + qsdew + qfros - qsubl) * deltim
            else:
                wetwat = wdsrf + wa + wetwat + (gwat - etr) * deltim

            wresi[:] = 0.0
         
            for j in range(nl_soil):
                if t_soisno[j+soil_start] > global_cache.const_physical.tfrz:
                    wresi[j] = max(wliq_soisno[j+soil_start] - porsl[j] * dz_soisno[j+soil_start] * 1000.0, 0.0)
                    wliq_soisno[j+soil_start] -= wresi[j]

            wetwat += np.sum(wresi)

            if wetwat > wetwatmax:
                wdsrf = wetwat - wetwatmax
                wetwat = wetwatmax
                wa = 0.0
            elif wetwat < 0.0:
                wa = wetwat
                wdsrf = 0.0
                wetwat = 0.0
            else:
                wdsrf = 0.0
                wa = 0.0

            if not global_cache.nl_colm_default['CatchLateralFlow']:
                if wdsrf > pondmx:
                    rsur = (wdsrf - pondmx) / deltim
                    wdsrf = pondmx
                else:
                    rsur = 0.0
                rnof = rsur
                rsur_se = rsur
                rsur_ie = 0.

    return  wice_soisno, wliq_soisno,smp,hk,zwt,wdsrf,wa, wetwat,rsur, rsur_se, rsur_ie, rnof, qinfl, mss_bcpho ,mss_bcphi ,mss_ocpho ,mss_ocphi ,mss_dst1 ,mss_dst2 ,mss_dst3 ,mss_dst4



