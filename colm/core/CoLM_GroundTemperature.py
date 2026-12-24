import numpy as np
from . import CoLM_Utils
from . import CoLM_SoilThermalParameters
from . import CoLM_PhaseChange
import decimal
from ..utils import global_cache

def GroundTemperature (patchtype, lb, len_array, nl_soil, deltim, capr, cnfac, vf_quartz, vf_gravels, vf_om, vf_sand, wf_gravels, wf_sand,
                      porsl, psi0, 
                      bsw, 
                      theta_r, alpha_vgm, n_vgm, L_vgm, sc_vgm, fc_vgm, 
                      csol, k_solids, dksatu, dksatf, dkdry, BA_alpha, BA_beta, 
                      sigf, dz_soisno, z_soisno, zi_soisno, 
                      t_soisno, t_grnd, t_soil, t_snow, wice_soisno, wliq_soisno, scv, snowdp, fsno, 
                      frl, dlrad, sabg, sabg_soil, sabg_snow, sabg_snow_lyr, 
                      fseng, fseng_soil, fseng_snow, fevpg, fevpg_soil, fevpg_snow, cgrnd, htvp, emg, 
                      imelt, snofrz, sm, xmf, fact, pg_rain, pg_snow, t_precip):
    """
    determine net radiation.
    Original author  : Qinghliang Li, 17/02/2024;
    Supervise author : Jinlong Zhu,   xx/xx/xxxx;
    software         :     Calculate snow and soil temperatures.
    The volumetric heat capacity is calculated as a linear combination
    in terms of the volumetric fraction of the constituent phases.
    The thermal conductivity of soil is computed from
    the algorithm of Johansen (as reported by Farouki 1981), and of snow is from
    the formulation used in SNTHERM (Jordan 1991).
    Boundary conditions:
        F = Rnet - Hg - LEg + Hpr(top),  F= 0 (base of the soil column).
    Soil / snow temperature is predicted from heat conduction
    in 10 soil layers and up to 5 snow layers.
    The thermal conductivities at the interfaces between two neighbor layers
    (j, j+1) are derived from an assumption that the flux across the interface
    is equal to that from the node j to the interface and the flux from the
    interface to the node j+1. The equation is solved using the Crank-Nicholson
    method and resulted in a tridiagonal system equation.
    Phase change (see meltf.F90)
    Original author : Yongjiu Dai, 09/15/1999; 08/30/2002; 05/2018
    REVISIONS:
    Nan Wei,  07/2017: interaction btw prec and land surface
    Nan Wei,  01/2019: USE the new version of soil thermal parameters to calculate soil temperature
    Hua Yuan, 01/2023: modified ground heat flux, temperature and meltf
                       calculation for SNICAR model
                       

    Args:
        patchtype    (int): land water type (3=glaciers)
        forc_t       (float): temperature at agcm reference height [kelvin]
        forc_q       (float): specific humidity at agcm reference height [kg/kg]
        forc_psrf    (float): atmosphere pressure at the surface [pa]
        forc_prc     (float): convective precipitation [mm/s]
        forc_prl     (float): large scale precipitation [mm/s]

        tcrit        (float): critical temp. to determine rain or snow

    Returns:
        prc_rain     (float): convective rainfall [kg/(m2 s)]
        prc_snow     (float): convective snowfall [kg/(m2 s)]
        prl_rain     (float): large scale rainfall [kg/(m2 s)]
        prl_snow     (float): large scale snowfall [kg/(m2 s)]
        t_precip     (float): snowfall/rainfall temperature [kelvin]
        bifall       (float): bulk density of newly fallen dry snow [kg/m3]
    """
        # Local variables
    cv = np.zeros(len_array)
    tk = np.zeros(len_array)
    hcap = np.zeros(nl_soil)
    thk = np.zeros(len_array)
    
    at = np.zeros(len_array)
    bt = np.zeros(len_array)
    ct = np.zeros(len_array)
    rt = np.zeros(len_array)
    
    fn = np.zeros(len_array)
    fn1 = np.zeros(len_array)
    dzm = np.zeros(len_array)
    dzp = np.zeros(len_array)
    
    t_soisno_bef = np.copy(t_soisno)

    hs = 0.0
    hs_soil = 0.0
    hs_snow = 0.0
    dhsdT = 0.0
    brr = np.zeros(len_array)
    vf_water = np.zeros(nl_soil)
    vf_ice = np.zeros(nl_soil)
    rhosnow = 0.0
    # =======================================================================
    # Soil ground and wetland heat capacity 优化代码提升速度
    # for i in range(1,nl_soil+1):
    #     vf_water[i-1] = wliq_soisno[i-lb] / (dz_soisno[i-lb] * global_cache.const_physical.denh2o)
    #     vf_ice[i-1] = wice_soisno[i-lb] / (dz_soisno[i-lb] * global_cache.const_physical.denice)
    #     hcap[i-1], thk[i-lb] = CoLM_SoilThermalParameters.soil_hcap_cond(vf_gravels[i-1], vf_om[i-1], vf_sand[i-1], porsl[i-1], wf_gravels[i-1], wf_sand[i-1], k_solids[i-1],
    #                    csol[i-1], dkdry[i-1], dksatu[i-1], dksatf[i-1], BA_alpha[i-1], BA_beta[i-1],
    #                    t_soisno[i-lb], vf_water[i-1], vf_ice[i-1],hcap[i-1], thk[i-lb])
    #     cv[i-lb] = hcap[i-1] * dz_soisno[i-lb]

    # 1. 生成索引数组（替代循环变量i和index计算）
    i_vals = np.arange(-10, 0)  # i的取值：-10, -9, ..., -1
    index_vals = i_vals + 10  # index的取值：0, 1, ..., 9（与i一一对应）

    # 2. 向量化计算vf_water和vf_ice
    # 提取对应索引的数组片段（一次性获取所有需要的元素）
    dz_sub = dz_soisno[i_vals]
    wliq_sub = wliq_soisno[i_vals]
    wice_sub = wice_soisno[i_vals]

    vf_water[index_vals] = wliq_sub / (dz_sub * global_cache.const_physical.denh2o)
    vf_ice[index_vals] = wice_sub / (dz_sub * global_cache.const_physical.denice)

    hcap[index_vals], thk[index_vals] = CoLM_SoilThermalParameters.soil_hcap_cond_array(
        vf_gravels[index_vals], vf_om[index_vals], vf_sand[index_vals], porsl[index_vals], wf_gravels[index_vals],
        wf_sand[index_vals], k_solids[index_vals], csol[index_vals], dkdry[index_vals], dksatu[index_vals], dksatf[index_vals],
        BA_alpha[index_vals], BA_beta[index_vals], t_soisno[i_vals], vf_water[index_vals], vf_ice[index_vals],
        thk[index_vals])
    cv[i_vals] = hcap[index_vals] * dz_sub

    del i_vals,index_vals,dz_sub,wliq_sub,wice_sub

    if lb == 1 and scv > 0.0:
        cv[-10] += global_cache.const_physical.cpice * scv

    # Snow heat capacity
    if lb <= 0:
        cv[:1-lb] = global_cache.const_physical.cpliq * wliq_soisno[:1-lb] + global_cache.const_physical.cpice * wice_soisno[:1-lb]

    # Snow thermal conductivity
        for i in range(1-lb):
            rhosnow = (wice_soisno[i] + wliq_soisno[i]) / dz_soisno[i]
            # presently option [1] is the default option
            # [1] Jordan (1991) pp. 18
            thk[i] = global_cache.const_physical.tkair + (7.75e-5 * rhosnow + 1.105e-6 * rhosnow**2) * (global_cache.const_physical.tkice - global_cache.const_physical.tkair)
            # ! [2] Sturm et al (1997)
            # ! thk(i) = 0.0138 + 1.01e-3*rhosnow + 3.233e-6*rhosnow**2
            # ! [3] Ostin and Andersson presented in Sturm et al., (1997)
            # ! thk(i) = -0.871e-2 + 0.439e-3*rhosnow + 1.05e-6*rhosnow**2
            # ! [4] Jansson(1901) presented in Sturm et al. (1997)
            # ! thk(i) = 0.0293 + 0.7953e-3*rhosnow + 1.512e-12*rhosnow**2
            # ! [5] Douville et al., (1995)
            # ! thk(i) = 2.2*(rhosnow/global_cache.const_physical.denice)**1.88
            # ! [6] van Dusen (1992) presented in Sturm et al. (1997)
            # ! thk(i) = 0.021 + 0.42e-3*rhosnow + 0.22e-6*rhosnow**2
    
    # Thermal conductivity at the layer interface
    # for i in range(len_array - 1):
    #     if (lb < 1 and i == -lb) and (z_soisno[i+1] - zi_soisno[i+1] < zi_soisno[i+1] - z_soisno[i]):
    #         tk[i] = 2.0 * thk[i] * thk[i+1] / (thk[i] + thk[i+1])
    #         tk[i] = max(0.5 * thk[i+1], tk[i])
    #     else:
    #         tk[i] = thk[i] * thk[i+1] * (z_soisno[i+1] - z_soisno[i]) / (thk[i] * (z_soisno[i+1] - zi_soisno[i+1]) + thk[i+1] * (zi_soisno[i+1] - z_soisno[i]))

    # 创建索引数组（对应原循环中的i，此处改为index）
    index = np.arange(len_array - 1)

    # 计算条件掩码（对应原if语句的判断条件）
    condition = (lb < 1) & (index == -lb) & (
                z_soisno[index + 1] - zi_soisno[index + 1] < zi_soisno[index + 1] - z_soisno[index])

    # 对满足条件的元素批量计算
    tk[index[condition]] = 2.0 * thk[index[condition]] * thk[index[condition] + 1] / (
                thk[index[condition]] + thk[index[condition] + 1])
    tk[index[condition]] = np.maximum(0.5 * thk[index[condition] + 1], tk[index[condition]])

    # 对不满足条件的元素批量计算
    non_condition = ~condition
    tk[index[non_condition]] = (
            thk[index[non_condition]] * thk[index[non_condition] + 1] * (
                z_soisno[index[non_condition] + 1] - z_soisno[index[non_condition]]) /
            (thk[index[non_condition]] * (z_soisno[index[non_condition] + 1] - zi_soisno[index[non_condition] + 1]) +
             thk[index[non_condition] + 1] * (zi_soisno[index[non_condition] + 1] - z_soisno[index[non_condition]]))
    )

    # for i in range(len_array - 1):
    #     # ! the following consideration is try to avoid the snow conductivity
    #     # ! to be dominant in the thermal conductivity of the interface.
    #     # ! Because when the distance of bottom snow node to the interfacee
    #     # ! is larger than that of interface to top soil node,
    #     # ! the snow thermal conductivity will be dominant, and the result is that
    #     # ! lees heat tranfer between snow and soil
    #
    #     if i == 0 and (z_soisno[i] - zi_soisno[i + 1] < zi_soisno[i + 1] - z_soisno[i]):
    #         tk[i] = 2.0 * thk[i] * thk[i + 1] / (thk[i] + thk[i + 1])
    #         tk[i] = max(0.5 * thk[i + 1], tk[i])
    #     else:
    #         tk[i] = thk[i] * thk[i + 1] * (z_soisno[i + 1] - z_soisno[i]) / (
    #                     thk[i] * (z_soisno[i + 1] - zi_soisno[i + 1]) + thk[i + 1] * (zi_soisno[i + 1] - z_soisno[i]))
    del index,condition,non_condition

    # Net ground heat flux into the surface and its temperature derivative
    #! 08/19/2021, yuan: NOTE! removed sigf, LAI->100% coverni
    if global_cache.nl_colm_default['DEF_USE_SNICAR'] and lb < 1:
        hs = sabg_snow_lyr[0] + sabg_soil + dlrad * emg - (fseng + fevpg * htvp) + global_cache.const_physical.cpliq * pg_rain * (t_precip - t_grnd) + global_cache.const_physical.cpice * pg_snow * (t_precip - t_grnd)
    else:
        hs = sabg + dlrad * emg - (fseng + fevpg * htvp) + global_cache.const_physical.cpliq * pg_rain * (t_precip - t_grnd) + global_cache.const_physical.cpice * pg_snow * (t_precip - t_grnd)
    
    if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW']:
        hs = hs - emg * global_cache.const_physical.stefnc * t_grnd**4
    else:
        #! 03/08/2020, yuan: Separate soil and snow
        hs = hs - fsno * emg * global_cache.const_physical.stefnc * t_snow**4 - (1.0 - fsno) * emg * global_cache.const_physical.stefnc * t_soil**4
        #! 03/08/2020, yuan: calculate hs_soil, hs_snow for
        # Calculate hs_soil, hs_snow for soil/snow fractional cover separately.
        hs_soil = dlrad * emg - emg * global_cache.const_physical.stefnc * t_soil**4 - (fseng_soil + fevpg_soil * htvp) + \
                  global_cache.const_physical.cpliq * pg_rain * (t_precip - t_soil) + global_cache.const_physical.cpice * pg_snow * (t_precip - t_soil)
        hs_soil = hs_soil * (1.0 - fsno) + sabg_soil
        
        hs_snow = dlrad * emg - emg * global_cache.const_physical.stefnc * t_snow**4 - (fseng_snow + fevpg_snow * htvp) + \
                  global_cache.const_physical.cpliq * pg_rain * (t_precip - t_snow) + global_cache.const_physical.cpice * pg_snow * (t_precip - t_snow)
        
        if global_cache.nl_colm_default['DEF_USE_SNICAR'] and lb < 1:
            hs_snow = hs_snow * fsno + sabg_snow_lyr[0]
        else:
            hs_snow = hs_snow * fsno + sabg_snow
        
        dhsdT = -cgrnd - 4.0 * emg * global_cache.const_physical.stefnc * t_grnd**3 - global_cache.const_physical.cpliq * pg_rain - global_cache.const_physical.cpice * pg_snow
        
        if abs(sabg_soil + sabg_snow - sabg) > 1.e-6 or abs(hs_soil + hs_snow - hs) > 1.e-6:
            print("MOD_GroundTemperature.F90: Error in splitting soil and snow surface!")
            print("sabg:", sabg, "sabg_soil:", sabg_soil, "sabg_snow:", sabg_snow)
            print("hs:", hs, "hs_soil:", hs_soil, "hs_snow:", hs_snow)
            # CoLM_stop()
    
    dhsdT = -cgrnd - 4.0 * emg * global_cache.const_physical.stefnc * t_grnd**3 - global_cache.const_physical.cpliq * pg_rain - global_cache.const_physical.cpice * pg_snow
    
    # if abs(sabg_soil + sabg_snow - sabg) > 1.e-6 or abs(hs_soil + hs_snow - hs) > 1.e-6:
    #     raise ValueError("Energy balance error")

    t_soisno_bef[0:] = t_soisno[0:]

    fact[0] = deltim / cv[0] * dz_soisno[0] / (0.5 * (z_soisno[0] - zi_soisno[0] + capr * (z_soisno[1] - zi_soisno[0])))
    fact[1:nl_soil] = deltim / cv[1:nl_soil]

    fn[:nl_soil-1] = tk[:nl_soil-1] * (t_soisno[1:nl_soil] - t_soisno[:nl_soil - 1]) / (z_soisno[1:nl_soil] - z_soisno[:nl_soil - 1])

    # set up vector r and vectors a, b, c that define tridiagonal matrix
    dzp_ = z_soisno[1] - z_soisno[0]
    ct[0] = -(1.0 - cnfac) * fact[0] * tk[0] / dzp_

    # the first layer
    if lb < 1 and global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW']:
        bt[0] = 1 + (1.0 - cnfac) * fact[0] * tk[0] / dzp_ - fact[0] * fsno * dhsdT
        rt[0] = t_soisno[0] + fact[0] * (hs_snow - fsno * dhsdT * t_soisno[0] + cnfac * fn[0])
    else:
        bt[0] = 1 + (1.0 - cnfac) * fact[0] * tk[0] / dzp_ - fact[0] * dhsdT
        rt[0] = t_soisno[0] + fact[0] * (hs - dhsdT * t_soisno[0] + cnfac * fn[0])

    j = np.arange(1, nl_soil - 1)  # 向量索引

    # 批量计算dzm和dzp（所有j共享的基础计算）
    dzm[j] = z_soisno[j] - z_soisno[j - 1]  # j-1对应z_soisno[j-1]
    dzp[j] = z_soisno[j + 1] - z_soisno[j]  # j+1对应z_soisno[j+1]

    mask_less1 = (j < 1)  # j < 1（积雪层）
    mask_eq1 = (j == 1)  # j == 1（第一层土壤）
    mask_greater1 = (j > 1)  # j > 1（内部土壤层）
    if np.any(mask_less1):
        # 提取满足条件的索引子集
        j_less1 = j[mask_less1]

        # 计算at、bt、ct（批量赋值）
        at[j_less1] = - (1.0 - cnfac) * fact[j_less1] * tk[j_less1 - 1] / dzm[j_less1]
        bt[j_less1] = 1.0 + (1.0 - cnfac) * fact[j_less1] * (
                    tk[j_less1] / dzp[j_less1] + tk[j_less1 - 1] / dzm[j_less1])
        ct[j_less1] = - (1.0 - cnfac) * fact[j_less1] * tk[j_less1] / dzp[j_less1]
        if global_cache.nl_colm_default['DEF_USE_SNICAR']:
            rt[j_less1] = t_soisno[j_less1] + fact[j_less1] * sabg_snow_lyr[j_less1] + cnfac * fact[j_less1] * (
                        fn[j_less1] - fn[j_less1 - 1])
        else:
            rt[j_less1] = t_soisno[j_less1] + cnfac * fact[j_less1] * (fn[j_less1] - fn[j_less1 - 1])

    if np.any(mask_eq1):
        # 提取满足条件的索引子集
        j_eq1 = j[mask_eq1]  # 此时j_eq1应为1（单个值或数组）

        # 计算at、ct（批量赋值）
        at[j_eq1] = - (1.0 - cnfac) * fact[j_eq1] * tk[j_eq1 - 1] / dzm[j_eq1]
        ct[j_eq1] = - (1.0 - cnfac) * fact[j_eq1] * tk[j_eq1] / dzp[j_eq1]

        # 根据配置计算bt和rt（批量条件判断）
        if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW']:
            bt[j_eq1] = 1.0 + (1.0 - cnfac) * fact[j_eq1] * (
                        tk[j_eq1] / dzp[j_eq1] + tk[j_eq1 - 1] / dzm[j_eq1])
            rt[j_eq1] = t_soisno[j_eq1] + cnfac * fact[j_eq1] * (fn[j_eq1] - fn[j_eq1 - 1])
        else:
            bt[j_eq1] = 1.0 + (1.0 - cnfac) * fact[j_eq1] * (
                        tk[j_eq1] / dzp[j_eq1] + tk[j_eq1 - 1] / dzm[j_eq1]) - (1.0 - fsno) * dhsdT * fact[j_eq1]
            rt[j_eq1] = t_soisno[j_eq1] + cnfac * fact[j_eq1] * (fn[j_eq1] - fn[j_eq1 - 1]) + fact[j_eq1] * (
                        hs_soil - (1.0 - fsno) * dhsdT * t_soisno[j_eq1])

    if np.any(mask_greater1):
        # 提取满足条件的索引子集
        j_greater1 = j[mask_greater1]

        # 批量计算at、bt、ct、rt
        at[j_greater1] = - (1.0 - cnfac) * fact[j_greater1] * tk[j_greater1 - 1] / dzm[j_greater1]
        bt[j_greater1] = 1.0 + (1.0 - cnfac) * fact[j_greater1] * (
                    tk[j_greater1] / dzp[j_greater1] + tk[j_greater1 - 1] / dzm[j_greater1])
        ct[j_greater1] = - (1.0 - cnfac) * fact[j_greater1] * tk[j_greater1] / dzp[j_greater1]
        rt[j_greater1] = t_soisno[j_greater1] + cnfac * fact[j_greater1] * (fn[j_greater1] - fn[j_greater1 - 1])

    # for j in range(1, nl_soil -1):
    #     dzm = z_soisno[j] - z_soisno[j-1]
    #     dzp = z_soisno[j+1] - z_soisno[j]
    #
    #     if j < 1:  # snow layer
    #         at[j] = - (1.0 - cnfac) * fact[j] * tk[j-1] / dzm
    #         bt[j] = 1.0 + (1.0 - cnfac) * fact[j] * (tk[j] / dzp + tk[j-1] / dzm)
    #         ct[j] = - (1.0 - cnfac) * fact[j] * tk[j] / dzp
    #         if global_cache.nl_colm_default['DEF_USE_SNICAR']:
    #             rt[j] = t_soisno[j] + fact[j] * sabg_snow_lyr[j] + cnfac * fact[j] * (fn[j] - fn[j-1])
    #         else:
    #             rt[j] = t_soisno[j] + cnfac * fact[j] * (fn[j] - fn[j-1])
    #
    #     if j == 1:  # the first soil layer
    #         at[j] = - (1.0 - cnfac) * fact[j] * tk[j-1] / dzm
    #         ct[j] = - (1.0 - cnfac) * fact[j] * tk[j] / dzp
    #         if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW']:
    #             bt[j] = 1.0 + (1.0 - cnfac) * fact[j] * (tk[j] / dzp + tk[j-1] / dzm)
    #             rt[j] = t_soisno[j] + cnfac * fact[j] * (fn[j] - fn[j-1])
    #         else:
    #             bt[j] = 1.0 + (1.0 - cnfac) * fact[j] * (tk[j] / dzp + tk[j-1] / dzm) - (1.0 - fsno) * dhsdT * fact[j]
    #             rt[j] = t_soisno[j] + cnfac * fact[j] * (fn[j] - fn[j-1]) + fact[j] * (hs_soil - (1.0 - fsno) * dhsdT * t_soisno[j])
    #
    #     if j > 1:  # inner soil layer
    #         at[j] = - (1.0 - cnfac) * fact[j] * tk[j-1] / dzm
    #         bt[j] = 1.0 + (1.0 - cnfac) * fact[j] * (tk[j] / dzp + tk[j-1] / dzm)
    #         ct[j] = - (1.0 - cnfac) * fact[j] * tk[j] / dzp
    #         rt[j] = t_soisno[j] + cnfac * fact[j] * (fn[j] - fn[j-1])

    j = len_array - 1
    dzm = z_soisno[j] - z_soisno[j-1]
    at[j] = - (1.0 - cnfac) * fact[j] * tk[j-1] / dzm
    bt[j] = 1.0 + (1.0 - cnfac) * fact[j] * tk[j-1] / dzm
    rt[j] = t_soisno[j] - cnfac * fact[j] * fn[j-1]

    t_soisno = CoLM_Utils.tridia(len(at), at, bt, ct, rt, t_soisno)
    #===========================================================================
    # melting or freezing
    #===========================================================================
    fn1[:nl_soil - 1] = tk[:nl_soil - 1] * (t_soisno[1:nl_soil] - t_soisno[:nl_soil - 1]) / (z_soisno[1:nl_soil] - z_soisno[:nl_soil - 1])

    brr[0] = cnfac * fn[0] + (1. - cnfac) * fn1[0]
    brr[1:nl_soil] = cnfac * (fn[1:nl_soil] - fn[:nl_soil - 1]) + (1.0 - cnfac) * (fn1[1:nl_soil] - fn1[:nl_soil - 1])

    if global_cache.nl_colm_default['DEF_USE_SNICAR']:
        wice_soisno_bef = wice_soisno[:len_array - global_cache.var_global.nl_soil]

        t_soisno, wliq_soisno, wice_soisno, imelt, sm, xmf, snowdp, scv = CoLM_PhaseChange.meltf_snicar(patchtype, lb, nl_soil, deltim,
                     fact[0:], brr[0:], hs, hs_soil, hs_snow, fsno, sabg_snow_lyr[0:], dhsdT,
                     t_soisno_bef[0:], t_soisno[0:], wliq_soisno[0:], wice_soisno[0:], imelt[0:],
                     scv, snowdp, sm, xmf, porsl, psi0,
                     bsw ,
                     theta_r, alpha_vgm, n_vgm, L_vgm,
                     sc_vgm, fc_vgm ,
                     dz_soisno[1-lb:nl_soil-lb+1])

        # Layer freezing mass flux (positive)
        if lb < 1:
            j_indices = np.arange(1 - lb)
            condition = (imelt[j_indices] == 2)
            numerator = np.maximum(0.0, wice_soisno[j_indices] - wice_soisno_bef[j_indices])
            snofrz[j_indices[condition]] = numerator[condition] / deltim
    else:
        t_soisno, wice_soisno, wliq_soisno, scv, snowdp, sm, xmf, imelt = CoLM_PhaseChange.meltf(patchtype, lb, len_array, nl_soil, deltim,
              fact, brr, hs, hs_soil, hs_snow, fsno, dhsdT,
              t_soisno_bef, t_soisno, wliq_soisno, wice_soisno,
              scv, snowdp,  porsl, psi0, bsw ,
              theta_r, alpha_vgm, n_vgm, L_vgm,
              sc_vgm, fc_vgm ,
              dz_soisno[-10:])

    return t_soisno, wice_soisno, wliq_soisno, scv, snowdp, sm, xmf, fact, imelt, snofrz