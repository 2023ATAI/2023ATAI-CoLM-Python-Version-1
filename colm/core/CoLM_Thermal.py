from . import CoLM_Qsadv
from . import CoLM_Hydro_SoilFunction
from . import CoLM_GroundFluxes
from . import CoLM_LeafTemperature
from . import CoLM_Eroot
from . import CoLM_GroundTemperature
from . import CoLM_SoilSurfaceResistance
import torch
import math
import numpy as np
from ..utils import global_cache

def THERMAL(patchclass, ipatch      ,patchtype   ,lb          , len_array, deltim     ,
            trsmx0      ,zlnd        ,zsno        ,csoilc     ,
            dewmx       ,capr        ,cnfac       ,vf_quartz  ,
            vf_gravels  ,vf_om       ,vf_sand     ,wf_gravels ,
            wf_sand     ,csol        ,porsl       ,psi0       ,bsw,
            theta_r     ,alpha_vgm   ,n_vgm       ,L_vgm      ,
            sc_vgm      ,fc_vgm      ,
            k_solids    ,dksatu      ,dksatf      ,dkdry      ,
            BA_alpha    ,BA_beta                              ,
            lai         ,laisun      ,laisha                  ,
            sai         ,htop        ,hbot        ,sqrtdi     ,
            rootfr      ,rstfacsun_out   ,rstfacsha_out       , rss,
            effcon      ,vmax25      ,hksati      ,smp        ,hk,
            kmax_sun    ,kmax_sha    ,kmax_xyl    ,kmax_root  ,
            psi50_sun   ,psi50_sha   ,psi50_xyl   ,psi50_root ,
            ck          ,vegwp       ,gs0sun      ,gs0sha     ,
            lai_old     ,o3uptakesun ,o3uptakesha ,forc_ozone,
            slti        ,hlti        ,shti        ,hhti       ,
            trda        ,trdm        ,trop        ,g1         ,
            g0          ,gradm       ,binter      ,extkn      ,
            forc_hgt_u  ,forc_hgt_t  ,forc_hgt_q  ,forc_us    ,
            forc_vs     ,forc_t      ,forc_q      ,forc_rhoair,
            forc_psrf   ,forc_pco2m  ,forc_hpbl   ,forc_po2m  ,
            coszen      ,parsun      ,parsha      ,sabvsun    ,
            sabvsha     ,sabg,sabg_soil,sabg_snow ,frl        ,
            extkb       ,extkd       ,thermk      ,fsno       ,
            sigf        ,dz_soisno   ,z_soisno    ,zi_soisno  ,
            tleaf       ,t_soisno    ,wice_soisno ,wliq_soisno,
            ldew,ldew_rain,ldew_snow ,scv,snowdp  ,imelt      ,
            fm          ,fh          ,fq          ,pg_rain    ,
            pg_snow     ,t_precip    ,qintr_rain  ,qintr_snow ,
            snofrz      ,sabg_snow_lyr):
    # This is the main subroutine to execute the calculation of thermal processes and surface fluxes.
    # Original author: Yongjiu Dai, 09/15/1999; 08/30/2002
    #
    # FLOW DIAGRAM FOR THERMAL.F90
    #
    # THERMAL ===> es, esdT, qs, qsdT = CoLM_Qsadv.qsadv
    #              groundfluxes
    #              eroot                      |dewfraction
    #              LeafTemp   |               |es, esdT, qs, qsdT = CoLM_Qsadv.qsadv
    #              LeafTempPC |  ---------->  |moninobukini
    #                                         |moninobuk
    #                                         |MOD_AssimStomataConductance
    #
    #              groundTem     ---------->   meltf
    #
    #
    # REVISIONS:
    # Hua Yuan, 12/2019: added initial codes for PFT and Plant Community (PC)
    #                    vegetation classification processes
    # Nan Wei,  01/2021: added variables passing of plant hydraulics and precipitation sensible heat
    #                    with canopy and ground for PFT and Plant Community (PC)

    """
    Determine fraction of foliage covered by water and fraction of foliage that is dry and transpiring.
    Original author  : Qinghliang Li, 17/02/2024;
    Supervise author : Jinlong Zhu,   xx/xx/xxxx;
    software         : xxxxxxxxxxxxxxxxxxxxxxxxxxxx
    Args:
        ipatch (INTEGER):  patch index [-]
        lb (INTEGER): lower bound of array [-]
        patchtype (INTEGER):! land water TYPE (0=soil, 1=urban or built-up, 2=wetland, 3=glacier/ice sheet, 4=land water bodies)


        deltim (float): model time step [second]
        trsmx0 (float): max transpiration for moist soil+100% veg.  [mm/s]
        zlnd (float)  : roughness length for soil [m]
        zsno (float)  : roughness length for snow [m]
        deltim (float): drag coefficient for soil under canopy [-]
        trsmx0 (float): maximum dew
        zlnd (float)  : tuning factor to turn first layer T into surface T
        zsno (float)  : Crank Nicholson factor between 0 and 1

        ##! soil physical parameters
        vf_quartz [global_cache.var_global.nl_soil](array):  volumetric fraction of quartz within mineral soil
        vf_gravels[global_cache.var_global.nl_soil](array):  volumetric fraction of gravels
        vf_om     [global_cache.var_global.nl_soil](array):  volumetric fraction of organic matter
        vf_sand   [global_cache.var_global.nl_soil](array):  volumetric fraction of sand
        wf_gravels[global_cache.var_global.nl_soil](array):  gravimetric fraction of gravels
        wf_sand   [global_cache.var_global.nl_soil](array):  gravimetric fraction of sand
        csol      [global_cache.var_global.nl_soil](array):  heat capacity of soil solids [J/(m3 K)]
        porsl     [global_cache.var_global.nl_soil](array):  soil porosity [-]
        psi0      [global_cache.var_global.nl_soil](array):  soil water suction, negative potential [mm]

        theta_r  [global_cache.var_global.nl_soil](array):  VG parameters for soil water retention curve
        alpha_vgm[global_cache.var_global.nl_soil](array):  VG parameters for soil water retention curve
        n_vgm    [global_cache.var_global.nl_soil](array):  VG parameters for soil water retention curve
        L_vgm    [global_cache.var_global.nl_soil](array):  VG parameters for soil water retention curve
        sc_vgm   [global_cache.var_global.nl_soil](array):  VG parameters for soil water retention curve
        fc_vgm   [global_cache.var_global.nl_soil](array):  VG parameters for soil water retention curve

        k_solids  [global_cache.var_global.nl_soil](array):  thermal conductivity of minerals soil [W/m-K]
        dkdry     [global_cache.var_global.nl_soil](array):  thermal conductivity of dry soil [W/m-K]
        dksatu    [global_cache.var_global.nl_soil](array):  thermal conductivity of saturated unfrozen soil [W/m-K]
        dksatf    [global_cache.var_global.nl_soil](array):  thermal conductivity of saturated frozen soil [W/m-K]
        hksati    [global_cache.var_global.nl_soil](array):  hydraulic conductivity at saturation [mm h2o/s]
        BA_alpha  [global_cache.var_global.nl_soil](array):  alpha in Balland and Arp(2005) thermal conductivity scheme
        BA_beta   [global_cache.var_global.nl_soil](array):  beta in Balland and Arp(2005) thermal conductivity scheme

        
        ##!  vegetation parameters
        lai (float):  adjusted leaf area index for seasonal variation [-]
        sai (float):  stem area index  [-]
        htop (float):  canopy crown top height [m]
        hbot (float):  canopy crown bottom height [m]
        sqrtdi (float):  inverse sqrt of leaf dimension [m**-0.5]
        rootfr[global_cache.var_global.nl_soil](array):root fraction

        effcon (float):  quantum efficiency of RuBP regeneration (mol CO2/mol quanta)
        vmax25 (float):  maximum carboxylation rate at 25 C at canopy top
        kmax_sun (float): 
        kmax_sha (float): 
        kmax_xyl (float): 
        kmax_root (float): 
        psi50_sun (float): water potential at 50% loss of sunlit leaf tissue conductance (mmH2O)
        psi50_sha (float): water potential at 50% loss of shaded leaf tissue conductance (mmH2O)
        psi50_xyl (float): water potential at 50% loss of xylem tissue conductance (mmH2O)
        psi50_root (float): ! water potential at 50% loss of root tissue conductance (mmH2O)
        ck (float):  shape-fitting parameter for vulnerability curve (-)
        slti (float):  slope of low temperature inhibition function      [s3]
        hlti (float):  1/2 point of low temperature inhibition function  [s4]
        shti (float):  slope of high temperature inhibition function     [s1]
        hhti (float):  1/2 point of high temperature inhibition function [s2]
        trda (float):  temperature coefficient in gs-a model             [s5]
        trdm (float):  temperature coefficient in gs-a model             [s6]
        trop (float):  temperature coefficient in gs-a model
        gradm (float):  conductance-photosynthesis slope parameter
        binter (float):  conductance-photosynthesis intercept
        extkn (float):  coefficient of leaf nitrogen allocation


        ##! atmospherical variables and observational height
        forc_hgt_u (float):  observational height of wind [m]
        forc_hgt_t (float):  observational height of temperature [m]
        forc_hgt_q (float):  observational height of humidity [m]
        forc_u (float):  wind component in eastward direction [m/s]
        forc_v (float):  wind component in northward direction [m/s]
        forc_t (float):  temperature at agcm reference height [kelvin]
        forc_q (float):  specific humidity at agcm reference height [kg/kg]
        forc_rhoair (float):  density air [kg/m3]
        forc_psrf (float): atmosphere pressure at the surface [pa]
        forc_pco2m (float):  CO2 concentration in atmos. (pascals)
        forc_po2m (float): O2 concentration in atmos. (pascals)
        forc_hpbl (float): atmospheric boundary layer height [m]
        pg_rain (float):  rainfall onto ground including canopy runoff [kg/(m2 s)]
        pg_snow (float):  snowfall onto ground including canopy runoff [kg/(m2 s)]
        t_precip (float):  snowfall/rainfall temperature [kelvin]
        qintr_rain (float):  rainfall interception [(mm h2o/s)]
        qintr_snow (float):  snowfall interception [(mm h2o/s)]

        ##!  radiative fluxes
        coszen (float):  cosine of the solar zenith angle
        parsun (float):  photosynthetic active radiation by sunlit leaves (W m-2)
        parsha (float):  photosynthetic active radiation by shaded leaves (W m-2)
        sabvsun (float):  solar radiation absorbed by vegetation [W/m2]
        sabvsha (float):  solar radiation absorbed by vegetation [W/m2]
        sabg (float):  solar radiation absorbed by ground [W/m2]
        frl (float):  atmospheric infrared (longwave) radiation [W/m2]
        extkb (float):  (k, g(mu)/mu) direct solar extinction coefficient
        extkd (float):  diffuse and scattered diffuse PAR extinction coefficient
        thermk (float):  canopy gap fraction for tir radiation

        ##! state variable (1)
        fsno (float):  fraction of ground covered by snow
        sigf (float):  fraction of veg cover, excluding snow-covered veg [-]
        dz_soisno[lb:global_cache.var_global.nl_soil] (array):  layer thickiness [m]
        z_soisno [lb:global_cache.var_global.nl_soil] (array):  node depth [m]
        zi_soisno[lb-1:global_cache.var_global.nl_soil]  ! interface depth [m]


    Returns:
        fwet (float): fraction of foliage covered by water [-]
        fdry (float): fraction of foliage that is green and dry [-]
    """
# ----------------------------------------------------------------------------------------------------------------------------
# [1] Initial set and propositional variables
# ----------------------------------------------------------------------------------------------------------------------------
    # emissivity
    # print(ipatch, '-----------------')
    # if ipatch ==28:
    #     print(ipatch, '-----------------')
    emg = 0.96
    if scv > 0 or patchtype == 3:
        emg = 0.97

    fsenl = 0.
    fevpl = 0.
    fevpl_ai = 0.
    etr = 0.

    sm = 0
    rst = 2.0e4  # stomatal resistance (s m-1)
    assim = 0.0  # assimilation
    respc = 0.0  # respiration
    gssun_out = 0.0
    assimsun_out = 0.0
    gssha_out = 0.0
    etrsun_out = 0.0
    assimsha_out = 0.0
    etrsha_out = 0.0
    z0m = 0.
    zol = 0.
    rib = 0.
    ustar = 0.
    qstar = 0.
    tstar = 0.
    rootr = np.zeros(global_cache.var_global.nl_soil)
    rootflux = np.zeros(global_cache.var_global.nl_soil)

#---------------------Local Variables-----------------------------------
    dqgdT=0.0         # d(qg)/dT

    errore=0.0        # energy balnce error [w/m2]
    fac=0.0           # soil wetness of surface layer
    fact = np.zeros(len_array)  # used in computing tridiagonal matrix
    qg=0.0            # ground specific humidity [kg/kg]



    q_soil= 0.0       # ground soil specific humudity [kg/kg]
    q_snow= 0.0       # ground snow specific humudity [kg/kg]
    sabv= 0.0         # solar absorbed by canopy [W/m2]
    t_grnd= 0.0       # ground surface temperature [K]

    t_soisno_bef=np.zeros(len_array) # soil/snow temperature before update
    tinc= 0.0         # temperature difference of two time step
    ulrad= 0.0        # upward longwave radiation above the canopy [W/m2]
    wice0=np.zeros(len_array)# ice mass from previous time-step
    wliq0=np.zeros(len_array)# liquid mass from previous time-step
    xmf= 0.0          # total latent heat of phase change of ground water
    hprl=0.0           # precipitation sensible heat from canopy

    ustar_g=0.0  
    qstar_g=0.0  
    tstar_g=0.0
    fm_g=0.0
    fh_g=0.0   
    fq_g=0.0  
    #Ozone stress variables
    o3coefv_sun=0.0   
    o3coefv_sha=0.0   
    o3coefg_sun=0.0   
    o3coefg_sha=0.0

    dlrad = frl
    t_soil = t_soisno[-10]
    t_snow = t_soisno[0]

    if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW']:
        t_grnd = t_soisno[0]
        ulrad = frl * (1. - emg) + emg * global_cache.const_physical.stefnc * t_grnd ** 4
    else:
        t_grnd = fsno * t_snow + (1. - fsno) * t_soil
        ulrad = frl * (1. - emg) + fsno * emg * global_cache.const_physical.stefnc * t_snow ** 4 + (1. - fsno) * emg * global_cache.const_physical.stefnc * t_soil ** 4

    # temperature and water mass from previous time step
    t_soisno_bef[:] = t_soisno[:]
    t_grnd_bef = t_grnd
    wice0[:] = wice_soisno[:]
    wliq0[:] = wliq_soisno[:]

    # latent heat, assumed that the sublimation occured only as wliq_soisno=0
    htvp = global_cache.const_physical.hvap
    if wliq_soisno[0] <= 0 < wice_soisno[0]:
        htvp = global_cache.const_physical.hsub

    # potential temperature at the reference height
    thm = forc_t + 0.0098 * forc_hgt_t
    th = forc_t * (100000. / forc_psrf) ** (global_cache.const_physical.rgas / global_cache.const_physical.cpair)
    thv = th * (1. + 0.61 * forc_q)
    ur = max(0.1, np.sqrt(forc_us ** 2 + forc_vs ** 2))
# ----------------------------------------------------------------------------------------------------------------------------
# [2] specific humidity and its derivative at ground surface
# ----------------------------------------------------------------------------------------------------------------------------
    qred = 1.
    hr = 1.

    if patchtype <= 1:  # soil ground
        wx = (wliq_soisno[-10] / global_cache.const_physical.denh2o + wice_soisno[-10] / global_cache.const_physical.denice) / dz_soisno[-10]
        if porsl[0] < 1.e-6:  # bed rock
            fac = 0.001
        else:
            fac = min(1., wx / porsl[0])
            fac = max(fac, 0.001)

        # Calculate soil water potential based on different soil models
        psit = 0
        if global_cache.nl_colm_default["Campbell_SOIL_MODEL"]:
            psit = psi0[0] * fac ** (-bsw[0])
        elif global_cache.nl_colm_default["vanGenuchten_Mualem_SOIL_MODEL"]:
            psit = CoLM_Hydro_SoilFunction.soil_psi_from_vliq(fac * (porsl[0] - theta_r[0]) + theta_r[0], porsl[0], theta_r[0], psi0[0], [alpha_vgm[0], n_vgm[0], L_vgm[0], sc_vgm[0], fc_vgm[0]])
        psit = max(-1.e8, psit)
        hr = math.exp(psit / global_cache.const_physical.roverg / t_grnd)
        qred = (1. - fsno) * hr + fsno

    if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW']:
        eg, degdT, qsatg, qsatgdT = CoLM_Qsadv.qsadv(t_grnd, forc_psrf)

        qg = qred * qsatg
        dqgdT = qred * qsatgdT

        if qsatg > forc_q > qred * qsatg:
            qg = forc_q
            dqgdT = 0.

        q_soil = qg
        q_snow = qg

    else:
        eg, degdT, qsatg, qsatgdT = CoLM_Qsadv.qsadv(t_soil, forc_psrf)

        q_soil = hr * qsatg
        dqgdT = (1. - fsno) * hr * qsatgdT

        if qsatg > forc_q > hr * qsatg:
            q_soil = forc_q
            dqgdT = 0.
        eg, degdT, qsatg, qsatgdT = CoLM_Qsadv.qsadv(t_snow, forc_psrf)

        q_snow = qsatg
        dqgdT = dqgdT + fsno * qsatgdT

        # weighted average qg
        qg = (1. - fsno) * q_soil + fsno * q_snow

    # Calculate soil surface resistance (rss)
    # Do NOT calculate rss for the first timestep
    rss_ai = 0
    rss_temp = 0
    if global_cache.nl_colm_default['DEF_RSS_SCHEME'] > 0 and rss != global_cache.var_global.spval:
        rss_temp = CoLM_SoilSurfaceResistance.SoilSurfaceResistance(forc_rhoair, hksati, porsl, psi0, bsw, theta_r,
                                                               alpha_vgm, n_vgm, L_vgm, sc_vgm, fc_vgm, dz_soisno,
                                                               t_soisno, wliq_soisno, wice_soisno, fsno, qg)


    if global_cache.nl_colm_default['DEF_RSS_SCHEME'] > 0 and rss != global_cache.var_global.spval:
        inputdate = None
        global_cache.is_train = False
        if not global_cache.is_ai or (
                global_cache.land_builder.sampler_forcing.len_step > global_cache.land_builder.dataset_forcing.getlen()) or (global_cache.land_builder.dataset_forcing.getlen() != global_cache.land_builder.dataset_forcing.len_step):
            rss_ai = torch.tensor(rss_temp)
        else:
            if global_cache.is_val:
                with torch.no_grad():
                    varforcings = global_cache.land_builder.dataset_forcing.getdata(1)
                    inputdate = global_cache.land_builder.sampler_forcing.getdata(forc_rhoair, hksati, porsl, psi0, bsw,
                                                                                  theta_r, alpha_vgm, n_vgm, L_vgm, sc_vgm,
                                                                                  fc_vgm, dz_soisno, t_soisno, wliq_soisno,
                                                                                  wice_soisno, fsno, qg, is_batch=True,
                                                                                  is_tensor=True, id_patch=ipatch,
                                                                                  varforcings=varforcings)

                    rss_ai = global_cache.land_builder.model_(inputdate.to(global_cache.device))[0,0]
            else:
                varforcings = global_cache.land_builder.dataset_forcing.getdata(1)
                inputdate = global_cache.land_builder.sampler_forcing.getdata(forc_rhoair, hksati, porsl, psi0, bsw,
                                                                              theta_r, alpha_vgm, n_vgm, L_vgm, sc_vgm,
                                                                              fc_vgm, dz_soisno, t_soisno, wliq_soisno,
                                                                              wice_soisno, fsno, qg, is_batch=True,
                                                                              is_tensor=True, id_patch=ipatch,
                                                                              varforcings=varforcings)

                rss_ai = global_cache.land_builder.model_(inputdate.to(global_cache.device))[0, 0]
            global_cache.is_train = True
            global_cache.list_patch_resistance[ipatch] = True
    else:
        rss_ai = torch.tensor(0)

    rss_ai = torch.max(torch.tensor(0), rss_ai)
    rss = rss_temp
    
    # 存储物理公式计算的 rss 用于损失函数的物理约束
    if global_cache.is_ai and not global_cache.is_val:
        global_cache.rss_physics = rss_temp if not isinstance(rss_temp, torch.Tensor) else rss_temp.detach().cpu().item()
    # ----------------------------------------------------------------------------------------------------------------------------
    #  [3] Compute sensible and latent fluxes and their derivatives with respect
    #      to ground temperature using ground temperatures from previous time step.
    #
    # ----------------------------------------------------------------------------------------------------------------------------
    # Always call GroundFluxes for bare ground CASE
    taux, tauy, fseng, fseng_soil, fseng_snow,fevpg, fevpg_soil, fevpg_snow, cgrnd, cgrndl, cgrnds, tref, qref, z0m_g, z0h_g, zol_g, rib_g, ustar_g, tstar_g, qstar_g, fm_g, fh_g, fq_g,  cgrnds_ai, cgrndl_ai, fevpg_ai, fevpg_soil_ai, fevpg_snow_ai, fseng_ai = CoLM_GroundFluxes.GroundFluxes(zlnd, zsno, forc_hgt_u, forc_hgt_t, forc_hgt_q, forc_hpbl,
                 forc_us, forc_vs, forc_t, forc_q, forc_rhoair, forc_psrf, ur, thm, th, thv, t_grnd, qg, rss, rss_ai, dqgdT, htvp,
                 fsno, t_soil, t_snow, q_soil, q_snow, ustar_g, qstar_g, tstar_g, fm_g, fh_g, fq_g)
    obu_g = forc_hgt_u / zol_g #divide by zero
    # ----------------------------------------------------------------------------------------------------------------------------
    #  [4] Canopy temperature, fluxes from the canopy
    # ----------------------------------------------------------------------------------------------------------------------------
    if (patchtype == 0 and global_cache.nl_colm_default['DEF_USE_LCT']) or patchtype > 0:

        sabv = sabvsun + sabvsha

        if lai + sai > 1e-6:
            # soil water stress factor on stomatal resistance
            _nl = global_cache.var_global.nl_soil
            rootr, etrc, rstfac = CoLM_Eroot.eroot(_nl, trsmx0, porsl, psi0, rootfr, dz_soisno[-_nl:], t_soisno[-_nl:], wliq_soisno[-_nl:], global_cache.const_physical.tfrz, bsw, theta_r, alpha_vgm, n_vgm, L_vgm, sc_vgm, fc_vgm)
            # fraction of sunlit and shaded leaves of canopy
            fsun = (1. - math.exp(-min(extkb * lai, 40.))) / max(min(extkb * lai, 40.), 1.e-6)

            if coszen <= 0.0 or sabv < 1.:
                fsun = 0.5

            laisun = lai * fsun
            laisha = lai * (1 - fsun)
            rstfacsun_out = rstfac
            rstfacsha_out = rstfac

            sai, vegwp, gs0sun, gs0sha, tleaf, ldew, ldew_rain, ldew_snow, lai_old, o3uptakesun, o3uptakesha, forc_ozone, taux, tauy, fseng, fseng_soil, fseng_snow, fevpg, fevpg_ai, fevpg_soil, fevpg_snow, cgrnd, cgrndl, cgrnds, tref, qref, rstfacsun_out, rstfacsha_out, gssun_out, gssha_out, rootflux, assimsun_out, etrsun_out, assimsha_out, etrsha_out, rst, assim, respc, fsenl, fevpl, etr, dlrad, ulrad, hprl, z0m, zol, rib, ustar, qstar, tstar, fm, fh, fq, fseng_ai, fevpl_ai, cgrnds_ai, cgrndl_ai = CoLM_LeafTemperature.LeafTemperature(
                patchclass, ipatch, 1, deltim, csoilc, dewmx, htvp, lai, sai, htop, hbot, sqrtdi,
                effcon, vmax25, slti, hlti, shti, hhti, trda, trdm, trop, g1, g0, gradm,
                binter, extkn, extkb, extkd, forc_hgt_u, forc_hgt_t, forc_hgt_q, forc_us, forc_vs, thm,
                th, thv, forc_q, forc_psrf, forc_rhoair, parsun, parsha, sabv, frl, fsun,
                thermk, rstfacsun_out, rstfacsha_out, gssun_out, gssha_out, forc_po2m, forc_pco2m, z0h_g,
                obu_g, ustar_g, zlnd, zsno, fsno, sigf, etrc, t_grnd,
                qg, rss, rss_ai, t_soil, t_snow, q_soil, q_snow, dqgdT,
                emg, tleaf, ldew, ldew_rain, ldew_snow, rootfr,
                kmax_sun, kmax_sha, kmax_xyl, kmax_root, psi50_sun,
                psi50_sha, psi50_xyl, psi50_root, ck, vegwp,
                gs0sun, gs0sha, assimsun_out, etrsun_out,
                assimsha_out, etrsha_out,
                # Ozone stress variables
                o3coefv_sun, o3coefv_sha, o3coefg_sun, o3coefg_sha,
                lai_old, o3uptakesun, o3uptakesha, forc_ozone,
                # end ozone stress variables
                forc_hpbl, qintr_rain, qintr_snow, t_precip,
                smp, hk, hksati, rootflux)
        else:
            tleaf = forc_t
            laisun = 0.
            laisha = 0.
            ldew_rain = 0.
            ldew_snow = 0.
            ldew = 0.
            rstfacsun_out = 0.
            rstfacsha_out = 0.
            if global_cache.nl_colm_default['DEF_USE_PLANTHYDRAULICS']:
                vegwp = -2.5e4

    # =======================================================================
    # [5] Ground temperature
    # =======================================================================

    t_soisno, wice_soisno, wliq_soisno, scv, snowdp, sm, xmf, fact, imelt, snofrz = CoLM_GroundTemperature.GroundTemperature(
        patchtype, lb, len_array, global_cache.var_global.nl_soil, deltim,
        capr, cnfac, vf_quartz, vf_gravels, vf_om, vf_sand, wf_gravels, wf_sand,
        porsl, psi0,
        bsw,
        theta_r, alpha_vgm, n_vgm, L_vgm,
        sc_vgm, fc_vgm,
        csol, k_solids, dksatu, dksatf, dkdry,
        BA_alpha, BA_beta,
        sigf, dz_soisno, z_soisno, zi_soisno,
        t_soisno, t_grnd, t_soil, t_snow, wice_soisno, wliq_soisno, scv, snowdp, fsno,
        frl, dlrad, sabg, sabg_soil, sabg_snow, sabg_snow_lyr,
        fseng, fseng_soil, fseng_snow, fevpg, fevpg_soil, fevpg_snow, cgrnd, htvp, emg,
        imelt, snofrz, sm, xmf, fact, pg_rain, pg_snow, t_precip
    )
    
    # =======================================================================
    # [6] Correct fluxes to present soil temperature
    # =======================================================================

    if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW']:
        t_grnd = t_soisno[0]
        tinc = t_soisno[0] - t_soisno_bef[0]
    else:
        t_grnd = fsno * t_soisno[0] + (1.0 - fsno) * t_soisno[-10]
        tinc = t_grnd - t_grnd_bef

    tensor_tinc = torch.tensor(tinc, requires_grad=False).to(global_cache.device)
    fseng += tinc * cgrnds
    fseng_soil += tinc * cgrnds
    fseng_snow += tinc * cgrnds
    fevpg += tinc * cgrndl
    fevpg_soil += tinc * cgrndl
    fevpg_snow += tinc * cgrndl

    fseng_ai += tensor_tinc * cgrnds_ai
    fevpg_ai += tensor_tinc * cgrndl_ai

    # calculation of evaporative potential; flux in kg m-2 s-1.
    # egidif holds the excess energy IF all water is evaporated
    # during the timestep.  this energy is later added to the sensible heat flux.
    qseva = 0.
    qsubl = 0.
    qfros = 0.
    qsdew = 0.
    qseva_soil = 0.
    qsubl_soil = 0.
    qfros_soil = 0.
    qsdew_soil = 0.
    qseva_snow = 0.
    qsubl_snow = 0.
    qfros_snow = 0.
    qsdew_snow = 0.

    tensor_htvp = torch.tensor(htvp, requires_grad=False).to(global_cache.device)

    if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW']:
        egsmax = (wice_soisno[0] + wliq_soisno[0]) / deltim
        tensor_egsmax = torch.tensor(egsmax, requires_grad=False).to(global_cache.device)
        egidif = max(0., fevpg - egsmax)
        tensor_egidif = torch.max(torch.zeros([]), fevpg_ai - tensor_egsmax)
        fevpg = min(fevpg, egsmax)
        fevpg_ai = torch.min(fevpg_ai, tensor_egsmax)
        fseng += htvp * egidif

        fseng_ai +=  tensor_htvp * tensor_egidif

        if fevpg >= 0.:
            # not allow for sublimation in melting (melting ==> evap. ==> sublimation)
            qseva = min(wliq_soisno[0] / deltim, fevpg)
            qsubl = fevpg - qseva
        else:
            if t_grnd < global_cache.const_physical.tfrz:
                qfros = abs(fevpg)
            else:
                qsdew = abs(fevpg)
    else:
        if lb < 1:  # snow layer exists
            egsmax = (wice_soisno[0] + wliq_soisno[0]) / deltim
            egidif = max(0., fevpg_snow - egsmax)
            fevpg_snow = min(fevpg_snow, egsmax)
            fseng_snow += htvp * egidif
        else:  # no snow layer, attribute to soil
            fevpg_soil = fevpg_soil * (1. - fsno) + fevpg_snow * fsno

        egsmax = (wice_soisno[-10] + wliq_soisno[-10]) / deltim
        egidif = max(0., fevpg_soil - egsmax)
        fevpg_soil = min(fevpg_soil, egsmax)
        fseng_soil += htvp * egidif

        tensor_fsno = torch.tensor(fsno, requires_grad=False)

        if lb < 1:  # snow layer exists
            fseng = fseng_soil * (1. - fsno) + fseng_snow * fsno
            fevpg = fevpg_soil * (1. - fsno) + fevpg_snow * fsno
            fevpg_ai = fevpg_soil * (1. - tensor_fsno) + fevpg_snow * tensor_fsno
        else:  # no snow layer, attribute to soil
            fseng = fseng_soil
            fseng_snow = 0.
            fevpg = fevpg_soil
            tensor_fevpg_soil = torch.tensor(fevpg_soil, requires_grad=False)
            fevpg_ai = tensor_fevpg_soil
            fevpg_snow = 0.

        if fevpg_snow >= 0.:
            # not allow for sublimation in melting (melting ==> evap. ==> sublimation)
            qseva_snow = min(wliq_soisno[0] / deltim, fevpg_snow)
            qsubl_snow = fevpg_snow - qseva_snow
            qseva_snow *= fsno
            qsubl_snow *= fsno
        else:
            # snow temperature < global_cache.const_physical.tfrz
            if t_soisno[0] < global_cache.const_physical.tfrz:
                qfros_snow = abs(fevpg_snow * fsno)
            else:
                qsdew_snow = abs(fevpg_snow * fsno)

        if fevpg_soil >= 0.:
            # not allow for sublimation in melting (melting ==> evap. ==> sublimation)
            qseva_soil = min(wliq_soisno[-10] / deltim, fevpg_soil)
            qsubl_soil = fevpg_soil - qseva_soil
        else:
            # soil temperature < global_cache.const_physical.tfrz
            if t_soisno[-10] < global_cache.const_physical.tfrz:
                qfros_soil = abs(fevpg_soil)
            else:
                qsdew_soil = abs(fevpg_soil)

        if lb < 1:  # snow layer exists
            qseva_soil *= (1. - fsno)
            qsubl_soil *= (1. - fsno)
            qfros_soil *= (1. - fsno)
            qsdew_soil *= (1. - fsno)

    # total fluxes to atmosphere
    fsena = fsenl + fseng
    fevpa = fevpl + fevpg
    tensor_hvap = torch.tensor(global_cache.const_physical.hvap, requires_grad=False).to(global_cache.device)
    # tensor_fevpl = torch.tensor(fevpl, requires_grad=False)
    # tensor_htvp = torch.tensor(htvp, requires_grad=False)

    lfevpa = global_cache.const_physical.hvap * fevpl + htvp * fevpg  # W/m^2 (accounting for sublimation)
    if fevpl_ai is None:
        lfevpa_ai = tensor_hvap * fevpl + tensor_htvp * fevpg_ai
    else:
        lfevpa_ai = tensor_hvap * fevpl_ai + tensor_htvp * fevpg_ai

    # ground heat flux
    fgrnd = 0.0
    tensor_sabg = torch.tensor(sabg, requires_grad=False)
    tensor_emg = torch.tensor(emg, requires_grad=False)
    tensor_pg_rain = torch.tensor(pg_rain, requires_grad=False)
    tensor_pg_snow = torch.tensor(pg_snow, requires_grad=False)
    tensor_cpliq = torch.tensor(global_cache.const_physical.cpliq, requires_grad=False)
    tensor_cpice = torch.tensor(global_cache.const_physical.cpice, requires_grad=False)
    tensor_stefnc = torch.tensor(global_cache.const_physical.stefnc, requires_grad=False)
    tensor_t_precip = torch.tensor(t_precip, requires_grad=False)
    tensor_t_t_grnd = torch.tensor(t_grnd, requires_grad=False)
    tensor_t_dlrad = torch.tensor(dlrad, requires_grad=False)


    if not global_cache.nl_colm_default['DEF_SPLIT_SOILSNOW']:
        fgrnd = (sabg + dlrad * emg -
                 emg * global_cache.const_physical.stefnc * t_grnd_bef**4 -
                 emg * global_cache.const_physical.stefnc * t_grnd_bef**3 * (4. * tinc) -
                 (fseng + fevpg * htvp) +
                 global_cache.const_physical.cpliq * pg_rain * (t_precip - t_grnd) +
                 global_cache.const_physical.cpice * pg_snow * (t_precip - t_grnd))

        fgrnd_ai = (tensor_sabg + tensor_t_dlrad * tensor_emg -
                 tensor_emg * tensor_stefnc * t_grnd_bef**4 -
                 tensor_emg * tensor_stefnc * t_grnd_bef**3 * (4. * tensor_tinc) -
                 (fseng_ai + fevpg_ai * tensor_htvp) +
                 tensor_cpliq * tensor_pg_rain * (tensor_t_precip - tensor_t_t_grnd) +
                 tensor_cpice * tensor_pg_snow * (tensor_t_precip - tensor_t_t_grnd))
    else:
        fgrnd = (sabg + dlrad * emg -
                 fsno * emg * global_cache.const_physical.stefnc * t_snow**4 -
                 (1. - fsno) * emg * global_cache.const_physical.stefnc * t_soil**4 -
                 emg * global_cache.const_physical.stefnc * t_grnd_bef**3 * (4. * tinc) -
                 (fseng + fevpg * htvp) +
                 global_cache.const_physical.cpliq * pg_rain * (t_precip - t_grnd) +
                 global_cache.const_physical.cpice * pg_snow * (t_precip - t_grnd))

        fgrnd_ai = (tensor_sabg + tensor_t_dlrad * tensor_emg -
                 fsno * tensor_emg * tensor_stefnc * t_snow**4 -
                 (1. - fsno) * tensor_emg * tensor_stefnc * t_soil**4 -
                 tensor_emg * tensor_stefnc* t_grnd_bef**3 * (4. * tensor_tinc) -
                 (fseng_ai + fevpg_ai * tensor_htvp) +
                 tensor_cpliq * tensor_pg_rain * (tensor_t_precip - tensor_t_t_grnd) +
                 tensor_cpice * tensor_pg_snow * (tensor_t_precip - tensor_t_t_grnd))

    # outgoing long-wave radiation from canopy + ground
    olrg = ulrad + 4. * emg * global_cache.const_physical.stefnc * t_grnd_bef**3 * tinc

    # averaged bulk surface emissivity
    olrb = global_cache.const_physical.stefnc * t_grnd_bef**3 * (4. * tinc)
    olru = ulrad + emg * olrb
    olrb = ulrad + olrb
    emis = olru / olrb

    # radiative temperature
    if olrg < 0:
        print("MOD_Thermal.F90: Error! Negative outgoing longwave radiation flux:")
        print(ipatch, olrg, tinc, ulrad)
        print(ipatch, errore, sabv, sabg, frl, olrg, fsenl, fseng, global_cache.const_physical.hvap * fevpl, htvp * fevpg, xmf, fgrnd)

    trad = (olrg / global_cache.const_physical.stefnc)**0.25

    # additional variables required by WRF and RSM model
    if lai + sai <= 1e-6:
        ustar = ustar_g
        tstar = tstar_g
        qstar = qstar_g
        rib = rib_g
        zol = zol_g
        z0m = z0m_g
        fm = fm_g
        fh = fh_g
        fq = fq_g
    
    # =======================================================================
    # [7] energy balance error
    # =======================================================================
    # another way to check energy
    # for i in range(len_array):
    #     errore = errore - (t_soisno[i] - t_soisno_bef[i]) / fact[i]

    if global_cache.nl_colm_default['CoLMDEBUG']:
        errore = (sabv + sabg + frl - olrg - fsena - lfevpa - xmf + hprl +
                  global_cache.const_physical.cpliq * pg_rain * (
                              t_precip - t_grnd) + global_cache.const_physical.cpice * pg_snow * (t_precip - t_grnd))

        errore = errore - np.sum((t_soisno - t_soisno_bef) / fact)
        if abs(errore) > 0.5:
            print('MOD_Thermal.F90: energy balance violation')
            print(ipatch, errore, sabv, sabg, frl, olrg, fsenl, fseng, global_cache.const_physical.hvap * fevpl, htvp * fevpg, xmf, hprl)
            print(global_cache.const_physical.cpliq * pg_rain * (t_precip - t_grnd), global_cache.const_physical.cpice * pg_snow * (t_precip - t_grnd))

    del fact
    del t_soisno_bef
    del wice0
    del wliq0

    return sai, vegwp, gs0sun, gs0sha, lai_old, o3uptakesun, o3uptakesha, forc_ozone, tleaf, smp, hk, ldew, ldew_rain, ldew_snow, scv, snowdp, snofrz, imelt, laisun, laisha, gssun_out, gssha_out, rstfacsun_out, rstfacsha_out, assimsun_out, etrsun_out, assimsha_out, etrsha_out, taux, tauy, fsena, fevpa, lfevpa, fsenl, fevpl, etr, fseng, fevpg, olrg, fgrnd, rootr, rootflux, qseva, qsdew, qsubl, qfros, qseva_soil, qsdew_soil, qsubl_soil, qseva_snow, qsdew_snow, qsubl_snow, qfros_snow, sm, tref, qref, trad, rss, rst, assim, respc, emis, z0m, zol, rib, ustar, qstar, tstar, fm, fh, fq, fgrnd_ai, fevpg_ai, lfevpa_ai