import math
import numpy as np
import torch
from . import CoLM_FrictionVelocity
from . import CoLM_TurbulenceLEddy
from ..utils import global_cache
def GroundFluxes(zlnd, zsno, hu, ht, hq, hpbl, us, vs, tm, qm, rhoair, psrf,
                 ur, thm, th, thv, t_grnd, qg, rss, rss_ai, dqgdT, htvp,
                 fsno, t_soil, t_snow, q_soil, q_snow,
                 ustar, qstar, tstar, fm, fh, fq):

    # Cache frequently-accessed constants as locals (attribute lookup in the
    # stability iteration was ~30% of this function's time on the profile).
    _cp = global_cache.const_physical
    vonkar = _cp.vonkar
    grav = _cp.grav
    cpair = _cp.cpair
    _nlc = global_cache.nl_colm_default
    use_cbl_height = _nlc['DEF_USE_CBL_HEIGHT']
    rss_scheme = _nlc['DEF_RSS_SCHEME']

    # ----------------------- Dummy argument --------------------------------
    # initial roughness length
    z0mg = (1.0 - fsno) * zlnd + fsno * zsno
    z0hg = z0mg
    z0qg = z0mg
    # potential temperatur at the reference height
    beta = 1.0
    zii = 1000.0
    z0m = z0mg
    # --------------------------------------------------------------------------------------------------------------
    # Compute sensible and latent fluxes and their derivatives with respect
    # to ground temperature using ground temperatures from previous time step.
    # --------------------------------------------------------------------------------------------------------------
    # Initialization variables
    nmozsgn = 0
    obuold = 0.0

    dth = thm - t_grnd
    dqh = qm - qg
    # 置零/无效格点防护: thv<=0 (或 nan) 会使下方 zeta = .../(ustar**2*thv) 除零
    if not (thv > 0.0):
        thv = 300.0
    dthv = dth * (1.0 + 0.61 * qm) + 0.61 * th * dqh
    zldis = hu - 0.0
    fh2m = 0.0       #! relation for temperature at 2m
    fq2m = 0.0       #! relation for specific humidity at 2m
    zeta = 0.0

    um, obu = CoLM_FrictionVelocity.moninobukini(ur, th, thm, thv, dth, dqh, dthv, zldis, z0mg)
    # Evaluated stability-dependent variables using moz from prior iteration
    niters = 6

    # begin stability iteration
    for iter in range(niters):
        displax = 0.
        if use_cbl_height:
            ustar, fh2m, fq2m, fm10m, fm, fh, fq = CoLM_TurbulenceLEddy.moninobuk_leddy(hu, ht, hq, displax, z0mg, z0hg, z0qg, obu, um, hpbl)
        else:
            ustar,fh2m,fq2m,fm10m,fm,fh,fq = CoLM_FrictionVelocity.moninobuk(hu, ht, hq, displax, z0mg, z0hg, z0qg, obu, um)

        # 防 zeta/ram 除零: leddy 分支或置零输入可能给出 ustar<=0 (nan 免疫)
        if not (ustar > 0.0):
            ustar = 0.1

        tstar = vonkar / fh * dth
        qstar = vonkar / fq * dqh

        z0hg = z0mg / math.exp(0.13 * (ustar * z0mg / 1.5e-5) ** 0.45)
        z0qg = z0hg

        # 2023.04.06, weinan
        thvstar = tstar * (1.0 + 0.61 * qm) + 0.61 * th * qstar
        zeta = zldis * vonkar * grav * thvstar / (ustar ** 2 * thv)
        if zeta >= 0.0:     # stable
            zeta = min(2.0, max(zeta, 1e-6))
        else:               # unstable
            zeta = max(-100.0, min(zeta, -1e-6))
        obu = zldis / zeta

        if zeta >= 0.0:
            um = max(ur, 0.1)
        else:
            if use_cbl_height:
                zii = max(5.0 * hu, hpbl)
            wc = (-grav * ustar * thvstar * zii / thv) ** (1.0 / 3.0)
            wc2 = beta * beta * (wc ** 2)
            um = math.sqrt(ur ** 2 + wc2)

        if obuold * obu < 0.0:
            nmozsgn += 1
        if nmozsgn >= 4:
            break
        obuold = obu

    # Get derivative of fluxes with repect to ground temperature
    ram = 1.0 / (ustar ** 2 / um)
    rah = 1.0 / (vonkar / fh * ustar)
    raw = 1.0 / (vonkar / fq * ustar)

    raih = rhoair * cpair / rah

    tensor_rhoair = torch.tensor(rhoair, requires_grad=False).to(global_cache.device)
    tensor_raw = torch.tensor(raw, requires_grad=False).to(global_cache.device)
    tensor_dqgdT = torch.tensor(dqgdT, requires_grad=False).to(global_cache.device)
    tensor_dqh = torch.tensor(dqh, requires_grad=False).to(global_cache.device)

    raiw = 0
    raiw_ai = None
    if dqh > 0.0:
        raiw_ai = tensor_rhoair / tensor_raw  #dew case. no soil resistance
    else:
        if rss_scheme == 4:
            raiw_ai = rss_ai * tensor_rhoair / tensor_raw
        else:
            raiw_ai = tensor_rhoair / (tensor_raw + rss_ai)


    if dqh > 0.0:
        raiw = rhoair / raw  # dew case. no soil resistance
    else:
        if rss_scheme == 4:
            raiw = rss * rhoair / raw
        else:
            raiw = rhoair / (raw + rss)

    cgrnds = raih
    cgrnds_ai = torch.tensor(raih, requires_grad=False).to(global_cache.device)

    cgrndl = raiw * dqgdT
    cgrndl_ai = raiw_ai * tensor_dqgdT

    cgrnd = cgrnds + htvp * cgrndl
    # tensor_htvp = torch.tensor(htvp, requires_grad=False)
    tensor_raih = torch.tensor(raih, requires_grad=False).to(global_cache.device)
    # tensor_cgrnds = torch.tensor(cgrnds, requires_grad=False)
    # cgrnd_ai = tensor_raih + tensor_htvp * cgrndl_ai

    zol = zeta
    rib = min(5.0, zol * ustar ** 2 / (vonkar ** 2 / (fh * um ** 2)))

    # surface fluxes of momentum, sensible and latent
    # using ground temperatures from previous time step
    taux = -rhoair * us / ram
    tauy = -rhoair * vs / ram

    tensor_dth = torch.tensor(dth, requires_grad=False).to(global_cache.device)

    fseng = -raih * dth
    fevpg = -raiw * dqh

    fseng_ai = -tensor_raih * tensor_dth
    fevpg_ai = -raiw_ai * tensor_dqh

    fseng_soil = -raih * (thm - t_soil)
    fseng_snow = -raih * (thm - t_snow)

    tensor_qm = torch.tensor(qm, requires_grad=False).to(global_cache.device)
    tensor_q_soil = torch.tensor(q_soil, requires_grad=False).to(global_cache.device)
    tensor_q_snow = torch.tensor(q_snow, requires_grad=False).to(global_cache.device)
    fevpg_soil_ai = -raiw_ai * (tensor_qm - tensor_q_soil)
    fevpg_snow_ai = -raiw_ai * (tensor_qm - tensor_q_snow)

    fevpg_soil = -raiw * (qm - q_soil)
    fevpg_snow = -raiw * (qm - q_snow)

    # 2 m height air temperature
    inv_vonkar = 1.0 / vonkar
    tref = thm + vonkar / fh * dth * (fh2m * inv_vonkar - fh * inv_vonkar)
    qref = qm + vonkar / fq * dqh * (fq2m * inv_vonkar - fq * inv_vonkar)

    return taux, tauy, fseng, fseng_soil, fseng_snow, fevpg, fevpg_soil, fevpg_snow, cgrnd, cgrndl, cgrnds, tref, qref, z0m, z0hg, zol, rib, ustar, tstar, qstar, fm, fh, fq, cgrnds_ai, cgrndl_ai, fevpg_ai, fevpg_soil_ai, fevpg_snow_ai, fseng_ai



