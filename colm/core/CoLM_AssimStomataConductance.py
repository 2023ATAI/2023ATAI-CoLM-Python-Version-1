import os
import numpy as np
import math
from numba import njit


@njit(cache=True, fastmath=True)
def sortin(eyy, pco2y, range1, gammas, ic, iterationtotal):
    if ic < 4:
        eyy_a = 1.0
        if eyy[0] < 0.0:
            eyy_a = -1.0
        pco2y[0] = gammas + 0.5 * range1
        pco2y[1] = gammas + range1 * (0.5 - 0.3 * eyy_a)
        pco2y[2] = pco2y[0] - (pco2y[0] - pco2y[1]) / (eyy[0] - eyy[1] + 1.e-10) * eyy[0]

        pmin = min(pco2y[0], pco2y[1])
        emin = min(eyy[0], eyy[1])
        if emin > 0.0 and pco2y[2] > pmin:
            pco2y[2] = gammas
        return

    n = ic - 1
    for j in range(1, n):
        a = eyy[j]
        b = pco2y[j]
        i_last = 0
        for i in range(j - 1, 0, -1):
            if eyy[i] <= a:
                break
            eyy[i + 1] = eyy[i]
            pco2y[i + 1] = pco2y[i]
            i_last = i
        eyy[0] = a
        pco2y[0] = b

    pco2b = 0.0
    is_val = 1
    for ix in range(n):
        if eyy[ix] < 0.0:
            pco2b = pco2y[ix]
            is_val = ix + 1
    i1 = max(1, is_val - 1)
    i1 = min(n - 2, i1)
    i2 = i1 + 1
    i3 = i1 + 2
    isp = is_val + 1
    isp = min(isp, n)
    is_val = isp - 1

    pco2yl = pco2y[is_val - 1] - (pco2y[is_val - 1] - pco2y[isp]) / (eyy[is_val - 1] - eyy[isp] + 1.e-10) * eyy[is_val - 1]

    ac1 = eyy[i1] ** 2 - eyy[i2] ** 2
    ac2 = eyy[i2] ** 2 - eyy[i3] ** 2
    bc1 = eyy[i1] - eyy[i2]
    bc2 = eyy[i2] - eyy[i3]
    cc1 = pco2y[i1] - pco2y[i2]
    cc2 = pco2y[i2] - pco2y[i3]
    bterm = (cc1 * ac2 - cc2 * ac1) / (bc1 * ac2 - ac1 * bc2 + 1.e-10)
    aterm = (cc1 - bc1 * bterm) / (ac1 + 1.e-10)
    cterm = pco2y[i2] - aterm * eyy[i2] ** 2 - bterm * eyy[i2]
    pco2yq = cterm
    pco2yq = max(pco2yq, pco2b)
    pco2y[ic - 1] = (pco2yl + pco2yq) / 2.0
    if pco2y[ic - 1] < 0.01:
        pco2y[ic - 1] = 0.01


@njit(cache=True, fastmath=True)
def _calc_photo_params(tlef, po2m, par, psrf, rstfac, rb, effcon, vmax25,
                       trop, slti, hlti, shti, hhti, trda, trdm,
                       cint0, cint1, cint2):
    c3 = 0.0
    if effcon > 0.07:
        c3 = 1.0
    c4 = 1.0 - c3

    qt = 0.1 * (tlef - trop)
    kc = 30.0 * 2.1 ** qt
    ko = 30000.0 * 1.2 ** qt
    gammas = 0.5 * po2m / (2600.0 * 0.57 ** qt) * c3
    rrkk = kc * (1.0 + po2m / ko) * c3

    vm = vmax25 * 2.1 ** qt
    templ = 1.0 + math.exp(slti * (hlti - tlef))
    temph = 1.0 + math.exp(shti * (tlef - hhti))
    vm = vm / temph * rstfac * c3 + vm / (templ * temph) * rstfac * c4
    vm = vm * cint0

    rgas = 8.314467591
    jmax25 = 1.97 * vmax25
    jmax = jmax25 * math.exp(37.e3 * (tlef - trop) / (rgas * trop * tlef)) * \
           (1.0 + math.exp((710.0 * trop - 220.e3) / (rgas * trop))) / \
           (1.0 + math.exp((710.0 * tlef - 220.e3) / (rgas * tlef)))
    jmax = jmax * rstfac
    jmax = jmax * cint1

    epar_val = 4.6e-6 * par * effcon
    if epar_val > jmax:
        epar_val = jmax
    respcp = 0.015 * c3 + 0.025 * c4
    respc = respcp * vmax25 * 2.0 ** qt / (1.0 + math.exp(trda * (tlef - trdm))) * rstfac
    respc = respc * cint0

    omss = (vmax25 / 2.0) * (1.8 ** qt) / templ * rstfac * c3 + (vmax25 / 5.0) * (1.8 ** qt) * rstfac * c4
    omss = omss * cint0

    tprcor = 44.6 * 273.16 * psrf / 1.013e5
    gbh2o = 1.0 / rb * tprcor / tlef
    if not (gbh2o > 0.0):
        # rb=inf 等极端输入会使 gbh2o=0, 导致调用方 co2s 与 Medlyn 公式除零。
        gbh2o = 1.e-6

    return vm, epar_val, respc, omss, gbh2o, gammas, rrkk, c3, c4


def calc_photo_params(tlef, po2m, par, psrf, rstfac, rb, effcon, vmax25,
                      trop, slti, hlti, shti, hhti, trda, trdm, cint):
    return _calc_photo_params(float(tlef), float(po2m), float(par), float(psrf),
                              float(rstfac), float(rb), float(effcon), float(vmax25),
                              float(trop), float(slti), float(hlti), float(shti),
                              float(hhti), float(trda), float(trdm),
                              float(cint[0]), float(cint[1]), float(cint[2]))


@njit(cache=True, fastmath=True)
def _stomata_core(vmax25, effcon, slti, hlti, shti, hhti, trda, trdm, trop,
                  g1, g0, gradm, binter, tm, psrf, po2m, pco2m, pco2a, ea, ei,
                  tlef, par, o3coefv, o3coefg, rb, ra, rstfac,
                  cint0, cint1, cint2, use_medlyn):
    # 防御性保护: 个别格点（如强迫数据置零点）的物理量可能为 0 或 NaN,
    # 导致下方 gbh2o/co2m/co2a/hcdma/jmax/ome 等计算除零。
    # 限制到物理合理下限, 不影响正常格点（真实值均远大于阈值）。
    # 注意: 用 `not (x > 0)` 而非 `x <= 0`, 因为 NaN 比较恒为 False, 前者能同时拦 NaN。
    if not (psrf > 0.0):
        psrf = 101325.0          # 标准海平面气压 (Pa)
    if not (tlef > 180.0):
        # 叶温物理下限 (地球自然最低气温约 184K)。除拦截 0/负数/NaN 外,
        # 也拦截 denormal 等极小值, 防止下方 gsh2o*tlef/tprcor 下溢为 0。
        tlef = 280.0
    elif tlef > 400.0:
        # 叶温异常爆炸 (如 Newton 迭代发散) 会使 qt 极大, 导致 0.57**qt
        # 下溢为 0, 进而在 gammas 计算中除零。限制到物理上限。
        tlef = 400.0
    if not (rb > 0.0):
        rb = 1.0                 # 叶边界层阻力下限, 真实值通常 > 10 s/m
    if not (gradm > 0.0):
        gradm = 1.0              # Ball-Berry 斜率下限, C3约9, C4约4
    if not (trop > 0.0):
        trop = 298.0             # 光合最适温度 (K), 典型 C3 值
    elif trop > 350.0:
        trop = 350.0             # 同理, 防止 qt 过大导致幂运算下溢/溢出
    if not (po2m > 0.0):
        po2m = 21000.0           # 大气 O2 分压 (Pa)
    if not (pco2m > 0.0):
        pco2m = 35.0             # 大气 CO2 分压 (Pa), ~350 ppm
    if not (ei > 0.0):
        ei = 100.0               # 叶面饱和水汽压下限 (Pa), 极干燥但不为零
    if not (ea > 0.0):
        ea = 100.0               # 大气水汽压下限 (Pa)

    iterationtotal = 6
    eyy = np.zeros(iterationtotal)
    pco2y = np.zeros(iterationtotal)

    vm, epar, respc, omss, gbh2o, gammas, rrkk, c3, c4 = _calc_photo_params(
        tlef, po2m, par, psrf, rstfac, rb, effcon, vmax25,
        trop, slti, hlti, shti, hhti, trda, trdm, cint0, cint1, cint2)

    bintc = binter * max(0.1, rstfac) * cint2
    tprcor = 44.6 * 273.16 * psrf / 1.013e5
    co2m = pco2m / psrf
    co2a = pco2a / psrf
    range1 = pco2m * (1.0 - 1.6 / gradm) - gammas

    assim = 0.0
    gsh2o = 1.e-6
    for ic in range(iterationtotal):
        sortin(eyy, pco2y, range1, gammas, ic, iterationtotal)
        pco2i = pco2y[ic]
        # C4 植物 (effcon<=0.07) 时 gammas=0 且 rrkk=0; 若 gradm 使 range1=0
        # (如 gradm=1.6), pco2i 会被解出 0, 导致下方 (pco2i+rrkk)、
        # (pco2i+2*gammas) 两个分母除零。胞间 CO2 分压物理上恒为正。
        # 用 `not (x > 0)` 拦截 0/负数/NaN。
        if not (pco2i > 0.0):
            pco2i = 1.e-5

        atheta = 0.877
        btheta = 0.95

        omc = vm * (pco2i - gammas) / (pco2i + rrkk) * c3 + vm * c4
        ome = epar * (pco2i - gammas) / (pco2i + 2.0 * gammas) * c3 + epar * c4
        oms = omss * c3 + omss * pco2i * c4

        sqrtin_1 = (ome + omc) ** 2 - 4.0 * atheta * ome * omc
        if sqrtin_1 < 0.0:
            sqrtin_1 = 0.0
        omp = ((ome + omc) - math.sqrt(sqrtin_1)) / (2.0 * atheta)
        sqrtin_2 = (omp + oms) ** 2 - 4.0 * btheta * omp * oms
        if sqrtin_2 < 0.0:
            sqrtin_2 = 0.0
        assim_val = (oms + omp - math.sqrt(sqrtin_2)) / (2.0 * btheta)
        if assim_val < 0.0:
            assim_val = 0.0
        assim = assim_val
        assimn = assim - respc

        co2s = co2a - 1.37 * assimn / gbh2o
        co2st = min(co2s, co2a)
        if not (co2st > 1.e-5):
            co2st = 1.e-5
        assmt = max(1.e-12, assimn)
        if not (assmt > 1.e-12):
            assmt = 1.e-12

        if use_medlyn:
            vpd = max((ei - ea), 50.0) * 1.e-3
            acp = 1.6 * assmt / co2st
            aquad = 1.0
            bquad = -2.0 * (g0 * 1.e-6 + acp) - (g1 * acp) ** 2 / (gbh2o * vpd)
            cquad = (g0 * 1.e-6) ** 2 + (2.0 * g0 * 1.e-6 + acp * (1.0 - g1 ** 2) / vpd) * acp
            sqrtin = bquad ** 2 - 4.0 * aquad * cquad
            if sqrtin < 0.0:
                sqrtin = 0.0
            gsh2o = (-bquad + math.sqrt(sqrtin)) / (2.0 * aquad)
        else:
            hcdma = ei * co2st / (gradm * assmt)
            aquad = hcdma
            bquad = gbh2o * hcdma - ei - bintc * hcdma
            cquad = -gbh2o * (ea + hcdma * bintc)
            sqrtin = bquad ** 2 - 4.0 * aquad * cquad
            if sqrtin < 0.0:
                sqrtin = 0.0
            gsh2o = (-bquad + math.sqrt(sqrtin)) / (2.0 * aquad)
            es = (gsh2o - bintc) * hcdma
            if es > ei:
                es = ei
            if es < 1.e-2:
                es = 1.e-2
            gsh2o = es / hcdma + bintc

        # gsh2o 在 assim≈0 时可能被二次方程解出 0 (如强迫数据置零点),
        # 若不限制, 下方 assimn/gsh2o 和 1.0/(gsh2o*tlef/tprcor) 均除零。
        if not (gsh2o > 1.e-10):
            gsh2o = 1.e-10

        pco2in = (co2s - 1.6 * assimn / gsh2o) * psrf
        eyy[ic] = pco2i - pco2in
        if abs(eyy[ic]) < 0.1:
            break

    rstd = gsh2o * tlef / tprcor
    if not (rstd > 0.0):
        # psrf=inf 或极小 tlef 等极端输入会使分母下溢为 0, 直接取最大气孔阻力。
        rst = 1.e6
    else:
        rst = min(1.e6, 1.0 / rstd)
    return assim, respc, rst


def _clamp(x, lo, hi, default):
    """钳制输入到物理合理范围: 非有限值 (inf/nan)、超出 [lo,hi] 的值
    统一替换为默认值。防止 numba fastmath 下非有限中间量触发除零。"""
    try:
        x = float(x)
    except (TypeError, ValueError):
        return default
    if math.isfinite(x) and lo <= x <= hi:
        return x
    return default


def stomata(co_lm, vmax25, effcon, slti, hlti, shti, hhti, trda, trdm, trop, g1, g0, gradm, binter, tm,
            psrf, po2m, pco2m, pco2a, ea, ei, tlef, par, o3coefv, o3coefg,
            rb, ra, rstfac, cint, assim, respc, rst):
    use_medlyn = bool(co_lm['DEF_USE_MEDLYNST'])

    # 保留原始输入用于下方诊断打印
    _raw = (vmax25, effcon, slti, hlti, shti, hhti, trda, trdm, trop,
            g1, g0, gradm, binter, tm, psrf, po2m, pco2m, pco2a, ea, ei,
            tlef, par, o3coefv, o3coefg, rb, ra, rstfac,
            tuple(cint), use_medlyn)

    # 防御性钳制: 个别格点 (如强迫数据强制置零点、Newton 迭代发散的 inf/nan)
    # 会使下方计算除零。统一替换为物理合理默认值, 正常格点完全不受影响。
    vmax25 = _clamp(vmax25, 1.e-12, 1.e-2, 1.e-4)
    effcon = _clamp(effcon, 0.01, 1.0, 0.1)
    slti = _clamp(slti, 0.01, 1.0, 0.3)
    hlti = _clamp(hlti, 200.0, 400.0, 288.0)
    shti = _clamp(shti, 0.01, 1.0, 0.3)
    hhti = _clamp(hhti, 250.0, 400.0, 313.0)
    trda = _clamp(trda, 0.01, 1.0, 0.3)
    trdm = _clamp(trdm, 250.0, 400.0, 298.0)
    trop = _clamp(trop, 250.0, 350.0, 298.0)
    g1 = _clamp(g1, 0.0, 50.0, 9.0)
    g0 = _clamp(g0, 0.0, 1.0, 0.01)
    gradm = _clamp(gradm, 0.5, 50.0, 9.0)
    binter = _clamp(binter, 0.0, 1.0, 0.01)
    tm = _clamp(tm, 180.0, 400.0, 298.0)
    psrf = _clamp(psrf, 5.e4, 1.1e5, 101325.0)
    po2m = _clamp(po2m, 1.e3, 3.e4, 21000.0)
    pco2m = _clamp(pco2m, 1.e-2, 2.e3, 40.0)
    pco2a = _clamp(pco2a, 1.e-2, 2.e3, 40.0)
    ea = _clamp(ea, 1.0, 1.e4, 1000.0)
    ei = _clamp(ei, 1.0, 1.e5, 2000.0)
    tlef = _clamp(tlef, 180.0, 400.0, 298.0)
    par = _clamp(par, 0.0, 5000.0, 500.0)
    o3coefv = _clamp(o3coefv, 0.0, 10.0, 1.0)
    o3coefg = _clamp(o3coefg, 0.0, 10.0, 1.0)
    rb = _clamp(rb, 0.05, 1.e5, 100.0)
    ra = _clamp(ra, 0.05, 1.e5, 50.0)
    rstfac = _clamp(rstfac, 0.0, 10.0, 1.0)
    cint0 = _clamp(cint[0], 0.0, 100.0, 1.0)
    cint1 = _clamp(cint[1], 0.0, 100.0, 1.0)
    cint2 = _clamp(cint[2], 0.0, 100.0, 1.0)

    try:
        return _stomata_core(vmax25, effcon, slti, hlti, shti, hhti, trda, trdm,
                             trop, g1, g0, gradm, binter, tm, psrf, po2m,
                             pco2m, pco2a, ea, ei, tlef, par, o3coefv, o3coefg,
                             rb, ra, rstfac, cint0, cint1, cint2, use_medlyn)
    except ZeroDivisionError:
        # 诊断打印: 若仍触发除零, 打印全部原始输入以便定位触发格点。
        (rvmax25, reffcon, rslti, rhlti, rshti, rhhti, rtrda, rtrdm, rtrop,
         rg1, rg0, rgradm, rbinter, rtm, rpsrf, rpo2m, rpco2m, rpco2a, rea, rei,
         rtlef, rpar, ro3coefv, ro3coefg, rrb, rra, rrstfac, rcint, rmedlyn) = _raw
        print('[stomata] ZeroDivisionError. Inputs: vmax25=%s effcon=%s slti=%s hlti=%s shti=%s hhti=%s trda=%s trdm=%s trop=%s' %
              (rvmax25, reffcon, rslti, rhlti, rshti, rhhti, rtrda, rtrdm, rtrop))
        print('[stomata] g1=%s g0=%s gradm=%s binter=%s tm=%s psrf=%s po2m=%s pco2m=%s pco2a=%s' %
              (rg1, rg0, rgradm, rbinter, rtm, rpsrf, rpo2m, rpco2m, rpco2a))
        print('[stomata] ea=%s ei=%s tlef=%s par=%s o3coefv=%s o3coefg=%s rb=%s ra=%s rstfac=%s' %
              (rea, rei, rtlef, rpar, ro3coefv, ro3coefg, rrb, rra, rrstfac))
        print('[stomata] cint=%s use_medlyn=%s' % (list(rcint), rmedlyn))
        raise
