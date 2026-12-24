import numpy as np
import math
from numba import njit
from ..utils import global_cache

# Physical constants hardcoded for JIT (values from CoLM_Const_Physical)
_VONKAR = 0.4
_GRAV = 9.80616


def _clamp(x, lo, hi, default):
    """纯 Python 参数钳制: nan/inf/非数值 → default, 有限值钳到 [lo, hi]。
    必须在包装层完成 — numba fastmath 下 isfinite 与 nan 比较均为未定义行为,
    JIT 内部对 nan/inf 的任何守卫都不可靠。"""
    try:
        f = float(x)
    except (TypeError, ValueError):
        f = default
    if not math.isfinite(f):
        f = default
    return min(max(f, lo), hi)


def _clamp_obu(x):
    """Monin-Obukhov 长度: 有限、非零且 |x| >= 0.01, 否则取中性默认 1.0。
    数据置零格点 obu=0 会使 zeta=zldis/obu 除零 (用户报错根因)。"""
    try:
        f = float(x)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(f) or abs(f) < 0.01:
        return 1.0
    return min(max(f, -1.e6), 1.e6)


@njit(cache=True, fastmath=True)
def _moninobukini_core(ur, th, thm, thv, dth, dqh, dthv, zldis, z0m):
    # thv 为虚位温 (thv = th * (1. + 0.61 * q)), 强迫数据中个别格点可能为 0
    # (如被置零的无效点), 若不限制会导致下方 rib 计算除零。真实大气位温
    # 约 200~320 K, 将非正值限制到 1 K 仅影响首轮迭代的 obu 初值, 不影响收敛结果。
    if thv <= 0.0:
        thv = 1.0
    # 数据置零/无效格点会使 z0m=0 (log(zldis/z0m) 除零) 或 zldis<=0
    # (log(非正)=nan/-inf, obu 变为 0 传导至下游除零)。置换为物理合理值。
    if not (z0m > 1.e-6):
        z0m = 0.01
    if not (zldis > 0.0):
        zldis = 1.0

    wc = 0.5
    if dthv >= 0.:
        um = max(ur, 0.1)
    else:
        um = math.sqrt(ur * ur + wc * wc)

    rib = _GRAV * zldis * dthv / (thv * um * um)

    if rib >= 0.:
        zeta = rib * math.log(zldis / z0m) / (1. - 5. * min(rib, 0.19))
        zeta = min(2., max(zeta, 1.e-6))
    else:
        zeta = rib * math.log(zldis / z0m)
        zeta = max(-100., min(zeta, -1.e-6))

    obu = zldis / zeta
    return um, obu


def moninobukini(ur, th, thm, thv, dth, dqh, dthv, zldis, z0m):
    ur = _clamp(ur, 0.0, 200.0, 1.0)
    th = _clamp(th, 150.0, 400.0, 300.0)
    thm = _clamp(thm, 150.0, 400.0, 298.0)
    thv = _clamp(thv, 150.0, 400.0, 300.0)
    dth = _clamp(dth, -50.0, 50.0, 0.0)
    dqh = _clamp(dqh, -0.05, 0.05, 0.0)
    dthv = _clamp(dthv, -50.0, 50.0, 0.0)
    zldis = _clamp(zldis, 0.01, 1000.0, 30.0)
    z0m = _clamp(z0m, 1.e-6, 10.0, 0.01)
    return _moninobukini_core(ur, th, thm, thv, dth, dqh, dthv, zldis, z0m)


@njit(cache=True, fastmath=True)
def psi(k, zeta):
    chik = (1.0 - 16.0 * zeta) ** 0.25
    if k == 1:
        return (2.0 * math.log((1.0 + chik) * 0.5) +
                math.log((1.0 + chik * chik) * 0.5) -
                2.0 * math.atan(chik) +
                2.0 * math.atan(1.0))
    else:
        return 2.0 * math.log((1.0 + chik * chik) * 0.5)


@njit(cache=True, fastmath=True)
def _profile_stable_or_neutral(zldis, z0, zeta, obu):
    # Common tail used by all three profiles for zeta >= -zetat with two branches.
    # Not used directly — kept inline in main functions for clarity/perf.
    return 0.0


@njit(cache=True, fastmath=True)
def _fm_branch(zldis, z0m, obu, zeta, zetam):
    if zeta < -zetam:
        return (math.log(-zetam * obu / z0m) - psi(1, -zetam) + psi(1, z0m / obu)
                + 1.14 * ((-zeta) ** 0.333 - zetam ** 0.333))
    elif zeta < 0.0:
        return math.log(zldis / z0m) - psi(1, zeta) + psi(1, z0m / obu)
    elif zeta <= 1.0:
        return math.log(zldis / z0m) + 5.0 * zeta - 5.0 * z0m / obu
    else:
        return math.log(obu / z0m) + 5.0 - 5.0 * z0m / obu + (5.0 * math.log(zeta) + zeta - 1.0)


@njit(cache=True, fastmath=True)
def _fh_branch(zldis, z0h, obu, zeta, zetat):
    if zeta < -zetat:
        return (math.log(-zetat * obu / z0h) - psi(2, -zetat) + psi(2, z0h / obu)
                + 0.8 * (zetat ** (-0.333) - (-zeta) ** (-0.333)))
    elif zeta < 0.0:
        return math.log(zldis / z0h) - psi(2, zeta) + psi(2, z0h / obu)
    elif zeta <= 1.0:
        return math.log(zldis / z0h) + 5.0 * zeta - 5.0 * z0h / obu
    else:
        return math.log(obu / z0h) + 5.0 - 5.0 * z0h / obu + (5.0 * math.log(zeta) + zeta - 1.0)


@njit(cache=True, fastmath=True)
def _moninobuk_core(hu, ht, hq, displa, z0m, z0h, z0q, obu, um):
    # 防御性保护: 个别格点的 obu/z0*/um 可能为 0 或异常 (如数据置零),
    # 会使 zldis/obu、log(zldis/z0) 除零。阈值远离正常值
    # (|obu|>1 m, z0>1e-4 m, um>0.1 m/s), 不影响正常格点。
    if not (obu != 0.0):
        obu = 1.e-10
    if not (um > 0.0):
        um = 0.1
    if not (z0m > 1.e-6):
        z0m = 0.01
    if not (z0h > 1.e-6):
        z0h = 0.01
    if not (z0q > 1.e-6):
        z0q = 0.01
    zetam = 1.574
    zetat = 0.465

    # Momentum
    zldis = hu - displa
    zeta = zldis / obu
    fm = _fm_branch(zldis, z0m, obu, zeta, zetam)
    if not (fm > 1.e-6):
        fm = 1.e-6             # zldis=z0m 等退化场景下 fm 可解出 0, 防 ustar 除零
    ustar = _VONKAR * um / fm

    # 10 m wind
    zldis = 10.0 + z0m
    zeta = zldis / obu
    fm10m = _fm_branch(zldis, z0m, obu, zeta, zetam)

    # Temperature
    zldis = ht - displa
    zeta = zldis / obu
    fh = _fh_branch(zldis, z0h, obu, zeta, zetat)

    # 2 m temperature
    zldis = 2.0 + z0h
    zeta = zldis / obu
    fh2m = _fh_branch(zldis, z0h, obu, zeta, zetat)

    # Humidity
    zldis = hq - displa
    zeta = zldis / obu
    fq = _fh_branch(zldis, z0q, obu, zeta, zetat)

    # 2 m humidity
    zldis = 2.0 + z0h
    zeta = zldis / obu
    fq2m = _fh_branch(zldis, z0q, obu, zeta, zetat)

    return ustar, fh2m, fq2m, fm10m, fm, fh, fq


def moninobuk(hu, ht, hq, displa, z0m, z0h, z0q, obu, um):
    # 包装层钳制: nan/inf/置零值 → 物理默认值, 防 JIT 内除零
    # (fastmath 下 JIT 内守卫对 nan 不可靠, 见 _clamp 注释)。
    displa = _clamp(displa, 0.0, 100.0, 0.0)
    hu = _clamp(hu, displa + 0.1, 1000.0, 30.0)
    ht = _clamp(ht, displa + 0.1, 1000.0, 30.0)
    hq = _clamp(hq, displa + 0.1, 1000.0, 30.0)
    z0m = _clamp(z0m, 1.e-6, 10.0, 0.01)
    z0h = _clamp(z0h, 1.e-6, 10.0, 0.01)
    z0q = _clamp(z0q, 1.e-6, 10.0, 0.01)
    obu = _clamp_obu(obu)
    um = _clamp(um, 0.05, 100.0, 1.0)
    return _moninobuk_core(hu, ht, hq, displa, z0m, z0h, z0q, obu, um)


@njit(cache=True, fastmath=True)
def _moninobukm_core(hu, ht, hq, displa, z0m, z0h, z0q, obu, um, displat, z0mt, htop):
    # 防御性保护: 同 moninobuk, 防 obu/z0*/um 异常值除零。
    if not (obu != 0.0):
        obu = 1.e-10
    if not (um > 0.0):
        um = 0.1
    if not (z0m > 1.e-6):
        z0m = 0.01
    if not (z0h > 1.e-6):
        z0h = 0.01
    if not (z0q > 1.e-6):
        z0q = 0.01
    zetam = 1.574
    zetat = 0.465

    # Momentum
    zldis = hu - displa
    zeta = zldis / obu
    fm = _fm_branch(zldis, z0m, obu, zeta, zetam)
    if not (fm > 1.e-6):
        fm = 1.e-6             # zldis=z0m 等退化场景下 fm 可解出 0, 防 ustar 除零
    ustar = _VONKAR * um / fm

    # canopy top wind
    zldis = htop - displa
    zeta = zldis / obu
    fmtop = _fm_branch(zldis, z0m, obu, zeta, zetam)

    # Temperature
    zldis = ht - displa
    zeta = zldis / obu
    fh = _fh_branch(zldis, z0h, obu, zeta, zetat)

    # 2 m temperature
    zldis = 2.0 + z0h
    zeta = zldis / obu
    fh2m = _fh_branch(zldis, z0h, obu, zeta, zetat)

    # Top-layer temperature (unused output in original but needed further down)
    zldis = displat + z0mt - displa
    if zldis <= 0.0:
        zldis = 0.1           # 防 log(非正)=nan (fastmath 下 nan 传导会导致除零)
    zeta = zldis / obu
    fht = _fh_branch(zldis, z0h, obu, zeta, zetat)

    # phih at canopy top
    zldis = htop - displa
    zeta = zldis / obu
    if zeta < -zetat:
        phih = 0.9 * _VONKAR ** 1.333 * (-zeta) ** (-0.333)
    elif zeta < 0.0:
        phih = (1. - 16. * zeta) ** (-0.5)
    elif zeta <= 1.0:
        phih = 1. + 5. * zeta
    else:
        phih = 5. + zeta

    # Humidity
    zldis = hq - displa
    zeta = zldis / obu
    fq = _fh_branch(zldis, z0q, obu, zeta, zetat)

    # 2 m humidity
    zldis = 2.0 + z0h
    zeta = zldis / obu
    fq2m = _fh_branch(zldis, z0q, obu, zeta, zetat)

    # Top-layer humidity
    zldis = displat + z0mt - displa
    if zldis <= 0.0:
        zldis = 0.1           # 防 log(非正)=nan
    zeta = zldis / obu
    fqt = _fh_branch(zldis, z0q, obu, zeta, zetat)

    return ustar, fh2m, fq2m, fmtop, fm, fh, fq, fht, fqt, phih


def moninobukm(hu, ht, hq, displa, z0m, z0h, z0q, obu, um, displat, z0mt, htop):
    # 包装层钳制: 同 moninobuk, 另加 displat/z0mt/htop。
    displa = _clamp(displa, 0.0, 100.0, 0.0)
    hu = _clamp(hu, displa + 0.1, 1000.0, 30.0)
    ht = _clamp(ht, displa + 0.1, 1000.0, 30.0)
    hq = _clamp(hq, displa + 0.1, 1000.0, 30.0)
    z0m = _clamp(z0m, 1.e-6, 10.0, 0.01)
    z0h = _clamp(z0h, 1.e-6, 10.0, 0.01)
    z0q = _clamp(z0q, 1.e-6, 10.0, 0.01)
    obu = _clamp_obu(obu)
    um = _clamp(um, 0.05, 100.0, 1.0)
    displat = _clamp(displat, 0.0, 100.0, 0.0)
    z0mt = _clamp(z0mt, 1.e-6, 10.0, 0.01)
    htop = _clamp(htop, displa + 0.1, 1000.0, 30.0)
    return _moninobukm_core(hu, ht, hq, displa, z0m, z0h, z0q, obu, um,
                            displat, z0mt, htop)


@njit(cache=True, fastmath=True)
def _kintmoninobuk_core(displa, z0h, obu, ustar, ztop, zbot):
    # 防御性保护: 同 kmoninobuk, 防 obu=0 (zeta 除零)、ustar=0 (1/0 除零)、
    # z0h=0 (log 除零) 等数据置零场景。
    if not (obu != 0.0):
        obu = 1.e-10
    if not (z0h > 1.e-6):
        z0h = 0.01
    if not (ustar > 0.0):
        ustar = 0.1
    if not (0.0 <= displa <= 100.0):
        displa = 0.0
    if not (0.0 <= ztop <= 1000.0):
        ztop = 0.0
    if not (0.0 <= zbot <= 1000.0):
        zbot = 0.0
    if ztop <= zbot:
        # 零长度积分区间 (如 htop 被置零导致的退化冠层), 积分为 0。
        return 0.0
    zetat = 0.465
    zldis = ztop - displa
    zeta = zldis / obu
    fh_top = _fh_branch(zldis, z0h, obu, zeta, zetat)

    zldis = zbot - displa
    zeta = zldis / obu
    fh_bot = _fh_branch(zldis, z0h, obu, zeta, zetat)

    diff = fh_top - fh_bot
    # 防 |diff|≈0 除零: 物理上廓线差量级远大于 1e-3
    # (ztop-zbot >= 1e-6 由包装层保证, 此处仅兑底极端数值巧合)。
    if diff >= 0.0:
        if diff < 1.e-3:
            diff = 1.e-3
    else:
        if diff > -1.e-3:
            diff = -1.e-3
    den = _VONKAR / diff * ustar
    return 1.0 / den


def kintmoninobuk(displa, z0h, obu, ustar, ztop, zbot):
    # 包装层钳制: 同 kmoninobuk。
    # zbot 须高于零平面位移, 否则 zldis=zbot-displa 为负, log(负)=nan;
    # fastmath 下 nan 作除数即未定义行为, 会被优化成除零异常。
    displa = _clamp(displa, 0.0, 100.0, 0.0)
    z0h = _clamp(z0h, 1.e-6, 10.0, 0.01)
    obu = _clamp_obu(obu)
    ustar = _clamp(ustar, 0.01, 10.0, 0.1)
    zbot = _clamp(zbot, displa + 1.e-6, 1000.0, 0.0)
    ztop = _clamp(ztop, zbot + 1.e-6, 1000.0, 0.0)
    return _kintmoninobuk_core(displa, z0h, obu, ustar, ztop, zbot)


@njit(cache=True, fastmath=True)
def _kmoninobuk_core(displa, obu, ustar, z):
    # 防御性保护: obu=0 会使 zeta=zldis/obu 除零 (Monin-Obukhov 长度,
    # 数据置零或中性层结极限时趋近 0); displa=inf 会使 phih=0 进而
    # 返回值除零。阈值远离正常值, 不影响正常格点。
    if not (obu != 0.0):
        obu = 1.e-10
    if not (0.0 <= displa <= 100.0):
        displa = 0.0
    if not (ustar > 0.0):
        ustar = 0.1
    if not (0.0 <= z <= 1000.0):
        z = 0.0
    if z <= displa:
        return 0.0
    zldis = z - displa
    zeta = zldis / obu
    zetat = 0.465
    if zeta < -zetat:
        phih = 0.9 * _VONKAR ** 1.333 * (-zeta) ** (-0.333)
    elif zeta < 0:
        phih = (1.0 - 16.0 * zeta) ** (-0.5)
    elif zeta <= 1:
        phih = 1.0 + 5.0 * zeta
    else:
        phih = 5.0 + zeta
    return _VONKAR * (z - displa) * ustar / phih


def kmoninobuk(displa, obu, ustar, z):
    # 包装层钳制: nan/inf/置零值 → 物理默认值。
    displa = _clamp(displa, 0.0, 100.0, 0.0)
    obu = _clamp_obu(obu)
    ustar = _clamp(ustar, 0.01, 10.0, 0.1)
    z = _clamp(z, 0.0, 1000.0, 0.0)
    return _kmoninobuk_core(displa, obu, ustar, z)
