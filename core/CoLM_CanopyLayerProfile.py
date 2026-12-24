import numpy as np
import math
from numba import njit
from . import CoLM_FrictionVelocity


@njit(cache=True, fastmath=True)
def _cal_z0_displa_core(lai, h, fc, vonkar):
    Cd = 0.2
    cd1 = 7.5
    psih = 0.193

    sqrtdragc = -vonkar / (math.log(0.01 / h) - psih)
    if sqrtdragc < 0.0031 ** 0.5:
        sqrtdragc = 0.0031 ** 0.5

    if sqrtdragc <= 0.3:
        fai = (sqrtdragc ** 2 - 0.003) / 0.3
        limit_val = fc * (1.0 - math.exp(-20.0))
        if fai > limit_val:
            fai = limit_val
    else:
        fai = 0.29

    lai0 = -math.log(1.0 - fai / fc) / 0.5
    temp1 = (2.0 * cd1 * fai) ** 0.5
    delta = -h * (fc * 1.1 * math.log(1.0 + (Cd * lai0 * fc) ** 0.25) +
                  (1.0 - fc) * (1.0 - (1.0 - math.exp(-temp1)) / temp1))

    fai = fc * (1.0 - math.exp(-0.5 * lai))
    sqrtdragc = min((0.003 + 0.3 * fai) ** 0.5, 0.3)
    temp1 = (2.0 * cd1 * fai) ** 0.5

    if lai > lai0:
        displa = delta + h * (fc * 1.1 * math.log(1.0 + (Cd * lai * fc) ** 0.25) +
                              (1.0 - fc) * (1.0 - (1.0 - math.exp(-temp1)) / temp1))
    else:
        displa = h * (fc * 1.1 * math.log(1.0 + (Cd * lai * fc) ** 0.25) +
                      (1.0 - fc) * (1.0 - (1.0 - math.exp(-temp1)) / temp1))

    if displa < 0.0:
        displa = 0.0
    z0 = (h - displa) * math.exp(-vonkar / sqrtdragc + psih)

    if z0 < 0.01:
        z0 = 0.01
        displa = 0.0

    return z0, displa


def cal_z0_displa(lai, h, fc, vonkar):
    return _cal_z0_displa_core(float(lai), float(h), float(fc), float(vonkar))


@njit(cache=True, fastmath=True)
def _udiff(z, utop, htop, hbot, z0mg, alpha):
    uexp = utop * math.exp(-alpha * (htop - z) / (htop - hbot))
    ulog = utop * math.log(z / z0mg) / math.log(htop / z0mg)
    return uexp - ulog


def udiff(z, utop, htop, hbot, z0mg, alpha):
    return _udiff(float(z), float(utop), float(htop), float(hbot), float(z0mg), float(alpha))


@njit(cache=True, fastmath=True)
def _fuint(utop, ztop, zbot, htop, hbot, z0mg, alpha, bee, fc):
    fulogint = utop / math.log(htop / z0mg) * (
        ztop * math.log(ztop / z0mg) - zbot * math.log(zbot / z0mg) + zbot - ztop
    )

    if _udiff((ztop + zbot) / 2.0, utop, htop, hbot, z0mg, alpha) <= 0.0:
        fuexpint = utop * (htop - hbot) / alpha * (
            math.exp(-alpha * (htop - ztop) / (htop - hbot)) -
            math.exp(-alpha * (htop - zbot) / (htop - hbot))
        )
        return bee * fc * fuexpint + (1.0 - bee * fc) * fulogint
    return fulogint


def fuint(utop, ztop, zbot, htop, hbot, z0mg, alpha, bee, fc):
    return _fuint(float(utop), float(ztop), float(zbot), float(htop), float(hbot),
                  float(z0mg), float(alpha), float(bee), float(fc))


@njit(cache=True, fastmath=True)
def _ufindroots(ztop, zbot, zmid, utop, htop, hbot, z0mg, alpha, roots, rootn):
    stack_top = np.empty(64)
    stack_bot = np.empty(64)
    stack_mid = np.empty(64)
    sp = 0
    stack_top[0] = ztop
    stack_bot[0] = zbot
    stack_mid[0] = zmid
    sp = 1

    while sp > 0:
        sp -= 1
        zt = stack_top[sp]
        zb = stack_bot[sp]
        zm = stack_mid[sp]

        # Upper half [zt, zm]
        udu = _udiff(zt, utop, htop, hbot, z0mg, alpha)
        udl = _udiff(zm, utop, htop, hbot, z0mg, alpha)
        if udu * udl == 0.0:
            if udl == 0.0 and rootn < 2:
                roots[rootn] = zm
                rootn += 1
        elif udu * udl < 0.0:
            if zt - zm < 0.01:
                if rootn < 2:
                    roots[rootn] = (zt + zm) / 2.0
                    rootn += 1
            else:
                if sp < 63:
                    stack_top[sp] = zt
                    stack_bot[sp] = zm
                    stack_mid[sp] = (zt + zm) / 2.0
                    sp += 1

        # Lower half [zm, zb]
        udu2 = _udiff(zm, utop, htop, hbot, z0mg, alpha)
        udl2 = _udiff(zb, utop, htop, hbot, z0mg, alpha)
        if udu2 * udl2 == 0.0:
            if udu2 == 0.0 and rootn < 2:
                roots[rootn] = zm
                rootn += 1
        elif udu2 * udl2 < 0.0:
            if zm - zb < 0.01:
                if rootn < 2:
                    roots[rootn] = (zm + zb) / 2.0
                    rootn += 1
            else:
                if sp < 63:
                    stack_top[sp] = zm
                    stack_bot[sp] = zb
                    stack_mid[sp] = (zm + zb) / 2.0
                    sp += 1

    return roots, rootn


def ufindroots(ztop, zbot, zmid, utop, htop, hbot, z0mg, alpha, roots=None, rootn=None):
    if roots is None:
        roots = np.zeros(2)
    if rootn is None:
        rootn = 0
    roots64 = np.ascontiguousarray(np.asarray(roots, dtype=np.float64))
    return _ufindroots(float(ztop), float(zbot), float(zmid), float(utop),
                       float(htop), float(hbot), float(z0mg), float(alpha),
                       roots64, int(rootn))


def ueffect(utop, htop, hbot, z0mg, alpha, bee, fc):
    # 置零/退化冠层 (htop<=hbot): 有效风速取极小值, 防 _fuint 内 (htop-hbot)
    # 除零及下游 1/cf 崩; 极小风速对应极大边界层阻力, 物理上即退化冠层。
    if not (htop > hbot):
        return 1.e-6
    roots = np.zeros(2)
    rootn = 0
    roots, rootn = _ufindroots(float(htop), float(hbot), (float(htop) + float(hbot)) / 2.0,
                               float(utop), float(htop), float(hbot),
                               float(z0mg), float(alpha), roots, rootn)
    uint = 0.0
    if rootn == 0:
        uint += _fuint(utop, htop, hbot, htop, hbot, z0mg, alpha, bee, fc)
    elif rootn == 1:
        uint += _fuint(utop, htop, roots[0], htop, hbot, z0mg, alpha, bee, fc)
        uint += _fuint(utop, roots[0], hbot, htop, hbot, z0mg, alpha, bee, fc)
    elif rootn == 2:
        uint += _fuint(utop, htop, roots[0], htop, hbot, z0mg, alpha, bee, fc)
        uint += _fuint(utop, roots[0], roots[1], htop, hbot, z0mg, alpha, bee, fc)
        uint += _fuint(utop, roots[1], hbot, htop, hbot, z0mg, alpha, bee, fc)

    return uint / (htop - hbot)


def fkint(const_physical, ktop, ztop, zbot, htop, hbot, z0h, obu, ustar, fac, alpha, bee, fc):
    # 置零/退化冠层 (htop<=hbot、ktop<=0 或 ztop<=zbot): 积分导度为 0,
    # 防下方 htop/ktop 除零及 log(0)=nan 传导。
    if not (ktop > 0.0) or not (htop > hbot) or not (ztop > zbot):
        return 0.0
    fkcobint = fac * htop / ktop * (np.log(ztop) - np.log(zbot)) + \
               (1.0 - fac) * CoLM_FrictionVelocity.kintmoninobuk(0.0, z0h, obu, ustar, ztop, zbot)

    if kdiff(const_physical, (ztop + zbot) / 2.0, ktop, htop, hbot, obu, ustar, fac, alpha) <= 0:
        if alpha > 0:
            fkexpint = -(htop - hbot) / alpha / ktop * (
                np.exp(alpha * (htop - ztop) / (htop - hbot)) -
                np.exp(alpha * (htop - zbot) / (htop - hbot))
            )
        else:
            fkexpint = (ztop - zbot) / ktop
        return bee * fc * fkexpint + (1.0 - bee * fc) * fkcobint
    return fkcobint


def kdiff(const_physical, z, ktop, htop, hbot, obu, ustar, fac, alpha):
    # 置零/退化冠层 (htop<=hbot): 无指数衰减差, 返回 0 (kfindroots 对 0 有专门分支)。
    if not (htop > hbot):
        return 0.0
    kexp = ktop * np.exp(-alpha * (htop - z) / (htop - hbot))
    klin = ktop * z / htop
    km = CoLM_FrictionVelocity.kmoninobuk(0.0, obu, ustar, z)
    if klin <= 0.0 or km <= 0.0:
        kcob = 0.0        # z<=0 (klin=0) 或 z<=displa (km=0) 时 kcob 极限为 0
    else:
        kcob = 1.0 / (fac / klin + (1.0 - fac) / km)
    return kexp - kcob


def kfindroots(const_physical, ztop, zbot, zmid, ktop, htop, hbot, obu, ustar, fac, alpha,
               roots=None, rootn=None):
    if roots is None:
        roots = np.zeros(2)
    if rootn is None:
        rootn = 0

    stack = [(ztop, zbot, zmid)]
    while stack:
        zt, zb, zm = stack.pop()
        kdu = kdiff(const_physical, zt, ktop, htop, hbot, obu, ustar, fac, alpha)
        kdl = kdiff(const_physical, zm, ktop, htop, hbot, obu, ustar, fac, alpha)
        if kdu * kdl == 0:
            if kdl == 0 and rootn < 2:
                roots[rootn] = zm
                rootn += 1
        elif kdu * kdl < 0:
            if zt - zm < 0.01:
                if rootn < 2:
                    roots[rootn] = (zt + zm) / 2.0
                    rootn += 1
            else:
                stack.append((zt, zm, (zt + zm) / 2.0))

        kdu2 = kdiff(const_physical, zm, ktop, htop, hbot, obu, ustar, fac, alpha)
        kdl2 = kdiff(const_physical, zb, ktop, htop, hbot, obu, ustar, fac, alpha)
        if kdu2 * kdl2 == 0:
            if kdu2 == 0 and rootn < 2:
                roots[rootn] = zm
                rootn += 1
        elif kdu2 * kdl2 < 0:
            if zm - zb < 0.01:
                if rootn < 2:
                    roots[rootn] = (zm + zb) / 2.0
                    rootn += 1
            else:
                stack.append((zm, zb, (zm + zb) / 2.0))

    return roots, rootn


def frd(const_physical, ktop, htop, hbot, ztop, zbot, displah, z0h, obu, ustar, z0mg, alpha, bee, fc):
    com1 = 0.4
    com2 = 0.08
    roots = np.zeros(2)
    kint = 0.0
    fac = 1.0 / (1.0 + np.exp(-(displah - com1) / com2))
    rootn = 0
    roots, rootn = kfindroots(const_physical, ztop, zbot, (ztop + zbot) / 2.0,
                              ktop, htop, hbot, obu, ustar, fac, alpha, roots, rootn)

    if rootn == 0:
        kint += fkint(const_physical, ktop, ztop, zbot, htop, hbot, z0h, obu, ustar, fac, alpha, bee, fc)
    elif rootn == 1:
        kint += fkint(const_physical, ktop, ztop, roots[0], htop, hbot, z0h, obu, ustar, fac, alpha, bee, fc)
        kint += fkint(const_physical, ktop, roots[0], zbot, htop, hbot, z0h, obu, ustar, fac, alpha, bee, fc)
    elif rootn == 2:
        kint += fkint(const_physical, ktop, ztop, roots[0], htop, hbot, z0h, obu, ustar, fac, alpha, bee, fc)
        kint += fkint(const_physical, ktop, roots[0], roots[1], htop, hbot, z0h, obu, ustar, fac, alpha, bee, fc)
        kint += fkint(const_physical, ktop, roots[1], zbot, htop, hbot, z0h, obu, ustar, fac, alpha, bee, fc)
    return kint
