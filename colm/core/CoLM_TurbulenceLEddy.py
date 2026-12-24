import numpy as np
import math
from numba import njit
from ..utils import global_cache

_VONKAR = 0.4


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
def _fm_leddy_branch(zldis, z0m, obu, zeta, zetam2, Bm2):
    if zeta < zetam2:
        return (math.log(zetam2 * obu / z0m) - psi(1, zetam2) + psi(1, z0m / obu)
                - 2.0 * Bm2 * ((-zeta) ** (-0.5) - (-zetam2) ** (-0.5)))
    elif zeta < 0.0:
        return math.log(zldis / z0m) - psi(1, zeta) + psi(1, z0m / obu)
    elif zeta <= 1.0:
        return math.log(zldis / z0m) + 5.0 * zeta - 5.0 * z0m / obu
    else:
        return math.log(obu / z0m) + 5.0 - 5.0 * z0m / obu + (5.0 * math.log(zeta) + zeta - 1.0)


@njit(cache=True, fastmath=True)
def _fh_branch(zldis, z0, obu, zeta, zetat):
    if zeta < -zetat:
        return (math.log(-zetat * obu / z0) - psi(2, -zetat) + psi(2, z0 / obu)
                + 0.8 * (zetat ** (-0.333) - (-zeta) ** (-0.333)))
    elif zeta < 0.0:
        return math.log(zldis / z0) - psi(2, zeta) + psi(2, z0 / obu)
    elif zeta <= 1.0:
        return math.log(zldis / z0) + 5.0 * zeta - 5.0 * z0 / obu
    else:
        return math.log(obu / z0) + 5.0 - 5.0 * z0 / obu + (5.0 * math.log(zeta) + zeta - 1.0)


@njit(cache=True, fastmath=True)
def _leddy_params(hu, obu, hpbl):
    zetazi = max(5.0 * hu, hpbl) / obu
    if zetazi >= 0.0:
        zetazi = min(200.0, max(zetazi, 1.e-5))
    else:
        zetazi = max(-1.e4, min(zetazi, -1.e-5))
    Bm = 0.0047 * (-zetazi) + 0.1854
    zetam = 0.5 * Bm ** 4 * (-16.0 - math.sqrt(256.0 + 4.0 / Bm ** 4))
    Bm2 = max(Bm, 0.2722)
    zetam2 = min(zetam, -0.13)
    return Bm2, zetam2


@njit(cache=True, fastmath=True)
def _moninobuk_leddy_core(hu, ht, hq, displa, z0m, z0h, z0q, obu, um, hpbl):
    zetat = 0.465
    Bm2, zetam2 = _leddy_params(hu, obu, hpbl)

    zldis = hu - displa
    zeta = zldis / obu
    fm = _fm_leddy_branch(zldis, z0m, obu, zeta, zetam2, Bm2)
    ustar = _VONKAR * um / fm

    zldis = 10.0 + z0m
    zeta = zldis / obu
    fm10m = _fm_leddy_branch(zldis, z0m, obu, zeta, zetam2, Bm2)

    zldis = ht - displa
    zeta = zldis / obu
    fh = _fh_branch(zldis, z0h, obu, zeta, zetat)

    zldis = 2.0 + z0h
    zeta = zldis / obu
    fh2m = _fh_branch(zldis, z0h, obu, zeta, zetat)

    zldis = hq - displa
    zeta = zldis / obu
    fq = _fh_branch(zldis, z0q, obu, zeta, zetat)

    zldis = 2.0 + z0h
    zeta = zldis / obu
    fq2m = _fh_branch(zldis, z0q, obu, zeta, zetat)

    return ustar, fh2m, fq2m, fm10m, fm, fh, fq


def moninobuk_leddy(hu, ht, hq, displa, z0m, z0h, z0q, obu, um, hpbl):
    return _moninobuk_leddy_core(float(hu), float(ht), float(hq), float(displa),
                                 float(z0m), float(z0h), float(z0q),
                                 float(obu), float(um), float(hpbl))


@njit(cache=True, fastmath=True)
def _moninobukm_leddy_core(hu, ht, hq, displa, z0m, z0h, z0q, obu, um,
                           displat, z0mt, hpbl, htop):
    zetat = 0.465
    Bm2, zetam2 = _leddy_params(hu, obu, hpbl)

    zldis = hu - displa
    zeta = zldis / obu
    fm = _fm_leddy_branch(zldis, z0m, obu, zeta, zetam2, Bm2)
    ustar = _VONKAR * um / fm

    zldis = ht - displa
    zeta = zldis / obu
    fmtop = _fm_leddy_branch(zldis, z0m, obu, zeta, zetam2, Bm2)
    fh = _fh_branch(zldis, z0h, obu, zeta, zetat)

    return ustar, fmtop, fh


def moninobukm_leddy(hu, ht, hq, displa, z0m, z0h, z0q, obu, um,
                     displat, z0mt, hpbl, htop):
    return _moninobukm_leddy_core(float(hu), float(ht), float(hq), float(displa),
                                  float(z0m), float(z0h), float(z0q),
                                  float(obu), float(um),
                                  float(displat), float(z0mt),
                                  float(hpbl), float(htop))
