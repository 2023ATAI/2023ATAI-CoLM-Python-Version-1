import numpy as np
import os
from .CoLM_RangeCheck import check_vector_data
from . import CoLM_TimeManager
from . import CoLM_NetCDFVectorBlk
from ..utils import global_cache

class Vars_PFTimeVariables(object):
    def __init__(self) -> None:
        pass

    def read_pftime_variables(self, landpft, file_restart):
        # Call the equivalent read functions
        self.tleaf_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'tleaf_p', landpft, self.tleaf_p, None)  #
        self.ldew_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ldew_p', landpft, self.ldew_p, None)  #
        self.ldew_rain_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ldew_rain_p', landpft, self.ldew_rain_p, None)  # depth of rain on foliage [mm]
        self.ldew_snow_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ldew_snow_p', landpft, self.ldew_snow_p, None)  # depth of snow on foliage [mm]
        self.sigf_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'sigf_p', landpft, self.sigf_p, None)  #
        self.tlai_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'tlai_p', landpft, self.tlai_p, None)  #
        self.lai_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'lai_p', landpft, self.lai_p, None)  #
        self.tsai_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'tsai_p', landpft, self.tsai_p, None)  #
        self.sai_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'sai_p', landpft, self.sai_p, None)  #
        self.ssun_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ssun_p', 2, 2, landpft, self.ssun_p, None)  #
        self.ssha_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ssha_p', 2, 2, landpft, self.ssha_p, None)  #
        self.thermk_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'thermk_p', landpft, self.thermk_p, None)  #
        self.fshade_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'fshade_p', landpft, self.fshade_p, None)  #
        self.extkb_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'extkb_p', landpft, self.extkb_p, None)  #
        self.extkd_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'extkd_p', landpft, self.extkd_p, None)  #
        self.tref_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'tref_p', landpft, self.tref_p, None)  #
        self.qref_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'qref_p', landpft, self.qref_p, None)  #
        self.rst_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'rst_p', landpft, self.rst_p, None)  #
        self.z0m_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'z0m_p', landpft, self.z0m_p, None)  #
        if global_cache.nl_colm_default['DEF_USE_PLANTHYDRAULICS']:
            self.vegwp_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'vegwp_p', global_cache.var_global.nvegwcs, landpft, self.vegwp_p, None)  #
            self.gs0sun_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'gs0sun_p', landpft, self.gs0sun_p, None)  #
            self.gs0sha_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'gs0sha_p', landpft, self.gs0sha_p, None)  #

        if global_cache.nl_colm_default['DEF_USE_OZONESTRESS']:
            self.lai_old_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'lai_old_p', landpft, self.lai_old_p, defval=0.0)
            self.o3uptakesun_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'o3uptakesun_p', landpft, self.o3uptakesun_p, defval=0.0)
            self.o3uptakesha_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'o3uptakesha_p', landpft, self.o3uptakesha_p, defval=0.0)

        if global_cache.nl_colm_default['DEF_USE_IRRIGATION']:
            self.irrig_method_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'irrig_method_p', landpft, self.irrig_method_p, defval=1)

def convert_to_three_digits(number):
    return f"{number:03d}"

def convert_to_five_digits(number):
    return f"{number:05d}"

class Vars_TimeVariables(object):
    def __init__(self) -> None:
        if (global_cache.landpatch.numpatch > 0):
            self.z_sno = np.full((-global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.dz_sno = np.full((-global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.t_soisno = np.full((global_cache.var_global.nl_soil - global_cache.var_global.maxsnl, global_cache.landpatch.numpatch),
                                    global_cache.var_global.spval, dtype = np.float64)
            self.wliq_soisno = np.full((global_cache.var_global.nl_soil - global_cache.var_global.maxsnl, global_cache.landpatch.numpatch),
                                       global_cache.var_global.spval, dtype = np.float64)
            # var_data = np.array([f"{val:.16f}" for val in self.wliq_soisno.flat], dtype=object)
            # self.wliq_soisno = var_data.reshape(self.wliq_soisno.shape)
            self.wice_soisno = np.full((global_cache.var_global.nl_soil - global_cache.var_global.maxsnl, global_cache.landpatch.numpatch),
                                       global_cache.var_global.spval, dtype = np.float64)
            self.smp = np.full((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.hk = np.full((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.h2osoi = np.full((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.rootr = np.full((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.rootflux = np.full((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            # !Plant Hydraulic variables
            self.vegwp = np.full((global_cache.var_global.nvegwcs, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.gs0sun = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.gs0sha = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            # !END plant hydraulic variables
            # !Ozone Stress variables
            self.o3coefv_sun = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.o3coefv_sha = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.o3coefg_sun = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.o3coefg_sha = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.lai_old = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.o3uptakesun = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.o3uptakesha = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            # !End ozone stress variables

            self.rstfacsun_out = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.rstfacsha_out = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.gssun_out = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.gssha_out = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.assimsun_out = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.assimsha_out = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.etrsun_out = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.etrsha_out = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)

            self.t_grnd = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.tleaf = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.ldew = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.ldew_rain = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.ldew_snow = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.sag = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.scv = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.snowdp = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.fveg = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.fsno = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.sigf = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.green = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.tlai = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.lai = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.laisun = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.laisha = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.tsai = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.sai = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.coszen = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.alb = np.full((2, 2, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.ssun = np.full((2, 2, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.ssha = np.full((2, 2, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.ssoi = np.full((2, 2, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.ssno = np.full((2, 2, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.thermk = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.extkb = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.extkd = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.zwt = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.wa = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.wetwat = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.wat = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.wdsrf = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.rss = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.t_lake = np.full((global_cache.var_global.nl_lake, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.lake_icefrac = np.full((global_cache.var_global.nl_lake, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.savedtke1 = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)

            self.snw_rds = np.full((- global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.mss_bcpho = np.full((- global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.mss_bcphi = np.full((- global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.mss_ocpho = np.full((- global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.mss_ocphi = np.full((- global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.mss_dst1 = np.full((- global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.mss_dst2 = np.full((- global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.mss_dst3 = np.full((- global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.mss_dst4 = np.full((- global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.ssno_lyr = np.full((2, 2, 1 - global_cache.var_global.maxsnl, global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            # print(self.ssno_lyr.shape,'*-*-*-*-*-*-*-')
            self.trad = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.tref = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.qref = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.rst = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.emis = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.z0m = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.displa = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.zol = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.rib = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.ustar = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.qstar = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.tstar = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.fm = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.fh = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.fq = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)

            self.irrig_rate = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.deficit_irrig = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.sum_irrig = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.sum_irrig_count = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.n_irrig_steps_left = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.tairday = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.usday = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.vsday = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.pairday = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.rnetday = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.fgrndday = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.potential_evapotranspiration = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)

            self.irrig_method_corn = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.irrig_method_swheat = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.irrig_method_wwheat = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.irrig_method_soybean = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.irrig_method_cotton = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.irrig_method_rice1 = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.irrig_method_rice2 = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)
            self.irrig_method_sugarcane = np.full((global_cache.landpatch.numpatch), global_cache.var_global.spval, dtype = np.float64)

        if global_cache.nl_colm_default['LULC_IGBP_PFT'] or global_cache.nl_colm_default['LULC_IGBP_PC']:
            pass
        if global_cache.nl_colm_default['BGC']:
            pass
        if global_cache.nl_colm_default['LATERAL_FLOW']:
            pass
        if global_cache.nl_colm_default['URBAN_MODEL']:
            pass

    def check_TimeVariables(self):
        check_vector_data('t_grnd      [K]    ', self.t_grnd)
        check_vector_data('tleaf       [K]    ', self.tleaf)
        check_vector_data('ldew        [mm]   ', self.ldew)
        check_vector_data('ldew_rain   [mm]   ', self.ldew_rain)
        check_vector_data('ldew_snow   [mm]   ', self.ldew_snow)
        check_vector_data('sag         [-]    ', self.sag)
        check_vector_data('scv         [mm]   ', self.scv)
        check_vector_data('snowdp      [m]    ', self.snowdp)
        check_vector_data('fveg        [-]    ', self.fveg)
        check_vector_data('fsno        [-]    ', self.fsno)
        check_vector_data('sigf        [-]    ', self.sigf)
        check_vector_data('green       [-]    ', self.green)
        check_vector_data('lai         [-]    ', self.lai)
        check_vector_data('tlai        [-]    ', self.tlai)
        check_vector_data('sai         [-]    ', self.sai)
        check_vector_data('tsai        [-]    ', self.tsai)
        check_vector_data('coszen      [-]    ', self.coszen)
        check_vector_data('alb         [-]    ', self.alb)
        check_vector_data('ssun        [-]    ', self.ssun)
        check_vector_data('ssha        [-]    ', self.ssha)
        check_vector_data('ssoi        [-]    ', self.ssoi)
        check_vector_data('ssno        [-]    ', self.ssno)
        check_vector_data('thermk      [-]    ', self.thermk)
        check_vector_data('extkb       [-]    ', self.extkb)
        check_vector_data('extkd       [-]    ', self.extkd)
        check_vector_data('zwt         [m]    ', self.zwt)
        check_vector_data('wa          [mm]   ', self.wa)
        check_vector_data('wetwat      [mm]   ', self.wetwat)
        check_vector_data('wdsrf       [mm]   ', self.wdsrf)
        check_vector_data('rss         [s/m]  ', self.rss)
        check_vector_data('t_lake      [K]    ', self.t_lake)
        check_vector_data('lake_icefrc [-]    ', self.lake_icefrac)
        check_vector_data('savedtke1   [W/m K]', self.savedtke1)
        check_vector_data('z_sno       [m]    ', self.z_sno)
        check_vector_data('dz_sno      [m]    ', self.dz_sno)
        check_vector_data('t_soisno    [K]    ', self.t_soisno)
        check_vector_data('wliq_soisno [kg/m2]', self.wliq_soisno)
        check_vector_data('wice_soisno [kg/m2]', self.wice_soisno)
        check_vector_data('smp         [mm]   ', self.smp)
        check_vector_data('hk          [mm/s] ', self.hk)
        if global_cache.nl_colm_default['DEF_USE_PLANTHYDRAULICS']:
            check_vector_data('vegwp       [m]    ', self.vegwp)
            check_vector_data('gs0sun      []     ', self.gs0sun)
            check_vector_data('gs0sha      []     ', self.gs0sha)
        if global_cache.nl_colm_default['DEF_USE_OZONESTRESS']:
            check_vector_data('o3coefv_sun        ', self.o3coefv_sun)
            check_vector_data('o3coefv_sha        ', self.o3coefv_sha)
            check_vector_data('o3coefg_sun        ', self.o3coefg_sun)
            check_vector_data('o3coefg_sha        ', self.o3coefg_sha)
            check_vector_data('lai_old            ', self.lai_old)
            check_vector_data('o3uptakesun        ', self.o3uptakesun)
            check_vector_data('o3uptakesha        ', self.o3uptakesha)
        if global_cache.nl_colm_default['DEF_USE_SNICAR']:
            check_vector_data('snw_rds     [m-6]  ', self.snw_rds)
            check_vector_data('mss_bcpho   [Kg]   ', self.mss_bcpho)
            check_vector_data('mss_bcphi   [Kg]   ', self.mss_bcphi)
            check_vector_data('mss_ocpho   [Kg]   ', self.mss_ocpho)
            check_vector_data('mss_ocphi   [Kg]   ', self.mss_ocphi)
            check_vector_data('mss_dst1    [Kg]   ', self.mss_dst1)
            check_vector_data('mss_dst2    [Kg]   ', self.mss_dst2)
            check_vector_data('mss_dst3    [Kg]   ', self.mss_dst3)
            check_vector_data('mss_dst4    [Kg]   ', self.mss_dst4)
            check_vector_data('ssno_lyr    [-]    ', self.ssno_lyr)
        if global_cache.nl_colm_default['DEF_USE_IRRIGATION']:
            check_vector_data('irrig_rate            ', self.irrig_rate)
            check_vector_data('deficit_irrig         ', self.deficit_irrig)
            check_vector_data('sum_irrig             ', self.sum_irrig)
            check_vector_data('sum_irrig_count       ', self.sum_irrig_count)
            check_vector_data('n_irrig_steps_left    ', self.n_irrig_steps_left)
            check_vector_data('tairday               ', self.tairday)
            check_vector_data('usday                 ', self.usday)
            check_vector_data('vsday                 ', self.vsday)
            check_vector_data('pairday               ', self.pairday)
            check_vector_data('rnetday               ', self.rnetday)
            check_vector_data('fgrndday              ', self.fgrndday)
            check_vector_data('potential_evapotranspiration', self.potential_evapotranspiration)
            check_vector_data('irrig_method_corn     ', self.irrig_method_corn)
            check_vector_data('irrig_method_swheat   ', self.irrig_method_swheat)
            check_vector_data('irrig_method_wwheat   ', self.irrig_method_wwheat)
            check_vector_data('irrig_method_soybean  ', self.irrig_method_soybean)
            check_vector_data('irrig_method_cotton   ', self.irrig_method_cotton)
            check_vector_data('irrig_method_rice1    ', self.irrig_method_rice1)
            check_vector_data('irrig_method_rice2    ', self.irrig_method_rice2)
            check_vector_data('irrig_method_sugarcane', self.irrig_method_sugarcane)
        if global_cache.nl_colm_default['LULC_IGBP_PFT'] or global_cache.nl_colm_default['LULC_IGBP_PC']:
            pass
        if global_cache.nl_colm_default['BGC']:
            pass
        if global_cache.nl_colm_default['USEMPI']:
            pass

    def WRITE_TimeVariables(self, idate, lc_year, site, dir_restart):
        compress = global_cache.nl_colm_default['DEF_REST_CompressLevel']

        cyear = lc_year
        cdate = str(idate.year) + '-' + str(idate.day) + '-' + str(idate.sec)

        if not os.path.exists(dir_restart + '/' + cdate):
            os.makedirs(dir_restart + '/' + cdate)

        file_restart = os.path.join(dir_restart, cdate, site + '_restart_' + cdate + '_lc' + str(cyear) + '.nc')
        global_cache.logger.info(file_restart)

        CoLM_NetCDFVectorBlk.ncio_create_file_vector(file_restart, global_cache.landpatch.landpatch)

        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, global_cache.landpatch.landpatch, 'patch')

        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, global_cache.landpatch.landpatch, 'snow', -global_cache.var_global.maxsnl)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, global_cache.landpatch.landpatch, 'snowp1',-global_cache.var_global.maxsnl + 1)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, global_cache.landpatch.landpatch, 'soilsnow', global_cache.var_global.nl_soil - global_cache.var_global.maxsnl)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, global_cache.landpatch.landpatch, 'soil', global_cache.var_global.nl_soil)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, global_cache.landpatch.landpatch, 'lake', global_cache.var_global.nl_lake)

        if global_cache.nl_colm_default['DEF_USE_PLANTHYDRAULICS']:
            CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, global_cache.landpatch.landpatch, 'vegnodes', global_cache.mpi, global_cache.gblock, global_cache.nl_colm_default['USEMPI'], global_cache.var_global.nvegwcs)

        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, global_cache.landpatch.landpatch, 'band', 2)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, global_cache.landpatch.landpatch, 'rtyp', 2)

        # ! Time-varying state variables which reaquired by restart run
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'z_sno', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.z_sno,  compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'dz_sno', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.dz_sno,  compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 't_soisno', 'soilsnow', global_cache.var_global.nl_soil - global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.t_soisno, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'wliq_soisno', 'soilsnow', global_cache.var_global.nl_soil - global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.wliq_soisno, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'wice_soisno', 'soilsnow', global_cache.var_global.nl_soil - global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.wice_soisno, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'smp', 'soil', global_cache.var_global.nl_soil, 'patch', global_cache.landpatch.landpatch, self.smp,  compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'hk', 'soil', global_cache.var_global.nl_soil, 'patch', global_cache.landpatch.landpatch, self.hk,  compress)
        if global_cache.nl_colm_default['DEF_USE_PLANTHYDRAULICS']:
            CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'vegwp', 'vegnodes', global_cache.var_global.nvegwcs,'patch', global_cache.landpatch.landpatch, self.vegwp, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'gs0sun', 'patch', global_cache.landpatch.landpatch, self.gs0sun, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'gs0sha', 'patch', global_cache.landpatch.landpatch, self.gs0sha, compress)
        if global_cache.nl_colm_default['DEF_USE_OZONESTRESS']:
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'lai_old', 'patch', global_cache.landpatch.landpatch,
                                                   self.lai_old, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'o3uptakesun', 'patch', global_cache.landpatch.landpatch,
                                                   self.o3uptakesun, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'o3uptakesha', 'patch', global_cache.landpatch.landpatch,
                                                   self.o3uptakesha, compress)

        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 't_grnd', 'patch', global_cache.landpatch.landpatch, self.t_grnd, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'tleaf', 'patch', global_cache.landpatch.landpatch, self.tleaf, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'ldew', 'patch', global_cache.landpatch.landpatch, self.ldew, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'ldew_rain', 'patch', global_cache.landpatch.landpatch, self.ldew_rain,  compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'ldew_snow', 'patch', global_cache.landpatch.landpatch, self.ldew_snow,  compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'sag', 'patch', global_cache.landpatch.landpatch, self.sag, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'scv', 'patch', global_cache.landpatch.landpatch, self.scv, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'snowdp', 'patch', global_cache.landpatch.landpatch, self.snowdp, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'fveg', 'patch', global_cache.landpatch.landpatch, self.fveg, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'fsno', 'patch', global_cache.landpatch.landpatch, self.fsno, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'sigf', 'patch', global_cache.landpatch.landpatch, self.sigf, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'green', 'patch', global_cache.landpatch.landpatch, self.green, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'lai', 'patch', global_cache.landpatch.landpatch, self.lai, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'tlai', 'patch', global_cache.landpatch.landpatch, self.tlai, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'sai', 'patch', global_cache.landpatch.landpatch, self.sai, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'tsai', 'patch', global_cache.landpatch.landpatch, self.tsai, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'coszen', 'patch', global_cache.landpatch.landpatch, self.coszen, compress)

        CoLM_NetCDFVectorBlk.ncio_write_vector12(file_restart, 'alb', 'band', 2, 'rtyp', 2, 'patch', global_cache.landpatch.landpatch, self.alb,  compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector12(file_restart, 'ssun', 'band', 2, 'rtyp', 2, 'patch', global_cache.landpatch.landpatch, self.ssun,  compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector12(file_restart, 'ssha', 'band', 2, 'rtyp', 2, 'patch', global_cache.landpatch.landpatch, self.ssha,  compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector12(file_restart, 'ssoi', 'band', 2, 'rtyp', 2, 'patch', global_cache.landpatch.landpatch, self.ssoi,  compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector12(file_restart, 'ssno', 'band', 2, 'rtyp', 2, 'patch', global_cache.landpatch.landpatch, self.ssno,  compress)

        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'thermk', 'patch', global_cache.landpatch.landpatch, self.thermk, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'extkb', 'patch', global_cache.landpatch.landpatch, self.extkb, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'extkd', 'patch', global_cache.landpatch.landpatch, self.extkd, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'zwt', 'patch', global_cache.landpatch.landpatch, self.zwt, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'wa', 'patch', global_cache.landpatch.landpatch, self.wa, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'wetwat', 'patch', global_cache.landpatch.landpatch, self.wetwat, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'wdsrf', 'patch', global_cache.landpatch.landpatch, self.wdsrf, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'rss', 'patch', global_cache.landpatch.landpatch, self.rss, compress)

        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 't_lake', 'lake', global_cache.var_global.nl_lake, 'patch', global_cache.landpatch.landpatch, self.t_lake,  compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'lake_icefrc', 'lake', global_cache.var_global.nl_lake, 'patch', global_cache.landpatch.landpatch, self.lake_icefrac, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'savedtke1', 'patch', global_cache.landpatch.landpatch, self.savedtke1,  compress)

        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'snw_rds', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.snw_rds, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'mss_bcpho', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.mss_bcpho, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'mss_bcphi', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.mss_bcphi, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'mss_ocpho', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.mss_ocpho, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'mss_ocphi', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.mss_ocphi, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'mss_dst1', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.mss_dst1, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'mss_dst2', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.mss_dst2, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'mss_dst3', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.mss_dst3, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'mss_dst4', 'snow', -global_cache.var_global.maxsnl, 'patch', global_cache.landpatch.landpatch, self.mss_dst4, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector14(file_restart, 'ssno_lyr', 'band', 2, 'rtyp', 2, 'snowp1', -global_cache.var_global.maxsnl + 1, 'patch', global_cache.landpatch.landpatch, self.ssno_lyr,  compress)

        # ! Additional va_vectorriables required by reginal model (such as WRF ) RSM)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'trad', 'patch', global_cache.landpatch.landpatch, self.trad, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'tref', 'patch', global_cache.landpatch.landpatch, self.tref, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'qref', 'patch', global_cache.landpatch.landpatch, self.qref, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'rst', 'patch', global_cache.landpatch.landpatch, self.rst, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'emis', 'patch', global_cache.landpatch.landpatch, self.emis, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'z0m', 'patch', global_cache.landpatch.landpatch, self.z0m, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'zol', 'patch', global_cache.landpatch.landpatch, self.zol, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'rib', 'patch', global_cache.landpatch.landpatch, self.rib, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'ustar', 'patch', global_cache.landpatch.landpatch, self.ustar, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'qstar', 'patch', global_cache.landpatch.landpatch, self.qstar, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'tstar', 'patch', global_cache.landpatch.landpatch, self.tstar, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'fm', 'patch', global_cache.landpatch.landpatch, self.fm, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'fh', 'patch', global_cache.landpatch.landpatch, self.fh, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'fq', 'patch', global_cache.landpatch.landpatch, self.fq, compress)

        if global_cache.nl_colm_default['DEF_USE_IRRIGATION']:
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'irrig_rate', 'patch', global_cache.landpatch.landpatch, self.irrig_rate, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'deficit_irrig', 'patch', global_cache.landpatch.landpatch, self.deficit_irrig, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'sum_irrig', 'patch', global_cache.landpatch.landpatch, self.sum_irrig, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'sum_irrig_count', 'patch', global_cache.landpatch.landpatch, self.sum_irrig_count, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'n_irrig_steps_left', 'patch', global_cache.landpatch.landpatch, self.n_irrig_steps_left, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'tairday', 'patch', global_cache.landpatch.landpatch, self.tairday, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'usday', 'patch', global_cache.landpatch.landpatch, self.usday, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'vsday', 'patch', global_cache.landpatch.landpatch, self.vsday, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'pairday', 'patch', global_cache.landpatch.landpatch, self.pairday, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'rnetday', 'patch', global_cache.landpatch.landpatch, self.rnetday, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'fgrndday', 'patch', global_cache.landpatch.landpatch, self.fgrndday, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'potential_evapotranspiration', 'patch', global_cache.landpatch.landpatch, self.potential_evapotranspiration, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'irrig_method_corn', 'patch', global_cache.landpatch.landpatch, self.irrig_method_corn, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'irrig_method_swheat', 'patch', global_cache.landpatch.landpatch, self.irrig_method_swheat, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'irrig_method_wwheat', 'patch', global_cache.landpatch.landpatch, self.irrig_method_wwheat, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'irrig_method_soybean', 'patch', global_cache.landpatch.landpatch, self.irrig_method_soybean, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'irrig_method_cotton', 'patch', global_cache.landpatch.landpatch, self.irrig_method_cotton, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'irrig_method_rice1', 'patch', global_cache.landpatch.landpatch, self.irrig_method_rice1, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'irrig_method_rice2', 'patch', global_cache.landpatch.landpatch, self.irrig_method_rice2, compress)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'irrig_method_sugarcane', 'patch', global_cache.landpatch.landpatch, self.irrig_method_sugarcane, compress)

        if global_cache.nl_colm_default['LULC_IGBP_PFT'] or global_cache.nl_colm_default['LULC_IGBP_PC']:
            pass
        if global_cache.nl_colm_default['BGC']:
            pass
        if global_cache.nl_colm_default['CatchLateralFlow']:
            pass


    def deallocate_TimeVariables(self):
        # --------------------------------------------------
        # Deallocates memory for CoLM 1d[numpatch] variables
        # --------------------------------------------------
        if global_cache.landpatch.numpatch > 0:
            del self.z_sno
            del self.dz_sno
            del self.t_soisno
            del self.wliq_soisno
            del self.wice_soisno
            del self.smp
            del self.hk
            del self.h2osoi
            del self.rootr
            del self.rootflux

            # Plant Hydraulic variables
            del self.vegwp
            del self.gs0sun
            del self.gs0sha
            # END plant hydraulic variables
            # Ozone stress variables
            del self.o3coefv_sun  # Ozone stress factor for photosynthesis on sunlit leaf
            del self.o3coefv_sha  # Ozone stress factor for photosynthesis on shaded leaf
            del self.o3coefg_sun  # Ozone stress factor for stomata on sunlit leaf
            del self.o3coefg_sha  # Ozone stress factor for stomata on shaded leaf
            del self.lai_old  # lai in last time step
            del self.o3uptakesun  # Ozone does, sunlit leaf(mmol O3 / m ^ 2
            del self.o3uptakesha  # Ozone does, shaded leaf(mmol O3 / m ^ 2
            # END Ozone stress variables
            del self.rstfacsun_out
            del self.rstfacsha_out
            del self.gssun_out
            del self.gssha_out
            del self.assimsun_out
            del self.assimsha_out
            del self.etrsun_out
            del self.etrsha_out

            del self.t_grnd
            del self.tleaf
            del self.ldew
            del self.ldew_rain
            del self.ldew_snow
            del self.sag
            del self.scv
            del self.snowdp
            del self.fveg
            del self.fsno
            del self.sigf
            del self.green
            del self.tlai
            del self.lai
            del self.laisun
            del self.laisha
            del self.tsai
            del self.sai
            del self.coszen
            del self.alb
            del self.ssun
            del self.ssha
            del self.ssoi
            del self.ssno
            del self.thermk
            del self.extkb
            del self.extkd
            del self.zwt
            del self.wa
            del self.wetwat
            del self.wat
            del self.wdsrf
            del self.rss

            del self.t_lake  # new lake scheme

            del self.lake_icefrac  # newlake scheme
            del self.savedtke1  # newlake scheme

            del self.snw_rds
            del self.mss_bcpho
            del self.mss_bcphi
            del self.mss_ocpho
            del self.mss_ocphi
            del self.mss_dst1
            del self.mss_dst2
            del self.mss_dst3
            del self.mss_dst4
            del self.ssno_lyr

            del self.trad
            del self.tref
            del self.qref
            del self.rst
            del self.emis
            del self.z0m
            del self.displa
            del self.zol
            del self.rib
            del self.ustar
            del self.qstar
            del self.tstar
            del self.fm
            del self.fh
            del self.fq

            del self.irrig_rate
            del self.deficit_irrig
            del self.sum_irrig
            del self.sum_irrig_count
            del self.n_irrig_steps_left

            del self.tairday
            del self.usday
            del self.vsday
            del self.pairday
            del self.rnetday
            del self.fgrndday
            del self.potential_evapotranspiration

            del self.irrig_method_corn
            del self.irrig_method_swheat
            del self.irrig_method_wwheat
            del self.irrig_method_soybean
            del self.irrig_method_cotton
            del self.irrig_method_rice1
            del self.irrig_method_rice2
            del self.irrig_method_sugarcane

    def read_time_variables(self, idate, lc_year, site, dir_restart):
        # Initialize
        print('Loading Time Variables ...')

        # Land cover type year
        cyear = lc_year
        cdate = str(idate.year) + '-' + convert_to_three_digits(idate.day) + '-' + convert_to_five_digits(idate.sec)
        file_restart = f"{dir_restart}/{cdate}/{site}_restart_{cdate}_lc{cyear}.nc"

        # Read time-varying state variables required by restart run
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'z_sno', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.z_sno, None)  # node depth [m]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'dz_sno', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.dz_sno, None)  # interface depth [m]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 't_soisno', global_cache.var_global.nl_soil - global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.t_soisno, None)  # soil temperature [K]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'wliq_soisno', global_cache.var_global.nl_soil - global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.wliq_soisno, None)  # liquid water in layers [kg/m2]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'wice_soisno', global_cache.var_global.nl_soil - global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.wice_soisno, None)  # ice lens in layers [kg/m2]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'smp', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.smp, None)  # soil matrix potential [mm]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'hk', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.hk, None)  # hydraulic conductivity [mm h2o/s]

        if global_cache.nl_colm_default['DEF_USE_PLANTHYDRAULICS']:
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'vegwp', global_cache.var_global.nvegwcs, global_cache.landpatch.landpatch, self.vegwp, None)  # vegetation water potential [mm]
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'gs0sun', global_cache.landpatch.landpatch, self.gs0sun, None)  # working copy of sunlit stomata conductance
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'gs0sha', global_cache.landpatch.landpatch, self.gs0sha, None)  # working copy of shalit stomata conductance

        if global_cache.nl_colm_default['DEF_USE_OZONESTRESS']:
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'lai_old', global_cache.landpatch.landpatch, self.lai_old, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'o3uptakesun', global_cache.landpatch.landpatch, self.o3uptakesun, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'o3uptakesha', global_cache.landpatch.landpatch, self.o3uptakesha, None)

        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 't_grnd', global_cache.landpatch.landpatch, self.t_grnd, None)  # ground surface temperature [K]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'tleaf', global_cache.landpatch.landpatch, self.tleaf, None)  # leaf temperature [K]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ldew', global_cache.landpatch.landpatch, self.ldew, None)  # depth of water on foliage [mm]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ldew_rain', global_cache.landpatch.landpatch, self.ldew_rain, None)  # depth of rain on foliage [mm]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ldew_snow', global_cache.landpatch.landpatch, self.ldew_snow, None)  # depth of snow on foliage [mm]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'sag', global_cache.landpatch.landpatch, self.sag, None)  # non dimensional snow age [-]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'scv', global_cache.landpatch.landpatch, self.scv, None)  # snow cover, water equivalent [mm]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'snowdp', global_cache.landpatch.landpatch, self.snowdp, None)  # snow depth [meter]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'fveg', global_cache.landpatch.landpatch, self.fveg, None)  # fraction of vegetation cover
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'fsno', global_cache.landpatch.landpatch, self.fsno, None)  # fraction of snow cover on ground
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'sigf', global_cache.landpatch.landpatch, self.sigf, None)  # fraction of veg cover, excluding snow-covered veg [-]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'green', global_cache.landpatch.landpatch, self.green, None)  # leaf greenness
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'lai', global_cache.landpatch.landpatch, self.lai, None)  # leaf area index
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'tlai', global_cache.landpatch.landpatch, self.tlai, None)  # leaf area index
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'sai', global_cache.landpatch.landpatch, self.sai, None)  # stem area index
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'tsai', global_cache.landpatch.landpatch, self.tsai, None)  # stem area index
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'coszen', global_cache.landpatch.landpatch, self.coszen, None)  # cosine of solar zenith angle
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'alb', 2, 2, global_cache.landpatch.landpatch, self.alb, None)  # averaged albedo [-]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ssun', 2, 2, global_cache.landpatch.landpatch, self.ssun, None)  # sunlit canopy absorption for solar radiation (0-1, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ssha', 2, 2, global_cache.landpatch.landpatch, self.ssha, None)  # shaded canopy absorption for solar radiation (0-1, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ssoi', 2, 2, global_cache.landpatch.landpatch, self.ssoi, None)  # soil absorption for solar radiation (0-1, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ssno', 2, 2, global_cache.landpatch.landpatch, self.ssno, None)  # snow absorption for solar radiation (0-1, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'thermk', global_cache.landpatch.landpatch, self.thermk, None)  # canopy gap fraction for tir radiation
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'extkb', global_cache.landpatch.landpatch, self.extkb, None)  # (k, g(mu, None)/mu, None) direct solar extinction coefficient
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'extkd', global_cache.landpatch.landpatch, self.extkd, None)  # diffuse and scattered diffuse PAR extinction coefficient
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'zwt', global_cache.landpatch.landpatch, self.zwt, None)  # the depth to water table [m]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'wa', global_cache.landpatch.landpatch, self.wa, None)  # water storage in aquifer [mm]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'wetwat', global_cache.landpatch.landpatch, self.wetwat, None)  # water storage in wetland [mm]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'wdsrf', global_cache.landpatch.landpatch, self.wdsrf, None)  # depth of surface water [mm]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'rss', global_cache.landpatch.landpatch, self.rss, None)  # soil surface resistance [s/m]

        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 't_lake', global_cache.var_global.nl_lake, global_cache.landpatch.landpatch, self.t_lake, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'lake_icefrc', global_cache.var_global.nl_lake, global_cache.landpatch.landpatch, self.lake_icefrac, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'savedtke1', global_cache.landpatch.landpatch, self.savedtke1, None)  #

        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'snw_rds', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.snw_rds, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'mss_bcpho', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.mss_bcpho, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'mss_bcphi', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.mss_bcphi, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'mss_ocpho', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.mss_ocpho, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'mss_ocphi', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.mss_ocphi, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'mss_dst1', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.mss_dst1, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'mss_dst2', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.mss_dst2, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'mss_dst3', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.mss_dst3, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'mss_dst4', -global_cache.var_global.maxsnl, global_cache.landpatch.landpatch, self.mss_dst4, None)  #
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ssno_lyr', 2, 2, -global_cache.var_global.maxsnl + 1, global_cache.landpatch.landpatch, self.ssno_lyr, None)  #

        # Additional variables required by reginal model (such as WRF , None) RSM, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'trad', global_cache.landpatch.landpatch, self.trad, None)  # radiative temperature of surface [K]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'tref', global_cache.landpatch.landpatch, self.tref, None)  # 2 m height air temperature [kelvin]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'qref', global_cache.landpatch.landpatch, self.qref, None)  # 2 m height air specific humidity
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'rst', global_cache.landpatch.landpatch, self.rst, None)  # canopy stomatal resistance (s/m, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'emis', global_cache.landpatch.landpatch, self.emis, None)  # averaged bulk surface emissivity
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'z0m', global_cache.landpatch.landpatch, self.z0m, None)  # effective roughness [m]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'zol', global_cache.landpatch.landpatch, self.zol, None)  # dimensionless height (z/L, None) used in Monin-Obukhov theory
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'rib', global_cache.landpatch.landpatch, self.rib, None)  # bulk Richardson number in surface layer
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ustar', global_cache.landpatch.landpatch, self.ustar, None)  # u* in similarity theory [m/s]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'qstar', global_cache.landpatch.landpatch, self.qstar, None)  # q* in similarity theory [kg/kg]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'tstar', global_cache.landpatch.landpatch, self.tstar, None)  # t* in similarity theory [K]
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'fm', global_cache.landpatch.landpatch, self.fm, None)  # integral of profile FUNCTION for momentum
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'fh', global_cache.landpatch.landpatch, self.fh, None)  # integral of profile FUNCTION for heat
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'fq', global_cache.landpatch.landpatch, self.fq, None)  # integral of profile FUNCTION for moisture

        if global_cache.nl_colm_default['DEF_USE_IRRIGATION']:
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'irrig_rate', global_cache.landpatch.landpatch, self.irrig_rate, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'deficit_irrig', global_cache.landpatch.landpatch, self.deficit_irrig, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'sum_irrig', global_cache.landpatch.landpatch, self.sum_irrig, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'sum_irrig_count', global_cache.landpatch.landpatch, self.sum_irrig_count, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'n_irrig_steps_left', global_cache.landpatch.landpatch, self.n_irrig_steps_left, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'tairday', global_cache.landpatch.landpatch, self.tairday, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'usday', global_cache.landpatch.landpatch, self.usday, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'vsday', global_cache.landpatch.landpatch, self.vsday, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'pairday', global_cache.landpatch.landpatch, self.pairday, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'rnetday', global_cache.landpatch.landpatch, self.rnetday, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'fgrndday', global_cache.landpatch.landpatch, self.fgrndday, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'potential_evapotranspiration', global_cache.landpatch.landpatch, self.potential_evapotranspiration, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'irrig_method_corn', global_cache.landpatch.landpatch, self.irrig_method_corn, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'irrig_method_swheat', global_cache.landpatch.landpatch, self.irrig_method_swheat, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'irrig_method_wwheat', global_cache.landpatch.landpatch, self.irrig_method_wwheat, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'irrig_method_soybean', global_cache.landpatch.landpatch, self.irrig_method_soybean, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'irrig_method_cotton', global_cache.landpatch.landpatch, self.irrig_method_cotton, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'irrig_method_rice1', global_cache.landpatch.landpatch, self.irrig_method_rice1, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'irrig_method_rice2', global_cache.landpatch.landpatch, self.irrig_method_rice2, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'irrig_method_sugarcane', global_cache.landpatch.landpatch, self.irrig_method_sugarcane, None)

        # Read additional variables based on specific conditions
        if global_cache.nl_colm_default['LULC_IGBP_PFT'] or global_cache.nl_colm_default['LULC_IGBP_PC']:
            pass
            # file_restart = f"{dir_restart}/{cdate}/{site}_restart_pft_{cdate}_lc{cyear}.nc"
            # vars_PFTime.read_pftime_variables(landpft ,file_restart)

        # if global_cache.nl_colm_default['BGC']:
        #     file_restart = f"{dir_restart}/{cdate}/{site}_restart_bgc_{cdate}_lc{cyear}.nc"
        #     read_bgctime_variables(file_restart)

        if global_cache.nl_colm_default['CatchLateralFlow']:
            pass
            # file_restart = f"{dir_restart}/{cdate}/{site}_restart_basin_{cdate}_lc{cyear}.nc"
            # read_hydrotime_variables(file_restart)

        # if global_cache.nl_colm_default['URBAN_MODEL']:
        #     file_restart = f"{dir_restart}/{cdate}/{site}_restart_urban_{cdate}_lc{cyear}.nc"
        #     read_urbantime_variables(file_restart)

        if global_cache.nl_colm_default['RangeCheck']:
            self.check_TimeVariables()

        print('Loading Time Variables done.')

    def check_TimeVariables(self):
        print("\nChecking Time Variables ...")

        # Check vector data
        check_vector_data('t_grnd      [K]    ', self.t_grnd)  # ground surface temperature [K]
        check_vector_data('tleaf       [K]    ', self.tleaf)  # leaf temperature [K]
        check_vector_data('ldew        [mm]   ', self.ldew)  # depth of water on foliage [mm]
        check_vector_data('ldew_rain   [mm]   ', self.ldew_rain)  # depth of rain on foliage [mm]
        check_vector_data('ldew_snow   [mm]   ', self.ldew_snow)  # depth of snow on foliage [mm]
        check_vector_data('sag         [-]    ', self.sag)  # non dimensional snow age [-]
        check_vector_data('scv         [mm]   ', self.scv)  # snow cover, self. water equivalent [mm]
        check_vector_data('snowdp      [m]    ', self.snowdp)  # snow depth [meter]
        check_vector_data('fveg        [-]    ', self.fveg)  # fraction of vegetation cover
        check_vector_data('fsno        [-]    ', self.fsno)  # fraction of snow cover on ground
        check_vector_data('sigf        [-]    ', self.sigf)  # fraction of veg cover, self. excluding snow-covered veg [-]
        check_vector_data('green       [-]    ', self.green)  # leaf greenness
        check_vector_data('lai         [-]    ', self.lai)  # leaf area index
        check_vector_data('tlai        [-]    ', self.tlai)  # leaf area index
        check_vector_data('sai         [-]    ', self.sai)  # stem area index
        check_vector_data('tsai        [-]    ', self.tsai)  # stem area index
        check_vector_data('coszen      [-]    ', self.coszen)  # cosine of solar zenith angle
        check_vector_data('alb         [-]    ', self.alb)  # averaged albedo [-]
        check_vector_data('ssun        [-]    ', self.ssun)  # sunlit canopy absorption for solar radiation (0-1)
        check_vector_data('ssha        [-]    ', self.ssha)  # shaded canopy absorption for solar radiation (0-1)
        check_vector_data('ssoi        [-]    ', self.ssoi)  # soil absorption for solar radiation (0-1)
        check_vector_data('ssno        [-]    ', self.ssno)  # snow absorption for solar radiation (0-1)
        check_vector_data('thermk      [-]    ', self.thermk)  # canopy gap fraction for tir radiation
        check_vector_data('extkb       [-]    ', self.extkb)  # (k, self. g(mu)/mu) direct solar extinction coefficient
        check_vector_data('extkd       [-]    ', self.extkd)  # diffuse and scattered diffuse PAR extinction coefficient
        check_vector_data('zwt         [m]    ', self.zwt)  # the depth to water table [m]
        check_vector_data('wa          [mm]   ', self.wa)  # water storage in aquifer [mm]
        check_vector_data('wetwat      [mm]   ', self.wetwat)  # water storage in wetland [mm]
        check_vector_data('wdsrf       [mm]   ', self.wdsrf)  # depth of surface water [mm]
        check_vector_data('rss         [s/m]  ', self.rss)  # soil surface resistance [s/m]
        check_vector_data('t_lake      [K]    ', self.t_lake)  # lake temperature [K]
        check_vector_data('lake_icefrc [-]    ', self.lake_icefrac)  # lake ice fraction
        check_vector_data('savedtke1   [W/m K]', self.savedtke1)  # saved turbulent kinetic energy
        check_vector_data('z_sno       [m]    ', self.z_sno)  # node depth [m]
        check_vector_data('dz_sno      [m]    ', self.dz_sno)  # interface depth [m]
        check_vector_data('t_soisno    [K]    ', self.t_soisno)  # soil temperature [K]
        check_vector_data('wliq_soisno [kg/m2]', self.wliq_soisno)  # liquid water in layers [kg/m2]
        check_vector_data('wice_soisno [kg/m2]', self.wice_soisno)  # ice lens in layers [kg/m2]
        check_vector_data('smp         [mm]   ', self.smp)  # soil matrix potential [mm]
        check_vector_data('hk          [mm/s] ', self.hk)  # hydraulic conductivity [mm h2o/s]

        if global_cache.nl_colm_default['DEF_USE_PLANTHYDRAULICS']:
            check_vector_data('vegwp       [m]    ', self.vegwp)  # vegetation water potential [mm]
            check_vector_data('gs0sun      []     ', self.gs0sun)  # working copy of sunlit stomata conductance
            check_vector_data('gs0sha      []     ', self.gs0sha)  # working copy of shaded stomata conductance

        if global_cache.nl_colm_default['DEF_USE_OZONESTRESS']:
            check_vector_data('o3coefv_sun        ', self.o3coefv_sun)
            check_vector_data('o3coefv_sha        ', self.o3coefv_sha)
            check_vector_data('o3coefg_sun        ', self.o3coefg_sun)
            check_vector_data('o3coefg_sha        ', self.o3coefg_sha)
            check_vector_data('lai_old            ', self.lai_old)
            check_vector_data('o3uptakesun        ', self.o3uptakesun)
            check_vector_data('o3uptakesha        ', self.o3uptakesha)

        if global_cache.nl_colm_default['DEF_USE_SNICAR']:
            check_vector_data('snw_rds     [m-6]  ', self.snw_rds)
            check_vector_data('mss_bcpho   [Kg]   ', self.mss_bcpho)
            check_vector_data('mss_bcphi   [Kg]   ', self.mss_bcphi)
            check_vector_data('mss_ocpho   [Kg]   ', self.mss_ocpho)
            check_vector_data('mss_ocphi   [Kg]   ', self.mss_ocphi)
            check_vector_data('mss_dst1    [Kg]   ', self.mss_dst1)
            check_vector_data('mss_dst2    [Kg]   ', self.mss_dst2)
            check_vector_data('mss_dst3    [Kg]   ', self.mss_dst3)
            check_vector_data('mss_dst4    [Kg]   ', self.mss_dst4)
            check_vector_data('ssno_lyr    [-]    ', self.ssno_lyr)

        if global_cache.nl_colm_default['DEF_USE_IRRIGATION']:
            check_vector_data('irrig_rate            ', self.irrig_rate)
            check_vector_data('deficit_irrig         ', self.deficit_irrig)
            check_vector_data('sum_irrig             ', self.sum_irrig)
            check_vector_data('sum_irrig_count       ', self.sum_irrig_count)
            check_vector_data('n_irrig_steps_left    ', self.n_irrig_steps_left)
            check_vector_data('tairday               ', self.tairday)
            check_vector_data('usday                 ', self.usday)
            check_vector_data('vsday                 ', self.vsday)
            check_vector_data('pairday               ', self.pairday)
            check_vector_data('rnetday               ', self.rnetday)
            check_vector_data('fgrndday              ', self.fgrndday)
            check_vector_data('potential_evapotranspiration', self.potential_evapotranspiration)
            check_vector_data('irrig_method_corn     ', self.irrig_method_corn)
            check_vector_data('irrig_method_swheat   ', self.irrig_method_swheat)
            check_vector_data('irrig_method_wwheat   ', self.irrig_method_wwheat)
            check_vector_data('irrig_method_soybean  ', self.irrig_method_soybean)
            check_vector_data('irrig_method_cotton   ', self.irrig_method_cotton)
            check_vector_data('irrig_method_rice1    ', self.irrig_method_rice1)
            check_vector_data('irrig_method_rice2    ', self.irrig_method_rice2)
            check_vector_data('irrig_method_sugarcane', self.irrig_method_sugarcane)

    def save_to_restart(self, idate, deltim, itstamp, ptstamp):
        # Assuming DEF_WRST_FREQ is defined somewhere in the Python code
        # Assuming isendofhour, isendofday, isendofmonth, isendofyear functions are defined

        rwrite = False

        if global_cache.nl_colm_default['DEF_WRST_FREQ'] == 'TIMESTEP':
            rwrite = True
        elif global_cache.nl_colm_default['DEF_WRST_FREQ'] == 'HOURLY':
            rwrite = CoLM_TimeManager.isendofhour(idate, deltim)
        elif global_cache.nl_colm_default['DEF_WRST_FREQ'] == 'DAILY':
            rwrite = CoLM_TimeManager.isendofday(idate, deltim)
        elif global_cache.nl_colm_default['DEF_WRST_FREQ'] == 'MONTHLY':
            rwrite = CoLM_TimeManager.isendofmonth(idate, deltim)
        elif global_cache.nl_colm_default['DEF_WRST_FREQ'] == 'YEARLY':
            rwrite = CoLM_TimeManager.isendofyear(idate, deltim)
        else:
            print('Warning: Please USE one of TIMESTEP/HOURLY/DAILY/MONTHLY/YEARLY for restart frequency.')

        if rwrite:
            rwrite = ptstamp < itstamp

        return rwrite
