import numpy as np
import os
from . import CoLM_RangeCheck
from . import CoLM_NetCDFVectorBlk
from .CoLM_NetCDFSerial import NetCDFFile
from ..utils import global_cache

class Vars_PFTimeInvariants(object):
    def __init__(self) -> None:
        self.pftclass = None
        self.pftfrac = None
        self.htop_p = None
        self.hbot_p = None
    
    def read_pf_time_invariants(self, file_restart, landpatch, landpft):
        self.pftclass = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'pftclass', landpft, self.pftclass, None)
        self.pftfrac = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'pftfrac', landpft, self.pftfrac, None)
        self.htop_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'htop_p', landpft, self.htop_p, None)
        self.hbot_p = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'hbot_p', landpft, self.hbot_p, None)

        if global_cache.nl_colm_default['CROP']:
            self.patchclass = CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'pct_crops', landpatch, self.patchclass, None)


class Vars_TimeInvariants(object):
    def __init__(self) -> None:
        if (global_cache.landpatch.numpatch > 0):
            self.patchclass = np.zeros(global_cache.landpatch.numpatch, dtype=int)
            self.patchtype = np.zeros(global_cache.landpatch.numpatch, dtype=int)
            self.patchmask = np.full(global_cache.landpatch.numpatch, False, dtype=bool)
            self.patchlonr = np.zeros(global_cache.landpatch.numpatch)
            self.patchlatr = np.zeros(global_cache.landpatch.numpatch)
            self.lakedepth = np.zeros(global_cache.landpatch.numpatch)
            self.dz_lake = np.zeros((global_cache.var_global.nl_lake, global_cache.landpatch.numpatch))
            # self.dz_lake = [[None] * global_cache.landpatch.numpatch for _ in range(global_cache.var_global.nl_lake)]
            self.soil_s_v_alb = np.zeros(global_cache.landpatch.numpatch)
            self.soil_d_v_alb = np.zeros(global_cache.landpatch.numpatch)
            self.soil_s_n_alb = np.zeros(global_cache.landpatch.numpatch)
            self.soil_d_n_alb = np.zeros(global_cache.landpatch.numpatch)
            self.vf_quartz = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.vf_gravels = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.vf_om = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.vf_sand = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.wf_gravels = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.wf_sand = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.OM_density = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.BD_all = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.wfc = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.porsl = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.psi0 = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.bsw = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
                self.theta_r = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
                self.alpha_vgm = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
                self.L_vgm = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
                self.n_vgm = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
                self.sc_vgm = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
                self.fc_vgm = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.vic_b_infilt = np.zeros(global_cache.landpatch.numpatch)
            self.vic_Dsmax = np.zeros(global_cache.landpatch.numpatch)
            self.vic_Ds = np.zeros(global_cache.landpatch.numpatch)
            self.vic_Ws = np.zeros(global_cache.landpatch.numpatch)
            self.vic_c = np.zeros(global_cache.landpatch.numpatch)

            self.hksati = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.csol = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.k_solids = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.dksatu = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.dksatf = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.dkdry = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.BA_alpha = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.BA_beta = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))
            self.htop = np.zeros(global_cache.landpatch.numpatch)
            self.hbot = np.zeros(global_cache.landpatch.numpatch)
            self.dbedrock = np.zeros(global_cache.landpatch.numpatch)
            self.ibedrock = np.zeros(global_cache.landpatch.numpatch, dtype=int)
            self.topoelv = np.zeros(global_cache.landpatch.numpatch)
            self.topostd = np.zeros(global_cache.landpatch.numpatch)
            self.BVIC = np.zeros((global_cache.var_global.nl_soil, global_cache.landpatch.numpatch))

            self.zlnd = 0.0
            self.zsno = 0.0
            self.csoilc = 0.0
            self.dewmx = 0.0
            self.wtfact = 0.0
            self.capr = 0.0
            self.cnfac = 0.0
            self.ssi = 0.0
            self.wimp = 0.0
            self.pondmx = 0.0
            self.smpmax = 0.0
            self.smpmin = 0.0
            self.trsmx0 = 0.0
            self.tcrit = 0.0
            self.wetwatmax = 0.0

        if global_cache.nl_colm_default['LULC_IGBP_PFT'] or global_cache.nl_colm_default['LULC_IGBP_PC']:
            pass
        if global_cache.nl_colm_default['BGC']:
            pass
        if global_cache.nl_colm_default['URBAN_MODEL']:
            pass

    def check_TimeInvariants(self):
        print('Checking Time Invariants ...')

        CoLM_RangeCheck.check_vector_data('lakedepth    [m]     ', self.lakedepth)
        CoLM_RangeCheck.check_vector_data('dz_lake      [m]     ', self.dz_lake)
        CoLM_RangeCheck.check_vector_data('soil_s_v_alb [-]     ', self.soil_s_v_alb)
        CoLM_RangeCheck.check_vector_data('soil_d_v_alb [-]     ', self.soil_d_v_alb)
        CoLM_RangeCheck.check_vector_data('soil_s_n_alb [-]     ', self.soil_s_n_alb)
        CoLM_RangeCheck.check_vector_data('soil_d_n_alb [-]     ', self.soil_d_n_alb)
        CoLM_RangeCheck.check_vector_data('vf_quartz    [m3/m3] ', self.vf_quartz)
        CoLM_RangeCheck.check_vector_data('vf_gravels   [m3/m3] ', self.vf_gravels)
        CoLM_RangeCheck.check_vector_data('vf_om        [m3/m3] ', self.vf_om)
        CoLM_RangeCheck.check_vector_data('vf_sand      [m3/m3] ', self.vf_sand)
        CoLM_RangeCheck.check_vector_data('wf_gravels   [kg/kg] ', self.wf_gravels)
        CoLM_RangeCheck.check_vector_data('wf_sand      [kg/kg] ', self.wf_sand)
        CoLM_RangeCheck.check_vector_data('OM_density   [kg/m3] ', self.OM_density)
        CoLM_RangeCheck.check_vector_data('BD_all       [kg/m3] ', self.BD_all)
        CoLM_RangeCheck.check_vector_data('wfc          [m3/m3] ', self.wfc)
        CoLM_RangeCheck.check_vector_data('porsl        [m3/m3] ', self.porsl)
        CoLM_RangeCheck.check_vector_data('psi0         [mm]    ', self.psi0)
        CoLM_RangeCheck.check_vector_data('bsw          [-]     ', self.bsw)
        if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
            CoLM_RangeCheck.check_vector_data('theta_r      [m3/m3] ', self.theta_r)
            CoLM_RangeCheck.check_vector_data('alpha_vgm    [-]     ', self.alpha_vgm)
            CoLM_RangeCheck.check_vector_data('L_vgm        [-]     ', self.L_vgm)
            CoLM_RangeCheck.check_vector_data('n_vgm        [-]     ', self.n_vgm)
            CoLM_RangeCheck.check_vector_data('sc_vgm       [-]     ', self.sc_vgm)
            CoLM_RangeCheck.check_vector_data('fc_vgm       [-]     ', self.fc_vgm)

        CoLM_RangeCheck.check_vector_data('hksati       [mm/s]  ', self.hksati)
        CoLM_RangeCheck.check_vector_data('csol         [J/m3/K]', self.csol)
        CoLM_RangeCheck.check_vector_data('k_solids     [W/m/K] ', self.k_solids)
        CoLM_RangeCheck.check_vector_data('dksatu       [W/m/K] ', self.dksatu)
        CoLM_RangeCheck.check_vector_data('dksatf       [W/m/K] ', self.dksatf)
        CoLM_RangeCheck.check_vector_data('dkdry        [W/m/K] ', self.dkdry)
        CoLM_RangeCheck.check_vector_data('BA_alpha     [-]     ', self.BA_alpha)
        CoLM_RangeCheck.check_vector_data('BA_beta      [-]     ', self.BA_beta)

        CoLM_RangeCheck.check_vector_data('htop     [m]     ', self.htop)
        CoLM_RangeCheck.check_vector_data('hbot      [m]     ', self.hbot)

        if global_cache.nl_colm_default['DEF_USE_BEDROCK']:
            CoLM_RangeCheck.check_vector_data('dbedrock     [m]     ', self.dbedrock)

        CoLM_RangeCheck.check_vector_data('topoelv      [-]     ', self.topoelv)
        CoLM_RangeCheck.check_vector_data('topostd      [-]     ', self.topostd)
        CoLM_RangeCheck.check_vector_data('BVIC      [-]     ', self.BVIC)

        print('Checking Constants ...')
        print('zlnd   [m]    ', self.zlnd)  # roughness length for soil [m]
        print('zsno   [m]    ', self.zsno)  # roughness length for snow [m]
        print('csoilc [-]    ', self.csoilc)  # drag coefficient for soil under canopy [-]
        print('dewmx  [mm]   ', self.dewmx)  # maximum dew
        print('wtfact [-]    ', self.wtfact)  # fraction of model area with high water table
        print('capr   [-]    ', self.capr)  # tuning factor to turn first layer T into surface T
        print('cnfac  [-]    ', self.cnfac)  # Crank Nicholson factor between 0 and 1
        print('ssi    [-]    ', self.ssi)  # irreducible water saturation of snow
        print('wimp   [m3/m3]', self.wimp)  # water impremeable IF porosity less than wimp
        print('pondmx [mm]   ', self.pondmx)  # ponding depth (mm)
        print('smpmax [mm]   ', self.smpmax)  # wilting point potential in mm
        print('smpmin [mm]   ', self.smpmin)  # restriction for min of soil poten. (mm)
        print('trsmx0 [mm/s] ', self.trsmx0)  # max transpiration for moist soil+100% veg.  [mm/s]
        print('tcrit  [K]    ', self.tcrit)  # critical temp. to determine rain or snow
        print('wetwatmax [mm]', self.wetwatmax)  # maximum wetland water (mm)

        if global_cache.nl_colm_default['LULC_IGBP_PFT'] or global_cache.nl_colm_default['LULC_IGBP_PC']:
            pass
        if global_cache.nl_colm_default['BGC']:
            pass

    def WRITE_TimeInvariants(self, lc_year, casename, dir_restart, landpatch, gblock):
        compress = global_cache.nl_colm_default['DEF_REST_CompressLevel']
        cyear = lc_year

        os.makedirs(os.path.join(dir_restart, 'const'), exist_ok=True)

        # Synchronize processes if using MPI
        file_restart = os.path.join(dir_restart, 'const', f"{casename}_restart_const_{cyear}.nc")

        CoLM_NetCDFVectorBlk.ncio_create_file_vector(file_restart, landpatch.landpatch, global_cache.mpi, gblock,
                                                     global_cache.nl_colm_default['USEMPI'])

        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, landpatch.landpatch, 'patch', global_cache.mpi, gblock,
                                                          global_cache.nl_colm_default['USEMPI'])
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, landpatch.landpatch, 'soil', global_cache.mpi, gblock,
                                                          global_cache.nl_colm_default['USEMPI'], global_cache.var_global.nl_soil)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, landpatch.landpatch, 'lake', global_cache.mpi, gblock,
                                                          global_cache.nl_colm_default['USEMPI'], global_cache.var_global.nl_lake)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, landpatch.landpatch, 'band', global_cache.mpi, gblock,
                                                          global_cache.nl_colm_default['USEMPI'], 2)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, landpatch.landpatch, 'rtyp', global_cache.mpi, gblock,
                                                          global_cache.nl_colm_default['USEMPI'], 2)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, landpatch.landpatch, 'snow', global_cache.mpi, gblock,
                                                          global_cache.nl_colm_default['USEMPI'], -global_cache.var_global.maxsnl)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, landpatch.landpatch, 'snowp1', global_cache.mpi, gblock,
                                                          global_cache.nl_colm_default['USEMPI'], -global_cache.var_global.maxsnl + 1)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, landpatch.landpatch, 'soilsnow', global_cache.mpi,
                                                          gblock, global_cache.nl_colm_default['USEMPI'],
                                                          global_cache.var_global.nl_soil - global_cache.var_global.maxsnl)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, landpatch.landpatch, 'soil', global_cache.mpi, gblock,
                                                          global_cache.nl_colm_default['USEMPI'], global_cache.var_global.nl_soil)
        CoLM_NetCDFVectorBlk.ncio_define_dimension_vector(file_restart, landpatch.landpatch, 'lake', global_cache.mpi, gblock,
                                                          global_cache.nl_colm_default['USEMPI'], global_cache.var_global.nl_lake)

        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'patchclass', 'patch', landpatch.landpatch,
                                               self.patchclass, global_cache.mpi, gblock)  #
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'patchtype', 'patch', landpatch.landpatch, self.patchtype,
                                               global_cache.mpi, gblock)  #
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'patchmask', 'patch', landpatch.landpatch, self.patchmask,
                                               global_cache.mpi, gblock)  #

        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'patchlonr', 'patch', landpatch.landpatch, self.patchlonr,
                                               global_cache.mpi, gblock)  #
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'patchlatr', 'patch', landpatch.landpatch, self.patchlatr,
                                               global_cache.mpi, gblock)  #

        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'lakedepth', 'patch', landpatch.landpatch, self.lakedepth,
                                               global_cache.mpi, gblock, compress)  #
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'dz_lake', 'lake', global_cache.var_global.nl_lake, 'patch',
                                                 landpatch.landpatch, self.dz_lake, global_cache.mpi, gblock, compress)  #

        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'soil_s_v_alb', 'patch', landpatch.landpatch,
                                               self.soil_s_v_alb, global_cache.mpi, gblock,
                                               compress)  # albedo of visible of the saturated soil
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'soil_d_v_alb', 'patch', landpatch.landpatch,
                                               self.soil_d_v_alb, global_cache.mpi, gblock,
                                               compress)  # albedo of visible of the dry soil
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'soil_s_n_alb', 'patch', landpatch.landpatch,
                                               self.soil_s_n_alb, global_cache.mpi, gblock,
                                               compress)  # albedo of near infrared of the saturated soil
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'soil_d_n_alb', 'patch', landpatch.landpatch,
                                               self.soil_d_n_alb, global_cache.mpi, gblock,
                                               compress)  # albedo of near infrared of the dry soil

        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'vf_quartz', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.vf_quartz, global_cache.mpi, gblock,
                                                 compress)  # volumetric fraction of quartz within mineral soil
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'vf_gravels', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.vf_gravels, global_cache.mpi, gblock,
                                                 compress)  # volumetric fraction of gravels
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'vf_om', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.vf_om, global_cache.mpi, gblock,
                                                 compress)  # volumetric fraction of organic matter
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'vf_sand', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.vf_sand, global_cache.mpi, gblock,
                                                 compress)  # volumetric fraction of sand
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'wf_gravels', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.wf_gravels, global_cache.mpi, gblock,
                                                 compress)  # gravimetric fraction of gravels
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'wf_sand', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.wf_sand, global_cache.mpi, gblock,
                                                 compress)  # gravimetric fraction of sand
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'OM_density', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.OM_density, global_cache.mpi, gblock,
                                                 compress)  # OM_density
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'BD_all', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.BD_all, global_cache.mpi, gblock,
                                                 compress)  # bulk density of soil
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'wfc', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.wfc, global_cache.mpi, gblock,
                                                 compress)  # field capacity
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'porsl', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.porsl, global_cache.mpi, gblock,
                                                 compress)  # fraction of soil that is voids [-]
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'psi0', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.psi0, global_cache.mpi, gblock,
                                                 compress)  # minimum soil suction [mm] (NOTE: "-" valued, self. mpi, gblock, compress)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'bsw', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.bsw, global_cache.mpi, gblock,
                                                 compress)  # clapp and hornbereger "b" parameter [-]
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'theta_r', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.theta_r, global_cache.mpi, gblock,
                                                 compress)  # residual moisture content [-]
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'BVIC', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                 landpatch.landpatch, self.BVIC, global_cache.mpi, gblock,
                                                 compress)  # b parameter in Fraction of saturated soil in a grid calculated by VIC

        if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
            CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'alpha_vgm', 'soil', global_cache.var_global.nl_soil,
                                                     'patch', landpatch.landpatch, self.alpha_vgm, global_cache.mpi, gblock,
                                                     compress)  # a parameter corresponding approximately to the inverse of the air-entry value
            CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'L_vgm', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                     landpatch.landpatch, self.L_vgm, global_cache.mpi, gblock,
                                                     compress)  # pore-connectivity parameter [dimensionless]
            CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'n_vgm', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                     landpatch.landpatch, self.n_vgm, global_cache.mpi, gblock,
                                                     compress)  # a shape parameter [dimensionless]
            CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'sc_vgm', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                     landpatch.landpatch, self.sc_vgm, global_cache.mpi, gblock,
                                                     compress)  # saturation at the air entry value in the classical vanGenuchten model [-]
            CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'fc_vgm', 'soil', global_cache.var_global.nl_soil, 'patch',
                                                     landpatch.landpatch, self.fc_vgm, global_cache.mpi, gblock,
                                                     compress)  # a scaling factor by using air entry value in the Mualem model [-]

        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'vic_b_infilt', 'patch', landpatch.landpatch,
                                               self.vic_b_infilt, global_cache.mpi, gblock)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'vic_Dsmax', 'patch', landpatch.landpatch, self.vic_Dsmax,
                                               global_cache.mpi, gblock)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'vic_Ds', 'patch', landpatch.landpatch, self.vic_Ds,
                                               global_cache.mpi, gblock)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'vic_Ws', 'patch', landpatch.landpatch, self.vic_Ws,
                                               global_cache.mpi, gblock)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'vic_c', 'patch', landpatch.landpatch, self.vic_c,
                                               global_cache.mpi, gblock)
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'hksati', 'soil', global_cache.var_global.nl_soil, 'patch',
                                               landpatch.landpatch, self.hksati, global_cache.mpi,
                                               gblock, compress)  # hydraulic conductivity at saturation [mm h2o/s]
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'csol', 'soil', global_cache.var_global.nl_soil, 'patch',
                                               landpatch.landpatch, self.csol, global_cache.mpi,
                                               gblock, compress)  # heat capacity of soil solids [J/(m3 K, self. mpi, gblock, compress)]
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'k_solids', 'soil', global_cache.var_global.nl_soil, 'patch',
                                               landpatch.landpatch, self.k_solids, global_cache.mpi,
                                               gblock, compress)  # thermal conductivity of soil solids [W/m-K]
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'dksatu', 'soil', global_cache.var_global.nl_soil, 'patch',
                                               landpatch.landpatch, self.dksatu, global_cache.mpi,
                                               gblock, compress)  # thermal conductivity of saturated soil [W/m-K]
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'dksatf', 'soil', global_cache.var_global.nl_soil, 'patch',
                                               landpatch.landpatch, self.dksatf, global_cache.mpi,
                                               gblock, compress)  # thermal conductivity of saturated soil [W/m-K]
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'dkdry', 'soil', global_cache.var_global.nl_soil, 'patch',
                                               landpatch.landpatch, self.dkdry, global_cache.mpi,
                                               gblock, compress)  # thermal conductivity for dry soil  [W/(m-K, self. mpi, gblock, compress)]
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'BA_alpha', 'soil', global_cache.var_global.nl_soil, 'patch',
                                               landpatch.landpatch, self.BA_alpha, global_cache.mpi,
                                               gblock, compress)  # alpha in Balland and Arp(2005, self. mpi, gblock, compress) thermal conductivity scheme
        CoLM_NetCDFVectorBlk.ncio_write_vector10(file_restart, 'BA_beta', 'soil', global_cache.var_global.nl_soil, 'patch',
                                               landpatch.landpatch, self.BA_beta, global_cache.mpi,
                                               gblock, compress)  # beta in Balland and Arp(2005, self. mpi, gblock, compress) thermal conductivity scheme

        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'htop', 'patch', landpatch.landpatch, self.htop, global_cache.mpi,
                                               gblock)  #
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'hbot', 'patch', landpatch.landpatch, self.hbot, global_cache.mpi,
                                               gblock)

        if global_cache.nl_colm_default['DEF_USE_BEDROCK']:
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'debdrock', 'patch', landpatch.landpatch,
                                                   self.dbedrock, global_cache.mpi, gblock)
            CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'ibedrock', 'patch', landpatch.landpatch,
                                                   self.ibedrock, global_cache.mpi, gblock)

        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'topoelv', 'patch', landpatch.landpatch, self.topoelv,
                                               global_cache.mpi, gblock)
        CoLM_NetCDFVectorBlk.ncio_write_vector(file_restart, 'topostd', 'patch', landpatch.landpatch, self.topostd,
                                               global_cache.mpi, gblock)

        # Additional writing for specific configurations
        if (not (global_cache.nl_colm_default['VectorInOneFileS']) and (not global_cache.nl_colm_default['VectorInOneFileP'])):
            pass
        netfile = NetCDFFile()
        # Create the file again if necessary
        netfile.ncio_write_serial(file_restart, 'zlnd', self.zlnd)  # roughness length for soil [m]
        netfile.ncio_write_serial(file_restart, 'zsno', self.zsno)  # roughness length for snow [m]
        netfile.ncio_write_serial(file_restart, 'csoilc', self.csoilc)  # drag coefficient for soil under canopy [-]
        netfile.ncio_write_serial(file_restart, 'dewmx', self.dewmx)  # maximum dew
        netfile.ncio_write_serial(file_restart, 'wtfact',
                                  self.wtfact)  # fraction of model area with high water table
        netfile.ncio_write_serial(file_restart, 'capr',
                                  self.capr)  # tuning factor to turn first layer T into surface T
        netfile.ncio_write_serial(file_restart, 'cnfac', self.cnfac)  # Crank Nicholson factor between 0 and 1
        netfile.ncio_write_serial(file_restart, 'ssi', self.ssi)  # irreducible water saturation of snow
        netfile.ncio_write_serial(file_restart, 'wimp', self.wimp)  # water impremeable if porosity less than wimp
        netfile.ncio_write_serial(file_restart, 'pondmx', self.pondmx)  # ponding depth (mm)
        netfile.ncio_write_serial(file_restart, 'smpmax', self.smpmax)  # wilting point potential in mm
        netfile.ncio_write_serial(file_restart, 'smpmin', self.smpmin)  # restriction for min of soil poten. (mm)
        netfile.ncio_write_serial(file_restart, 'trsmx0',
                                  self.trsmx0)  # max transpiration for moist soil+100% veg.  [mm/s]
        netfile.ncio_write_serial(file_restart, 'tcrit', self.tcrit)  # critical temp. to determine rain or snow
        netfile.ncio_write_serial(file_restart, 'wetwatmax', self.wetwatmax)  # maximum wetland water (mm)

        # Additional calls for other configurations
        if global_cache.nl_colm_default['LULC_IGBP_PFT'] or global_cache.nl_colm_default['LULC_IGBP_PC']:
            pass
            # file_restart = os.path.join(dir_restart, 'const', f"{casename}_restart_pft_const_{cyear}.nc")
            # write_pftime_invariants(file_restart)

        if global_cache.nl_colm_default['BGC']:
            pass
            # file_restart = os.path.join(dir_restart, 'const', f"{casename}_restart_bgc_const_{cyear}.nc")
            # write_bgc_time_invariants(file_restart)

        if global_cache.nl_colm_default['URBAN_MODEL']:
            pass
            # file_restart = os.path.join(dir_restart, 'const', f"{casename}_restart_urban_const_{cyear}.nc")
            # write_urbtime_invariants(file_restart)

    # Call the function with appropriate arguments
    # write_time_invariants(lc_year, casename, dir_restart)
    def deallocate_TimeInvariants(self):
        # --------------------------------------------------
        # Deallocates  memory for CoLM 1d[numpatch] variables
        # --------------------------------------------------
        if global_cache.landpatch.numpatch > 0:
            del self.patchclass
            del self.patchtype
            del self.patchmask

            del self.patchlonr
            del self.patchlatr

            del self.lakedepth
            del self.dz_lake

            del self.soil_s_v_alb
            del self.soil_d_v_alb
            del self.soil_s_n_alb
            del self.soil_d_n_alb

            del self.vf_quartz
            del self.vf_gravels
            del self.vf_om
            del self.vf_sand
            del self.wf_gravels
            del self.wf_sand
            del self.OM_density
            del self.BD_all
            del self.wfc
            del self.porsl
            del self.psi0
            del self.bsw
            del self.theta_r
            del self.BVIC

            if global_cache.nl_colm_default['vanGenuchten_Mualem_SOIL_MODEL']:
                del self.alpha_vgm
                del self.L_vgm
                del self.n_vgm
                del self.sc_vgm
                del self.fc_vgm

            del self.vic_b_infilt
            del self.vic_Dsmax
            del self.vic_Ds
            del self.vic_Ws
            del self.vic_c

            del self.hksati
            del self.csol
            del self.k_solids
            del self.dksatu
            del self.dksatf
            del self.dkdry
            del self.BA_alpha
            del self.BA_beta

            del self.htop
            del self.hbot

            del self.dbedrock
            del self.ibedrock

            del self.topoelv
            del self.topostd

    def read_time_invariants(self, lc_year, casename, dir_restart, gblock):
        # Local variables
        cyear = lc_year
        file_restart = f"{dir_restart}/const/{casename}_restart_const_lc{lc_year:04d}.nc"
        
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'patchclass', global_cache.landpatch.landpatch, self.patchclass, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'patchtype', global_cache.landpatch.landpatch, self.patchtype, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'patchmask', global_cache.landpatch.landpatch, self.patchmask, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'patchlonr', global_cache.landpatch.landpatch, self.patchlonr, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'patchlatr', global_cache.landpatch.landpatch, self.patchlatr, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'lakedepth', global_cache.landpatch.landpatch, self.lakedepth, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'dz_lake', global_cache.var_global.nl_lake, global_cache.landpatch.landpatch, self.dz_lake, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'soil_s_v_alb', global_cache.landpatch.landpatch, self.soil_s_v_alb, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'soil_d_v_alb', global_cache.landpatch.landpatch, self.soil_d_v_alb, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'soil_s_n_alb', global_cache.landpatch.landpatch, self.soil_s_n_alb, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'soil_d_n_alb', global_cache.landpatch.landpatch, self.soil_d_n_alb, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'vf_quartz', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.vf_quartz, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'vf_gravels', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.vf_gravels, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'vf_om', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.vf_om, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'vf_sand', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.vf_sand, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'wf_gravels', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.wf_gravels, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'wf_sand', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.wf_sand, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'OM_density', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.OM_density, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'BD_all', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.BD_all, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'wfc', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.wfc, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'porsl', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.porsl, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'psi0', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.psi0, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'bsw', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.bsw, None)
        
        # Conditional compilation and additional vectors
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'theta_r', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.theta_r, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'BVIC', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.BVIC, None)

        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'alpha_vgm', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.alpha_vgm, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'L_vgm', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.L_vgm, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'n_vgm', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.n_vgm, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'sc_vgm', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.sc_vgm, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'fc_vgm', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.fc_vgm, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'hksati', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.hksati, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'csol', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.csol, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'k_solids', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.k_solids, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'dksatu', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.dksatu, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'dksatf', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.dksatf, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'dkdry', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.dkdry, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'BA_alpha', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.BA_alpha, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'BA_beta', global_cache.var_global.nl_soil, global_cache.landpatch.landpatch, self.BA_beta, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'htop', global_cache.landpatch.landpatch, self.htop, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'hbot', global_cache.landpatch.landpatch, self.hbot, None)

        # Read bedrock data if defined
        if global_cache.nl_colm_default['DEF_USE_BEDROCK']:
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'debdrock', global_cache.landpatch.landpatch, self.dbedrock, None)
            CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'ibedrock', global_cache.landpatch.landpatch, self.ibedrock, None)

        netfile = NetCDFFile()
        # Read and broadcast serial data
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'topoelv', global_cache.landpatch.landpatch, self.topoelv, None)
        CoLM_NetCDFVectorBlk.ncio_read_vector(file_restart, 'topostd', global_cache.landpatch.landpatch, self.topostd, None)
        self.zlnd = netfile.ncio_read_bcast_serial(file_restart, 'zlnd')
        self.zsno = netfile.ncio_read_bcast_serial(file_restart, 'zsno')
        self.csoilc = netfile.ncio_read_bcast_serial(file_restart, 'csoilc')
        self.dewmx = netfile.ncio_read_bcast_serial(file_restart, 'dewmx')
        self.wtfact = netfile.ncio_read_bcast_serial(file_restart, 'wtfact')
        self.capr = netfile.ncio_read_bcast_serial(file_restart, 'capr')
        self.cnfac = netfile.ncio_read_bcast_serial(file_restart, 'cnfac')
        self.ssi = netfile.ncio_read_bcast_serial(file_restart, 'ssi')
        self.wimp = netfile.ncio_read_bcast_serial(file_restart, 'wimp')
        self.pondmx = netfile.ncio_read_bcast_serial(file_restart, 'pondmx')
        self.smpmax = netfile.ncio_read_bcast_serial(file_restart, 'smpmax')
        self.smpmin = netfile.ncio_read_bcast_serial(file_restart, 'smpmin')
        self.trsmx0 = netfile.ncio_read_bcast_serial(file_restart, 'trsmx0')
        self.tcrit = netfile.ncio_read_bcast_serial(file_restart, 'tcrit')
        self.wetwatmax = netfile.ncio_read_bcast_serial(file_restart, 'wetwatmax')

        # Read additional data if specific conditions are met
        if global_cache.nl_colm_default['LULC_IGBP_PFT'] or global_cache.nl_colm_default['LULC_IGBP_PC']:
            file_restart = f"{dir_restart}/const/{casename}_restart_pft_const_lc{lc_year}.nc"
            pftimeInvariants = Vars_PFTimeInvariants()
            pftimeInvariants.read_pf_time_invariants(file_restart, global_cache.landpatch)

        if global_cache.nl_colm_default['RangeCheck']:
            self.check_TimeInvariants()

        # Print completion message if master process
        print('Loading Time Invariants done.')