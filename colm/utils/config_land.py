import os
import sys
from . import utils
from . import config
from ..utils import global_cache

class Domain_type(object):
    def __init__(self) -> None:
        self.edges = -90.0
        self.edgen = 90.0
        self.edgew = -180.0
        self.edgee = 180.0
        
def build_define():
    path_define = os.path.join(global_cache.cfg.path_root, global_cache.cfg.file_define)

    if 'win' in sys.platform:
        path_define = utils.linux_to_windows_path(path_define)
    file_define = config.parse_from_yaml(path_define)

    if file_define['SinglePoint']:
        file_define.update({'USEMPI': False})

    if not file_define['CATCHMENT']:
        file_define.update({'LATERAL_FLOW': False})
        file_define.update({'CatchLateralFlow': False})

    if file_define['LULC_IGBP_PFT']:
        file_define.update({'BGC': False})

    if file_define['BGC']:
        file_define.update({'CROP': False})

    if file_define['VectorInOneFileP']:
        file_define.update({'VectorInOneFileS': False})
    file_define.update({'MODAL_AER': False})

    return file_define

def build_config(dic_define: dict=None):    
    path_root = global_cache.cfg.path_root
    path_default = os.path.join(path_root, global_cache.cfg.file_landmodel)
    path_forcing = os.path.join(path_root, global_cache.cfg.file_forcing)
    path_history = os.path.join(path_root, global_cache.cfg.file_history)
    path_simulation = os.path.join(path_root, global_cache.cfg.file_simulation)

    plat_system = sys.platform
    if 'win' in plat_system:
        path_default = utils.linux_to_windows_path(path_default)
        path_forcing = utils.linux_to_windows_path(path_forcing)
        path_history = utils.linux_to_windows_path(path_history)
        path_simulation = utils.linux_to_windows_path(path_simulation)
    dic_default = config.parse_from_yaml(path_default)
    dic_forcing = config.parse_from_yaml(path_forcing)
    dic_history = config.parse_from_yaml(path_history)
    dic_simulation = config.parse_from_yaml(path_simulation)

    # 如果是主线程则执行下面
    if global_cache.mpi.p_is_master:
        nlfile = os.path.join(path_root, global_cache.cfg.file_run)
        if 'win' in plat_system:
            nlfile = utils.linux_to_windows_path(nlfile)
        assert os.path.exists(nlfile), \
            'Config path ({}) does not exist'.format(nlfile)
        assert nlfile.endswith('yml') or nlfile.endswith('yaml'), \
            'Config file ({}) should be yaml format'.format(nlfile)

        nl_colm = config.parse_from_yaml(nlfile)
        nl_colm = config.merge_config_dicts(nl_colm, dic_define)
        nl_colm = config.merge_config_dicts(nl_colm, dic_default)
        nl_colm = config.merge_config_dicts(nl_colm, dic_simulation)
        nl_colm.update({'DEF_domain': Domain_type()})  # SinglePoint no userd

        if nl_colm['USEMPI']:
            # CALL mpi_abort (p_comm_glb, p_err)
            pass
        
        file_forcing = os.path.join(path_root, nl_colm['DEF_file_forcing'])
        if 'win' in plat_system:
            file_forcing = utils.linux_to_windows_path(file_forcing)
        nl_colm_forcing = config.parse_from_yaml(file_forcing)
        nl_colm_forcing = config.merge_config_dicts(nl_colm_forcing, dic_forcing)

        if nl_colm['SinglePoint']:
            nl_colm_forcing['DEF_forcing']['has_missing_value'] = False

        nl_colm['DEF_dir_landdata'] = os.path.join(global_cache.cfg.path_data, nl_colm['DEF_CASE_NAME'], 'landdata')
        nl_colm['DEF_dir_restart'] = os.path.join(global_cache.cfg.path_data, nl_colm['DEF_CASE_NAME'], 'restart')
        nl_colm['DEF_dir_history'] = os.path.join(global_cache.cfg.path_data, nl_colm['DEF_CASE_NAME'], 'history')
        if 'win' in plat_system:
            nl_colm['DEF_dir_landdata'] = utils.linux_to_windows_path(nl_colm['DEF_dir_landdata'])
            nl_colm['DEF_dir_restart'] = utils.linux_to_windows_path(nl_colm['DEF_dir_restart'])
            nl_colm['DEF_dir_history'] = utils.linux_to_windows_path(nl_colm['DEF_dir_history'])
            

        create_directory(global_cache.cfg.path_data)
        create_directory(nl_colm['DEF_dir_landdata'])
        create_directory(nl_colm['DEF_dir_restart'])
        create_directory(nl_colm['DEF_dir_history'])

        if nl_colm['SinglePoint']:
            nl_colm['DEF_nx_blocks'] = 360
            nl_colm['DEF_ny_blocks'] = 180
            nl_colm['DEF_HIST_mode'] = 'one'

        # ===============================================================
        # ----- Macros&Namelist conflicts and dependency management -----
        # ===============================================================
        # ----- SOIL model related ------ Macros&Namelist conflicts and dependency management
        if nl_colm['vanGenuchten_Mualem_SOIL_MODEL']:
            global_cache.logger.info('*********************************************************************** ', islog=False)
            global_cache.logger.warning('Note: DEF_USE_VARIABLY_SATURATED_FLOW is automaticlly set to .true.  ', islog=False)
            global_cache.logger.warning('when using vanGenuchten_Mualem_SOIL_MODEL. ', islog=False)
            nl_colm['DEF_USE_VARIABLY_SATURATED_FLOW'] = True
        if nl_colm['LATERAL_FLOW']:
            global_cache.logger.info('*********************************************************************** ', islog=False)
            global_cache.logger.warning('Note: DEF_USE_VARIABLY_SATURATED_FLOW is automaticlly set to .true.  ', islog=False)
            global_cache.logger.warning('when defined LATERAL_FLOW. ', islog=False)
            nl_colm['DEF_USE_VARIABLY_SATURATED_FLOW'] = True

        # ----- subgrid type related ------ Macros&Namelist conflicts and dependency management
        if nl_colm['LULC_USGS'] or nl_colm['LULC_IGBP']:
            nl_colm['DEF_USE_LCT'] = True
            nl_colm['DEF_USE_PFT'] = False
            nl_colm['DEF_USE_PC'] = False
            nl_colm['DEF_FAST_PC'] = False

        if nl_colm['LULC_IGBP_PFT']:
            nl_colm['DEF_USE_LCT'] = False
            nl_colm['DEF_USE_PFT'] = True
            nl_colm['DEF_USE_PC'] = False
            nl_colm['DEF_FAST_PC'] = False

        if nl_colm['LULC_IGBP_PC']:
            nl_colm['DEF_USE_LCT'] = False
            nl_colm['DEF_USE_PFT'] = False
            nl_colm['DEF_USE_PC'] = True
            nl_colm['DEF_FAST_PC'] = False

        if nl_colm['LULC_IGBP_PFT'] or nl_colm['LULC_IGBP_PC']:
            if not nl_colm['DEF_LAI_MONTHLY']:
                global_cache.logger.info_important('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: 8-day LAI data is not supported for ', islog=False)
                global_cache.logger.warning('LULC_IGBP_PFT and LULC_IGBP_PC.', islog=False)
                global_cache.logger.warning('Changed to monthly data, set DEF_LAI_MONTHLY = .true.', islog=False)
                nl_colm['DEF_LAI_MONTHLY'] = True

        # ----- BGC and CROP model related ------ Macros&Namelist conflicts and dependency management
        if not nl_colm['BGC']:
            if nl_colm['DEF_USE_LAIFEEDBACK']:
                nl_colm['DEF_USE_LAIFEEDBACK'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: LAI feedback is not supported for BGC off.', islog=False)
                global_cache.logger.warning('DEF_USE_LAIFEEDBACK is set to false automatically when BGC is turned off.', islog=False)

            if nl_colm['DEF_USE_SASU']:
                nl_colm['DEF_USE_SASU'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: Semi-Analytic Spin-up is on when BGC is off.', islog=False)
                global_cache.logger.warning('DEF_USE_SASU is set to false automatically when BGC is turned off.', islog=False)

            if nl_colm['DEF_USE_PN']:
                nl_colm['DEF_USE_PN'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: Punctuated nitrogen addition spin up is on when BGC is off.', islog=False)
                global_cache.logger.warning('DEF_USE_PN is set to false automatically when BGC is turned off.', islog=False)

            if nl_colm['DEF_USE_NITRIF']:
                nl_colm['DEF_USE_NITRIF'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: Nitrification-Denitrification is on when BGC is off.', islog=False)
                global_cache.logger.warning('DEF_USE_NITRIF is set to false automatically when BGC is turned off.', islog=False)

            if nl_colm['DEF_USE_FIRE']:
                nl_colm['DEF_USE_FIRE'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: Fire model is on when BGC is off.', islog=False)
                global_cache.logger.warning('DEF_USE_FIRE is set to false automatically when BGC is turned off.', islog=False)

        if not nl_colm['CROP']:
            if nl_colm['DEF_USE_FERT']:
                nl_colm['DEF_USE_FERT'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: Fertilization is on when CROP is off.', islog=False)
                global_cache.logger.warning('DEF_USE_FERT is set to false automatically when CROP is turned off.', islog=False)

            if nl_colm['DEF_USE_CNSOYFIXN']:
                nl_colm['DEF_USE_CNSOYFIXN'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: Soy nitrogen fixation is on when CROP is off.', islog=False)
                global_cache.logger.warning('DEF_USE_CNSOYFIXN is set to false automatically when CROP is turned off.', islog=False)

            if nl_colm['DEF_USE_IRRIGATION']:
                nl_colm['DEF_USE_IRRIGATION'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: irrigation is on when CROP is off.', islog=False)
                global_cache.logger.warning('DEF_USE_IRRIGATION is set to false automatically when CROP is turned off.', islog=False)

        if not nl_colm['DEF_USE_OZONESTRESS']:
            if nl_colm['DEF_USE_OZONEDATA']:
                nl_colm['DEF_USE_OZONEDATA'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: DEF_USE_OZONEDATA is not supported for OZONESTRESS off.', islog=False)
                global_cache.logger.warning('DEF_USE_OZONEDATA is set to false automatically.', islog=False)

        if nl_colm['DEF_USE_MEDLYNST']:
            if nl_colm['DEF_USE_WUEST']:
                nl_colm['DEF_USE_MEDLYNST'] = False
                nl_colm['DEF_USE_WUEST'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: configure conflict, both DEF_USE_MEDLYNST and DEF_USE_WUEST were set true.', islog=False)
                global_cache.logger.warning('set both DEF_USE_MEDLYNST and DEF_USE_WUEST to false.', islog=False)

        # ----- SNICAR model ------ Macros&Namelist conflicts and dependency management
        nl_colm['DEF_file_snowoptics'] = os.path.join(nl_colm['DEF_dir_runtime'],
                                            'snicar/snicar_optics_5bnd_mam_c211006.nc')
        nl_colm['DEF_file_snowaging'] = os.path.join(nl_colm['DEF_dir_runtime'],
                                            'snicar/snicar_drdt_bst_fit_60_c070416.nc')

        if 'win' in plat_system:
            nl_colm['DEF_file_snowoptics'] = utils.linux_to_windows_path(nl_colm['DEF_file_snowoptics'])
            nl_colm['DEF_file_snowaging'] = utils.linux_to_windows_path(nl_colm['DEF_file_snowaging'])

        if not nl_colm['DEF_USE_SNICAR']:
            if nl_colm['DEF_Aerosol_Readin']:
                nl_colm['DEF_Aerosol_Readin'] = False
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Warning: DEF_Aerosol_Readin is not needed for DEF_USE_SNICAR off. ', islog=False)
                global_cache.logger.warning('DEF_Aerosol_Readin is set to false automatically.', islog=False)

        # ----- Urban model ----- Macros&Namelist conflicts and dependency management
        if not nl_colm['URBAN_MODEL']:
            nl_colm['DEF_URBAN_RUN'] = True
            if nl_colm['DEF_USE_SNICAR']:
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Note: SNICAR is not applied for URBAN model, but for other land covers. ', islog=False)
        else:
            if nl_colm['DEF_URBAN_RUN']:
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.warning('Note: The Urban model is not opened. IF you want to run Urban model ', islog=False)
                global_cache.logger.warning('please #define URBAN_MODEL in define.h. otherwise DEF_URBAN_RUN will ', islog=False)
                global_cache.logger.warning('be set to false automatically.', islog=False)
                nl_colm['DEF_URBAN_RUN'] = False

        if nl_colm['LULCC']:
            if nl_colm['LULC_USGS'] or nl_colm['BGC']:
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.error('Fatal ERROR: LULCC is not supported for LULC_USGS/BGC at present. STOP! ', islog=False)
                global_cache.mpi.MPI_stop()

            if not nl_colm['DEF_LAI_MONTHLY']:
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.error('Note: When LULCC is opened, DEF_LAI_MONTHLY ', islog=False)
                global_cache.logger.error('will be set to true automatically.', islog=False)
                nl_colm['DEF_LAI_MONTHLY'] = True

            if not nl_colm['DEF_LAI_CHANGE_YEARLY']:
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.error('Note: When LULCC is opened, DEF_LAI_CHANGE_YEARLY ', islog=False)
                global_cache.logger.error('will be set to true automatically.', islog=False)
                nl_colm['DEF_LAI_CHANGE_YEARLY'] = True

            if nl_colm['LULC_IGBP_PC'] or nl_colm['URBAN']:
                global_cache.logger.info('*********************************************************************** ', islog=False )
                global_cache.logger.error('Fatal ERROR: LULCC is not supported for LULC_IGBP_PC/URBAN at present. STOP! ', islog=False)
                global_cache.logger.error('It is coming soon. ', islog=False)
                global_cache.mpi.MPI_stop()

            if nl_colm['SinglePoint']:
                global_cache.logger.info('*********************************************************************** ', islog=False)
                global_cache.logger.error('Fatal ERROR: LULCC is not supported for Single Point run at present. STOP! ', islog=False)
                global_cache.logger.error('It will come later. ', islog=False)
                global_cache.mpi.MPI_stop()
        # ----- [Complement IF needed] ----- Macros&Namelist conflicts and dependency management

        if nl_colm['SinglePoint'] and nl_colm['SrfdataDiag']:
            global_cache.logger.info('*********************************************************************** ', islog=False)
            global_cache.logger.error('Surface data diagnose is closed in SinglePoint case.', islog=False)
            nl_colm['SrfdataDiag'] = False

    # -----END Macros&Namelist conflicts and dependency management -----
    # ===============================================================

    if global_cache.mpi.p_is_master:
        path = os.path.join(path_root, nl_colm['DEF_hist_vars_namelist'])
        if 'win' in plat_system:
            path = utils.linux_to_windows_path(path)

        if os.path.exists(path):
            nl_colm_history = config.parse_from_yaml(nlfile)
            nl_colm_history = config.merge_config_dicts(nl_colm_history, dic_history)
        else:
            nl_colm_history = dic_history
            global_cache.logger.error('History namelist file: ' + nl_colm['DEF_hist_vars_namelist'] + ' does not exist.')
    
    return nl_colm, nl_colm_history, nl_colm_forcing

def create_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)