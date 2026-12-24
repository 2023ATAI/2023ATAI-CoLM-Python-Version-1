import time
import copy
import os
import sys
import numpy as np
from . import CoLM_TimeManager, CoLM_SrfdataRestart, CoLM_LandElm, CoLM_Hist
from .CoLM_Aerosol import CoLM_Aerosol
from .CoLM_Block import Block_type
from .CoLM_Const_Physical import CoLM_Const_Physical
from .CoLM_Driver import CoLMDRIVER
from .CoLM_ElmVector import CoLM_ElmVector
# from .CoLM_Forcing import Forcing
from .CoLM_Hydro_SoilWater import Hydro_SoilWater
from .CoLM_LAIReadin import LAI_readin
from .CoLM_LandCrop import CoLM_LandCrop
from .CoLM_LandHRU import CoLM_LandHRU
from .CoLM_LandPFT import CoLM_LandPFT
from .CoLM_LandPatch import CoLM_LandPatch
from .CoLM_Mesh import Mesh
from .CoLM_NdepData import CoLM_NdepData
from .CoLM_NitrifData import CoLM_NitrifData
from .CoLM_SingleSrfdata import CoLM_SingleSrfdata
from .CoLM_SnowSnicar import CoLM_SnowSnicar
from .CoLM_Vars_1DAccFluxes import CoLM_Vars_1DAccFluxes
from .CoLM_Vars_1DFluxes import CoLM_Vars_1DFluxes
from .CoLM_Vars_TimeInvariants import Vars_TimeInvariants
from .CoLM_Vars_TimeVariables import Vars_TimeVariables
# from ..utils.logger import Logger
from .CoLM_Vars_Global import CoLM_Vars_Global
from .CoLM_Const_LC import CoLM_Const_LC
from .CoLM_Pixel import Pixel_type
from ..utils import utils
from ..utils import global_cache
from .CoLM_DataType import BlockData
from .CoLM_NetCDFOut import ncio_write_out
import torch


def landmodel():
    try:
        np.set_printoptions(precision=16, suppress=True)
        mpi = global_cache.mpi
        start_time = time.time()
        casename = global_cache.nl_colm_default['DEF_CASE_NAME']
        dir_landdata = global_cache.nl_colm_default['DEF_dir_landdata']
        dir_restart = global_cache.nl_colm_default['DEF_dir_restart']
        dir_forcing = global_cache.nl_colm_default['DEF_dir_forcing']
        dir_hist = global_cache.nl_colm_default['DEF_dir_history']

        deltim = global_cache.nl_colm_default['DEF_simulation_time%timestep']
        greenwich = global_cache.nl_colm_default['DEF_simulation_time%greenwich']
        s_year = global_cache.nl_colm_default['DEF_simulation_time%start_year']
        s_month = global_cache.nl_colm_default['DEF_simulation_time%start_month']
        s_day = global_cache.nl_colm_default['DEF_simulation_time%start_day']
        s_seconds = global_cache.nl_colm_default['DEF_simulation_time%start_sec']
        e_year = global_cache.nl_colm_default['DEF_simulation_time%end_year']
        e_month = global_cache.nl_colm_default['DEF_simulation_time%end_month']
        e_day = global_cache.nl_colm_default['DEF_simulation_time%end_day']
        e_seconds = global_cache.nl_colm_default['DEF_simulation_time%end_sec']
        p_year = global_cache.nl_colm_default['DEF_simulation_time%spinup_year']
        p_month = global_cache.nl_colm_default['DEF_simulation_time%spinup_month']
        p_day = global_cache.nl_colm_default['DEF_simulation_time%spinup_day']
        p_seconds = global_cache.nl_colm_default['DEF_simulation_time%spinup_sec']
        spinup_repeat = global_cache.nl_colm_default['DEF_simulation_time%spinup_repeat']

        CoLM_TimeManager.initimetype(greenwich, global_cache.nl_colm_default['SinglePoint'])

        s_julian = CoLM_TimeManager.monthday2julian(s_year, s_month, s_day)
        e_julian = CoLM_TimeManager.monthday2julian(e_year, e_month, e_day)
        p_julian = CoLM_TimeManager.monthday2julian(p_year, p_month, p_day)

        # Assigning values to date arrays
        sdate = CoLM_TimeManager.Timestamp(s_year, s_julian, s_seconds)
        edate = CoLM_TimeManager.Timestamp(e_year, e_julian, e_seconds)
        pdate = CoLM_TimeManager.Timestamp(p_year, p_julian, p_seconds)

        global_cache.var_global = CoLM_Vars_Global()
        srfdata = CoLM_SingleSrfdata()
        fsrfdata = os.path.join(dir_landdata, 'srfdata.nc')

        plat_system = sys.platform
        if 'win' in plat_system:
            fsrfdata = utils.linux_to_windows_path(fsrfdata)
        if global_cache.nl_colm_default['SinglePoint']:
            if not global_cache.nl_colm_default['URBAN_MODEL']:
                srfdata.read_surface_data_single(fsrfdata, mksrfdata=False)
            else:
                srfdata.read_urban_surface_data_single(fsrfdata, mksrfdata=False, mkrun=True)

        soilwater = Hydro_SoilWater(global_cache.nl_colm_default)
        global_cache.const_lc = CoLM_Const_LC()
        global_cache.const_physical = CoLM_Const_Physical()
        global_cache.pixel = Pixel_type()
        global_cache.gblock = Block_type(srfdata.SITE_lon_location, srfdata.SITE_lat_location)
        global_cache.pixel.load_from_file(dir_landdata)
        global_cache.gblock.load_from_file(dir_landdata)

        # Handling conditional assignment for lc_year
        lc_year = s_year if global_cache.nl_colm_default['LULCC'] else global_cache.nl_colm_default['DEF_LC_YEAR']

        global_cache.mesh = Mesh()
        CoLM_SrfdataRestart.mesh_load_from_file(dir_landdata, lc_year)

        landelm = CoLM_LandElm.get_land_elm()
        landelm, global_cache.numelm = CoLM_SrfdataRestart.pixelset_load_from_file(dir_landdata, 'landelm', landelm,
                                                                                   lc_year)

        landhru = None
        if global_cache.nl_colm_default['CATCHMENT']:
            landhru = CoLM_LandHRU(landelm)
            landhru, global_cache.numhru = CoLM_SrfdataRestart.pixelset_load_from_file(dir_landdata, 'landhru', landhru,
                                                                                       lc_year)

        global_cache.landpatch = CoLM_LandPatch()
        global_cache.landpatch.landpatch, global_cache.landpatch.numpatch = CoLM_SrfdataRestart.pixelset_load_from_file(
            dir_landdata, 'landpatch', global_cache.landpatch.landpatch, lc_year)

        landpft = None
        if global_cache.nl_colm_default['LULC_IGBP_PFT'] or global_cache.nl_colm_default['LULC_IGBP_PC']:
            landpft = CoLM_LandPFT()
            landpft, numpft = CoLM_SrfdataRestart.pixelset_load_from_file(dir_landdata, 'landpft', landpft, lc_year)
            landpft.map_patch_to_pft()

        landcrop = None
        if global_cache.nl_colm_default['CROP']:
            landcrop = CoLM_LandCrop(srfdata)

        if global_cache.nl_colm_default['UNSTRUCTURED'] or global_cache.nl_colm_default['CATCHMENT']:
            ev = CoLM_ElmVector()
            ev.elm_vector_init(landelm, global_cache.landpatch, landcrop)
            if global_cache.nl_colm_default['CATCHMENT']:
                pass
                # hv = CoLM_HruVector(nl_colm, mpi)
                # hv.hru_vector_init()

        sdate = CoLM_TimeManager.adj2end(sdate)
        edate = CoLM_TimeManager.adj2end(edate)
        pdate = CoLM_TimeManager.adj2end(pdate)

        ststamp = copy.copy(sdate)
        etstamp = copy.copy(edate)
        ptstamp = copy.copy(pdate)

        # date in beginning style
        jdate = CoLM_TimeManager.adj2begin(copy.copy(sdate))

        if ptstamp <= ststamp:
            spinup_repeat = 0
        else:
            spinup_repeat = max(0, spinup_repeat)

        global_cache.VTI = Vars_TimeInvariants()
        global_cache.VTV = Vars_TimeVariables()

        global_cache.VTI.read_time_invariants(lc_year, casename, dir_restart, global_cache.gblock)

        # Read in the model time varying data (model state variables)
        global_cache.VTV.read_time_variables(jdate, lc_year, casename, dir_restart)

        # Read in SNICAR optical and aging parameters
        ssnicar = CoLM_SnowSnicar()
        ssnicar.snowOptics_init()  # SNICAR optical parameters
        ssnicar.snowAge_init()  # SNICAR aging parameters

        # ----------------------------------------------------------------------
        doalb = True
        dolai = True
        dosst = False

        # Initialize meteorological forcing data module
        if global_cache.nl_colm_default['CROP']:
            global_cache.land_builder.dataset_forcing.forcing_init(deltim, ststamp, lc_year, landelm,
                                                                   global_cache.VTI.patchtype, landcrop.pctshrpch)
        else:
            global_cache.land_builder.dataset_forcing.forcing_init(deltim, ststamp, lc_year, landelm,
                                                                   global_cache.VTI.patchtype, None)

        # Initialize history data module
        varaccfluxes = CoLM_Vars_1DAccFluxes()
        histgrid = None
        if global_cache.nl_colm_default['CROP']:
            histgrid = CoLM_Hist.hist_init(landelm, global_cache.land_builder.dataset_forcing.gforc, landcrop.pctshrpch,
                                           varaccfluxes)
        else:
            histgrid = CoLM_Hist.hist_init(landelm, global_cache.land_builder.dataset_forcing.gforc, None, varaccfluxes)

        varfluxes = CoLM_Vars_1DFluxes()
        varfluxes.allocate_1D_Fluxes()

        aerosol = None

        # Initialize aerosol deposition forcing data
        if global_cache.nl_colm_default['DEF_Aerosol_Readin']:
            aerosol = CoLM_Aerosol()
            aerosol.AerosolDepInit()

        # catch_laterflow = None
        # Initialize lateral flow if defined
        if global_cache.nl_colm_default['CatchLateralFlow']:
            pass
            # catch_laterflow = CoLM_Catch_LateralFlow(nl_colm, mpi, landpatch, mesh, pixel)
            # catch_laterflow.lateral_flow_init(lc_year)

        # ======================================================================
        # begin time stepping loop
        # ======================================================================

        istep = 1
        istep_spinup = 1
        idate = copy.copy(sdate)
        itstamp = ststamp

        end_spinup_time = np.zeros(4, dtype=int)
        end_run_time = np.zeros(4, dtype=int)
        # spinup_repeat_print = spinup_repeat

        count_train = 0
        avg_loss = 0.0

        global_cache.list_patch_resistance = np.full(global_cache.landpatch.numpatch, False)
        logits_lists_ai = torch.zeros(global_cache.landpatch.numpatch)
        logits_lists_ph = torch.zeros(global_cache.landpatch.numpatch)
        time_ = 86400 // deltim  # 3600一个时间片，一天共24个时间片

        global_cache.device = torch.device(global_cache.cfg.device)

        if global_cache.is_pretrain:
            state_dict = torch.load('./output/iter_<built-in function iter>/model14400FFF.pth',
                                    map_location=global_cache.device)
            global_cache.land_builder.model_.load_state_dict(state_dict, strict=True)

        global_cache.land_builder.model_.to(global_cache.device)

        if global_cache.is_ai and not global_cache.is_val:
            global_cache.land_builder.model_.train()
        elif global_cache.is_ai and global_cache.is_val:
            global_cache.land_builder.model_.eval()

        global_cache.list_patch_resistance = read_bool_mask_from_txt('./output/isresis.txt')
        while itstamp < etstamp:
            start_time1 = time.time()
            year_p, jday_p = jdate.year, jdate.day
            month_p, mday_p = CoLM_TimeManager.julian2monthday(year_p, jday_p)
            end_run_time[:] = [year_p, month_p, mday_p, jdate.sec]

            # if month_p == 2:
            #     ii = 12

            if jdate.sec == deltim:
                logits_lists_ai = torch.zeros(global_cache.landpatch.numpatch)
                logits_lists_ph[:] = 0

            if mpi.p_is_master:
                if itstamp < ptstamp:
                    global_cache.logger.info(
                        f"TIMESTEP = {istep_spinup} | DATE = {year_p}-{month_p}-{mday_p}-{jdate.sec} Spinup ({spinup_repeat} repeat left)")
                    end_spinup_time[:] = [year_p, month_p, mday_p, jdate.sec]
                    istep_spinup += 1
                else:
                    global_cache.logger.info(f"TIMESTEP = {istep} | DATE = {year_p}-{month_p}-{mday_p}-{jdate.sec}")
                    if jdate.sec == 86400:
                        global_cache.logger.info(f"TIMESTEP = {istep} | DATE = {year_p}-{month_p}-{mday_p}-{jdate.sec}")

            Julian_8day_p = int((CoLM_TimeManager.calendarday_date(jdate) - 1) // 8 * 8 + 1)

            # Read in the meteorological forcing
            # global_cache.land_builder.dataset_forcing.read_forcing(jdate, dir_forcing, global_cache.const_physical.rgas)
            # Read in aerosol deposition forcing data
            # if global_cache.nl_colm_default['DEF_Aerosol_Readin']:
            #     aerosol.AerosolDepReadin(jdate)

            # Calendar for NEXT time step
            idate = CoLM_TimeManager.ticktime(deltim, idate)
            itstamp += int(deltim)
            jdate = copy.copy(idate)
            jdate = CoLM_TimeManager.adj2begin(jdate)

            month, mday = CoLM_TimeManager.julian2monthday(jdate.year, jdate.day)


            if jdate.sec % 86400 == 0:  # 一天结束，获取一天的通量，进行深度学习训练
                count_train += 1
                if count_train <= global_cache.cfg.max_epoch:

                    obs = global_cache.land_builder.dataset_obs.getdata(itstamp)
                    grid = global_cache.land_builder.dataset_forcing.getforcinggird()
                    obs = obs2Grid(obs, grid)

                    name_file = str(count_train) + "output_"

                    # mask_obs_non = ~np.isnan(obs)
                    # mask_patch = global_cache.VTI.patchtype < 3
                    # mask_final = np.logical_and(mask_obs_non, mask_patch)
                    # mask_final = np.logical_and(mask_final, global_cache.list_patch_resistance)

                    obs = obs[global_cache.list_patch_resistance]
                    count_index = len(obs)

                    # if month_p == 12 and mday_p == 31:
                    ncio_write_out(obs, obs, obs, name_file)



            # Get leaf area index
            if global_cache.nl_colm_default['DYN_PHENOLOGY']:
                pass
            else:
                if global_cache.nl_colm_default['DEF_LAI_CHANGE_YEARLY']:
                    lai_year = jdate[0]
                else:
                    lai_year = global_cache.nl_colm_default['DEF_LC_YEAR']

                if global_cache.nl_colm_default['DEF_LAI_MONTHLY']:
                    if itstamp < etstamp and month != month_p:
                        # LAI_readin(lai_year, month, dir_landdata)
                        LAI_readin(lai_year, time, dir_landdata, srfdata)
                else:
                    Julian_8day = (CoLM_TimeManager.calendarday_date(jdate) - 1) // 8 * 8 + 1
                    if itstamp < etstamp and Julian_8day != Julian_8day_p:
                        LAI_readin(jdate[0], Julian_8day, dir_landdata, srfdata)
                        # or depend on DEF_LAI_CHANGE_YEARLY namelist
                        # LAI_readin(lai_year, Julian_8day, dir_landdata)

            if global_cache.VTV.save_to_restart(idate, deltim, itstamp, ptstamp):
                if global_cache.nl_colm_default['LULCC']:
                    global_cache.VTV.WRITE_TimeVariables(jdate, jdate[0], casename, dir_restart)
                else:
                    global_cache.VTV.WRITE_TimeVariables(jdate, lc_year, casename, dir_restart)

            if global_cache.nl_colm_default['RangeCheck']:
                global_cache.VTV.check_TimeVariables()

            if global_cache.nl_colm_default['CoLMDEBUG']:
                soilwater.print_VSF_iteration_stat_info(mpi)

            end_time = time.time()
            execution_time = end_time - start_time1
            time_used = (end_time - start_time)
            if time_used >= 3600:
                global_cache.logger.info(
                    f"Time elapsed: {time_used // 3600:.2f} hours {time_used % 3600 // 60:.2f} minutes {time_used % 60:.2f} seconds. Step: {execution_time:.2f} s")
            elif time_used >= 60:
                global_cache.logger.info(
                    f"Time elapsed: {time_used // 60:.2f} minutes {time_used % 60:.2f} seconds. Step: {execution_time:.2f} s")
            else:
                global_cache.logger.info(f"Time elapsed: {time_used:.2f} seconds. Step: {execution_time:.2f} s")

            if spinup_repeat > 1 and ptstamp <= itstamp:
                spinup_repeat -= 1
                idate = sdate
                jdate = sdate
                itstamp = ststamp
                jdate = CoLM_TimeManager.adj2begin(jdate)
                global_cache.land_builder.dataset_forcing.forcing_reset()

            istep += 1

        global_cache.VTI.deallocate_TimeInvariants()
        global_cache.VTV.deallocate_TimeVariables()
        varfluxes.deallocate_1D_Fluxes()

        if global_cache.nl_colm_default['CatchLateralFlow']:
            pass
            # catch_laterflow.lateral_flow_final()

        del global_cache.land_builder

        CoLM_Hist.hist_final(varaccfluxes)

        if global_cache.nl_colm_default['DataAssimilation']:
            pass
            # final_DataAssimilation()

        global_cache.logger.info_important("CoLM Execution Completed.")
        # Format strings for printing
        global_cache.logger.info(
            f"Finish sipnup time step = {istep_spinup - 1} | DATE = {end_spinup_time[0]}-{end_spinup_time[1]}-{end_spinup_time[2]}-{end_spinup_time[3]}: {global_cache.nl_colm_default['DEF_simulation_time%spinup_repeat']} (repeat)")
        global_cache.logger.info(
            f"Finish time step = {istep - 1} | DATE = {end_run_time[0]}-{end_run_time[1]}-{end_run_time[2]}-{end_run_time[3]}")

        time_hour = int(time_used // 3600)
        time_minute = int((time_used % 3600) // 60)
        time_second = time_used % 60
        global_cache.logger.info(
            f"All time elapsed: {time_hour} hours {time_minute} minutes {time_second:.2f} seconds.")

    except KeyError as e:
        global_cache.logger.error(str(e))


def obs2Grid(var_obs, grid):
    # result = []
    gdata = BlockData(global_cache.gblock.nxblk, global_cache.gblock.nyblk)
    # obs= np.zeros(global_cache.landpatch.numpatch, dtype=np.float64)

    for iblkme in range(global_cache.gblock.nblkme):
        iblk = global_cache.gblock.xblkme[iblkme]
        jblk = global_cache.gblock.yblkme[iblkme]

        start3 = [grid.xdsp[iblk], grid.ydsp[jblk]]
        count3 = [min(grid.xcnt[iblk], grid.nlon - grid.xdsp[iblk]), grid.ycnt[jblk]]
        gdata.blk[iblk, jblk].val = var_obs[start3[1]: start3[1] + count3[0], start3[0]: start3[0] + count3[1]]

    obs = global_cache.land_builder.dataset_forcing.mg2p_forc.map_aweighted(gdata)
    return obs


def loss_computation(logits_list, labels, losses):
    # print(labels.shape)
    check_logits_losses(logits_list, losses)

    loss_list = []
    for i in range(len(logits_list)):
        logits = logits_list[i]
        # print(logits.shape,labels.shape)
        loss_i = losses['types'][i]
        coef_i = losses['coef'][i]
        loss_list.append(coef_i * loss_i(logits, labels))
    return loss_list


def check_logits_losses(logits_list, losses):
    len_logits = len(logits_list)
    len_losses = len(losses['types'])
    # print('loss len',len_logits,len_losses)
    if len_logits != len_losses:
        raise RuntimeError(
            'The length of logits_list should equal to the types of loss config: {} != {}.'
            .format(len_logits, len_losses))


def read_bool_mask_from_txt(file_path):
    """
    从txt文件读取布尔数组，还原为原形状的bool类型ndarray

    参数:
    file_path: 输入文件路径

    返回:
    bool_array: 还原后的bool类型ndarray，形状与写入时一致

    异常处理:
    - 处理文件不存在
    - 处理文件内容格式错误/形状不匹配
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            # 读取所有行，去除空白行
            lines = [line.strip() for line in f.readlines() if line.strip()]

        if len(lines) < 2:
            raise ValueError("文件格式错误：必须包含形状行和数据行")

        # 第一行：解析数组形状
        shape_str = lines[0].split(',')
        try:
            shape = tuple(map(int, shape_str))
        except ValueError:
            raise ValueError(f"形状行解析失败，内容为: {lines[0]}，需为整数逗号分隔")

        # 第二行：解析展平的0/1数据，还原为bool数组
        data_str = lines[1].split(',')
        # 过滤空字符串（避免文件末尾换行/空格导致的空值）
        data_str = [s for s in data_str if s.strip()]

        # 转换为int数组后再转bool
        try:
            flat_array = np.array(data_str, dtype=np.int8)
        except ValueError:
            raise ValueError("数据行包含非数字字符，仅支持0/1")

        # 校验数据长度与形状匹配
        expected_length = np.prod(shape)
        if len(flat_array) != expected_length:
            raise ValueError(f"数据长度不匹配：预期 {expected_length} 个值，实际 {len(flat_array)} 个值")

        # 还原为bool数组并重塑形状
        bool_array = (flat_array == 1).astype(np.bool_)
        bool_array = bool_array.reshape(shape)

        print(f"从文件读取布尔数组完成")
        print(f"还原后数组形状: {bool_array.shape}, 数据类型: {bool_array.dtype}")
        return bool_array

    except FileNotFoundError:
        raise FileNotFoundError(f"文件不存在: {file_path}")
    except Exception as e:
        raise IOError(f"读取文件失败: {str(e)}")