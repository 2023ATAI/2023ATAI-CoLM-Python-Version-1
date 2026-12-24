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
        landelm, global_cache.numelm = CoLM_SrfdataRestart.pixelset_load_from_file(dir_landdata, 'landelm', landelm, lc_year)

        landhru = None
        if global_cache.nl_colm_default['CATCHMENT']:
            landhru = CoLM_LandHRU(landelm)
            landhru, global_cache.numhru = CoLM_SrfdataRestart.pixelset_load_from_file(dir_landdata, 'landhru', landhru, lc_year)

        global_cache.landpatch = CoLM_LandPatch()
        global_cache.landpatch.landpatch, global_cache.landpatch.numpatch = CoLM_SrfdataRestart.pixelset_load_from_file(dir_landdata, 'landpatch', global_cache.landpatch.landpatch, lc_year)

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
            global_cache.land_builder.dataset_forcing.forcing_init(deltim, ststamp, lc_year, landelm, global_cache.VTI.patchtype, landcrop.pctshrpch)
        else:
            global_cache.land_builder.dataset_forcing.forcing_init(deltim, ststamp, lc_year, landelm, global_cache.VTI.patchtype, None)

        # Initialize history data module
        varaccfluxes = CoLM_Vars_1DAccFluxes()
        histgrid = CoLM_Hist.hist_init(landelm, global_cache.land_builder.dataset_forcing.gforc, varaccfluxes)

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

        global_cache.device = torch.device(global_cache.cfg.device)

        global_cache.list_patch_resistance = np.full(global_cache.landpatch.numpatch,False)
        # AI 预测累积量须放在模型所在设备上, 否则与 CoLMDRIVER 返回的 logits_list (cuda) 相加报设备不一致
        logits_lists_ai = torch.zeros(global_cache.landpatch.numpatch, device=global_cache.device)
        logits_lists_ph = torch.zeros(global_cache.landpatch.numpatch)
        time_ = 86400//deltim  # 3600一个时间片，一天共24个时间片
        
        if global_cache.is_pretrain:
            state_dict = torch.load('./output_128_train_3600/iter_/model.pth', map_location=global_cache.device)
            global_cache.land_builder.model_.load_state_dict(state_dict, strict=True)

        global_cache.land_builder.model_.to(global_cache.device)

        if global_cache.is_ai and not global_cache.is_val:
            global_cache.land_builder.model_.train()
        elif global_cache.is_ai and global_cache.is_val:
            global_cache.land_builder.model_.eval()


        while itstamp < etstamp:
            global_cache.list_patch_resistance[:] = False
            start_time1 = time.time()
            year_p, jday_p = jdate.year, jdate.day
            month_p, mday_p = CoLM_TimeManager.julian2monthday(year_p, jday_p)
            end_run_time[:] = [year_p, month_p, mday_p, jdate.sec]

            if jdate.sec == deltim:
                # 每天第一个时间步：重置日累积量
                logits_lists_ai = torch.zeros(global_cache.landpatch.numpatch, device=global_cache.device)
                logits_lists_ph[:] = 0
                global_cache.list_patch_resistance[:] = True
                # 记录每日时间步计数
                global_cache.day_step_count = 0

            if itstamp < ptstamp:
                global_cache.logger.info(
                    f"TIMESTEP = {istep_spinup} | DATE = {year_p}-{month_p}-{mday_p}-{jdate.sec} Spinup ({spinup_repeat} repeat left)")
                end_spinup_time[:] = [year_p, month_p, mday_p, jdate.sec]
                istep_spinup += 1
            else:
                global_cache.logger.info(f"TIMESTEP = {istep} | DATE = {year_p}-{month_p}-{mday_p}-{jdate.sec}")

            Julian_8day_p = int((CoLM_TimeManager.calendarday_date(jdate) - 1) // 8 * 8 + 1)

            # Read in the meteorological forcing
            global_cache.land_builder.dataset_forcing.read_forcing(jdate, dir_forcing, global_cache.const_physical.rgas)
            # Read in aerosol deposition forcing data
            if global_cache.nl_colm_default['DEF_Aerosol_Readin']:
                aerosol.AerosolDepReadin(jdate)

            # Calendar for NEXT time step
            idate = CoLM_TimeManager.ticktime(deltim, idate)
            itstamp += int(deltim)
            jdate = copy.copy(idate)
            jdate = CoLM_TimeManager.adj2begin(jdate)

            month, mday = CoLM_TimeManager.julian2monthday(jdate.year, jdate.day)

            if global_cache.nl_colm_default['BGC']:
                nitrif = CoLM_NitrifData(global_cache.nl_colm_default, idate, global_cache.landpatch, global_cache.gblock, mpi, global_cache.var_global.nl_soil, global_cache.VTI.patchclass)

                if global_cache.nl_colm_default['DEF_USE_NITRIF']:
                    if month != month_p:
                        nitrif.update_nitrif_data(month)

                ndepdata = CoLM_NdepData(global_cache.nl_colm_default, mpi, global_cache.landpatch, global_cache.gblock, global_cache.VTI.patchclass)

                if global_cache.nl_colm_default['DEF_NDEP_FREQUENCY'] == 1:
                    if jdate[0] != year_p:
                        ndepdata.update_ndep_data_annually(idate.year, iswrite=True)
                elif global_cache.nl_colm_default['DEF_NDEP_FREQUENCY'] == 2:
                    if jdate[0] != year_p or month != month_p:
                        ndepdata.update_ndep_data_monthly(jdate.year, month, iswrite=True)
                else:
                    global_cache.logger.error(f"ERROR: DEF_NDEP_FREQUENCY should be only 1-2, Current is: {global_cache.nl_colm_default['DEF_NDEP_FREQUENCY']}")
                    # CoLM_stop()

            cama_var = None

            # Call colm driver
            if mpi.p_is_worker:
                logits_list = CoLMDRIVER(landpft, cama_var, idate, deltim, dolai, doalb, dosst, varfluxes)

                global_cache.day_step_count += 1
                # 累加每日所有时间步的潜热通量，而非只取最后一步
                # 显式对齐设备: 防止 logits_list 中混入 CPU 张量导致 add 报设备不一致
                logits_lists_ai = logits_lists_ai.to(global_cache.device) + logits_list.to(global_cache.device)
                logits_lists_ph = logits_lists_ph + torch.as_tensor(varfluxes.lfevpa, device=logits_lists_ph.device)

            if global_cache.nl_colm_default['CatchLateralFlow']:
                pass
                # catch_laterflow.lateral_flow(deltim)

            if global_cache.nl_colm_default['DataAssimilation']:
                pass
                # do_DataAssimilation(idate, deltim)

            # Write out the model variables for restart run and the history file
            pres = CoLM_Hist.hist_out(varaccfluxes, varfluxes, idate, deltim, itstamp, etstamp, ptstamp, dir_hist, casename, histgrid)

            if jdate.sec %86400==0 and global_cache.is_ai: #一天结束，获取一天的通量，进行深度学习训练
                count_train += 1
                if global_cache.is_train and count_train<= global_cache.cfg.max_epoch:

                    obs = global_cache.land_builder.dataset_obs.getdata(itstamp)
                    grid = global_cache.land_builder.dataset_forcing.getforcinggird()
                    obs = obs2Grid(obs, grid)

                    name_file = str(count_train) + "output_"

                    mask_obs_non = ~np.isnan(obs)
                    mask_patch = global_cache.VTI.patchtype < 3
                    mask_final = np.logical_and(mask_obs_non, mask_patch)
                    mask_final = np.logical_and(mask_final, global_cache.list_patch_resistance)
                    # write_bool_mask_to_txt(mask_final)

                    obs = obs[mask_final]
                    count_index = len(obs)

                    # 日平均潜热通量 = 日累积 / 日时间步数
                    n_steps_today = global_cache.day_step_count if global_cache.day_step_count > 0 else time_
                    temp_logits_lists_ai = (logits_lists_ai[mask_final] / n_steps_today).unsqueeze(0).to(global_cache.device)
                    temp_logits_lists_ph = logits_lists_ph[mask_final] / n_steps_today

                    # if month_p == 12 and mday_p == 31:
                    ncio_write_out(temp_logits_lists_ai.detach().cpu().numpy()[0], temp_logits_lists_ph, obs, name_file)
                    obs = torch.tensor(obs).to(global_cache.device)

                    if global_cache.is_val:
                        with torch.no_grad():
                            loss_list = loss_computation(
                                logits_list=temp_logits_lists_ai,
                                labels=obs,
                                losses=global_cache.land_builder.loss_function)
                            # loss = sum(loss_list)
                    else:
                        # 主损失: AI预测 vs GLEAM观测
                        loss_list = loss_computation(
                            logits_list=temp_logits_lists_ai,
                            labels=obs,
                            losses=global_cache.land_builder.loss_function)
                        
                        # 物理一致性正则化: 惩罚AI预测与物理模型预测的过大偏差
                        # 使用 Huber Loss 对异常值更鲁棒
                        # 注: temp_logits_lists_ph 已是 1D Tensor (torch.zeros 累积 + 布尔掩码索引),
                        # torch.stack 只接受 Tensor 序列, 直接 clone 即可。
                        temp_logits_ph_tensor = temp_logits_lists_ph.clone().float().to(global_cache.device)
                        physics_loss = torch.nn.functional.huber_loss(
                            temp_logits_lists_ai.squeeze(0), 
                            temp_logits_ph_tensor, 
                            delta=5.0  # W/m² 量级
                        )
                        # 物理损失权重: 0.1 开始，防止过度约束
                        lambda_physics = 0.1
                        total_loss = loss_list[0] + lambda_physics * physics_loss
                        
                        # 防御: 若当日所有 patch 均无梯度(如全部命中缺测/无模型分支),
                        # 日累积 logits 无 grad_fn, backward 会抛异常。此时跳过本次
                        # 优化, 保证长时间训练流程不中断。
                        if total_loss.requires_grad:
                            global_cache.land_builder.optimizer.zero_grad()
                            total_loss.backward()
                            global_cache.land_builder.optimizer.step()
                        else:
                            global_cache.logger.warning(
                                "[TRAIN] epoch {}: total_loss 无梯度(requires_grad=False), "
                                "mask 有效 patch={}, 跳过本次优化。".format(count_train, count_index))


                    avg_loss_log = loss_list[0].item()/count_index
                    avg_physics_log = physics_loss.item() if not global_cache.is_val else 0.0
                    del obs, temp_logits_lists_ai, temp_logits_lists_ph

                    global_cache.logger.info_important("[TRAIN] epoch : {}, patch total:{}, obs_loss: {:.4f}, phys_loss: {:.4f}"
                        .format(count_train, global_cache.landpatch.numpatch, avg_loss_log, avg_physics_log))

                    # logits_lists.zero_()
                    if not global_cache.is_val:
                        if itstamp.day % global_cache.cfg.save_interval == 0 or count_train == global_cache.cfg.max_epoch:
                            current_save_dir = os.path.join(global_cache.cfg.dir_work, "iter_")#add epoch
                            if not os.path.isdir(current_save_dir):
                                os.makedirs(current_save_dir)
                            torch.save(global_cache.land_builder.model_.state_dict(),
                                        os.path.join(current_save_dir, 'model.pth'))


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
                global_cache.logger.info(f"Time elapsed: {time_used // 3600:.2f} hours {time_used % 3600 // 60:.2f} minutes {time_used % 60:.2f} seconds. Step: {execution_time:.2f} s")
            elif time_used >= 60:
                global_cache.logger.info(f"Time elapsed: {time_used // 60:.2f} minutes {time_used % 60:.2f} seconds. Step: {execution_time:.2f} s" )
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
        global_cache.logger.info(f"Finish sipnup time step = {istep_spinup - 1} | DATE = {end_spinup_time[0]}-{end_spinup_time[1]}-{end_spinup_time[2]}-{end_spinup_time[3]}: {global_cache.nl_colm_default['DEF_simulation_time%spinup_repeat']} (repeat)")
        global_cache.logger.info(f"Finish time step = {istep - 1} | DATE = {end_run_time[0]}-{end_run_time[1]}-{end_run_time[2]}-{end_run_time[3]}")

        time_hour = int(time_used // 3600)
        time_minute = int((time_used % 3600) // 60)
        time_second = time_used % 60
        global_cache.logger.info(f"All time elapsed: {time_hour} hours {time_minute} minutes {time_second:.2f} seconds.")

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
        # if count3[1] == 8:
        #     gdata.blk[iblk, jblk].val = var_obs[130:140, 580:588]
        # else:
        #     gdata.blk[iblk, jblk].val = var_obs[130:140, 588:590]
        if count3[1] == 8:
            gdata.blk[iblk, jblk].val = var_obs[130:138, 580:590].transpose()
        else:
            gdata.blk[iblk, jblk].val = var_obs[138:140, 580:590].transpose()
        # gdata.blk[iblk, jblk].val = var_obs[start3[1]: start3[1] + count3[0], start3[0]: start3[0] + count3[1]]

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

#测试使用
def write_bool_mask_to_txt(bool_array):
    """
    将布尔类型列表写入txt文件

    参数:
    bool_list: 待写入的bool类型列表 (e.g. [True, False, True, ...])
    file_path: 输出文件路径（如 'mask.txt'）

    异常处理:
    - 检查输入是否为纯布尔列表
    - 处理文件写入权限问题
    """
    # 验证输入类型
    file_path = './output/isresis.txt'
    if not isinstance(bool_array, np.ndarray):
        raise TypeError("输入必须是numpy.ndarray类型，而非list或其他类型")
    if bool_array.dtype != np.bool_:
        raise ValueError(f"数组类型必须是bool，当前为 {bool_array.dtype}")

        # 记录数组形状（用于读取时还原），先写入第一行；再将数组展平为1D写入
    shape = bool_array.shape
    # 布尔值转0/1（文本存储兼容），展平为1维数组
    flat_array = bool_array.flatten().astype(np.int8)

    try:
        with open(file_path, 'w', encoding='utf-8') as f:
            # 第一行写入数组形状（用逗号分隔），第二行写入展平后的0/1值
            f.write(','.join(map(str, shape)) + '\n')
            f.write(','.join(map(str, flat_array)))
        print(f"布尔数组已成功写入: {file_path}")
        print(f"写入数组形状: {shape}, 数据类型: bool")
    except Exception as e:
        raise IOError(f"写入文件失败: {str(e)}")
