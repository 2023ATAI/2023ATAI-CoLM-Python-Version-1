# Copyright (c) 2024 ATAI-ccsfu Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import numpy as np
import copy
from datetime import datetime
import math
from collections import deque
from .dataset import  DatasetBase
from ..core import CoLM_NetCDFBlock
from ..core.CoLM_DataType import DataType
from ..core.CoLM_UserSpecifiedForcing import UserSpecifiedForcing
from ..core import CoLM_TimeManager
from ..core.CoLM_Vars_1DForcing import CoLM_Vars_1DForcing
from ..core.CoLM_Vars_2DForcing import CoLM_Vars_2DForcing
from ..core import CoLM_OrbCoszen
from ..core import CoLM_RangeCheck
from ..core.CoLM_Grid import Grid_type
from ..core.CoLM_MonthlyinSituCO2MaunaLoa import CoLM_MonthlyinSituCO2MaunaLoa
from ..core.CoLM_Mapping_Grid2Pset import MappingGrid2PSet
from ..core.CoLM_ForcingDownscaling import CoLM_ForcingDownscaling
from ..core import CoLM_NetCDFVectorBlk
from ..utils import global_cache
from ..utils import  factory
from ..core.CoLM_NetCDFSerial import NetCDFFile

@factory.DATASETS.add_component
class DatasetForcingIter(DatasetBase):
    """
    Pass in a custom dataset that conforms to the format.

    Args:
        |-- dataset_root (str): The dataset directory.
        |-- mode (str, optional): which part of dataset to use. it is one of ('train', 'val', 'test'). 
            The physical process adopts the test modeDefault: 'test'.
        |-- train_path (str, optional): The train dataset file. When mode is 'train', train_path is necessary.
        |-- val_path (str. optional): The evaluation dataset file. When mode is 'val', val_path is necessary.
            The contents is the same as train_path
        |-- test_path (str, optional): The test dataset file. When mode is 'test', test_path is necessary.
            The contents of train_path file are as follow:
            —————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————
            |SiteName| obs_Syear|obs_Eyear |Source|           filename            |Run_Flag|IGBP_CLASS| z_T | z_U | dt |C3| D0 |rss_v|g_min_c|Kr |  dl |z0_soil|Km | cd |use_Syear| use_Eyear|       lon        |          lat      |
            |————————|——————————|——————————|——————|———————————————————————————————|————————|——————————|—————|—————|————|——|————|—————|———————|———|—————|———————|———|————|—————————|——————————|——————————————————|———————————————————|
            | AU-DaP |   2009   |  2012    |OzFlux|AU-DaP_2009-2012_OzFlux_Flux.nc|   1    |   10     |-9999|-9999|3600|1 |0.25|  1  |  0.4  |0.6|0.068| 0.01  |2.5| 0.1|   2009  |   2012   |131.31809997558594|-14.063300132751465|
            —————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————————

        Examples:
    """

    def __init__(self, is_step=False, len_step=6):
        self.userForcing = UserSpecifiedForcing(global_cache.nl_colm_default['DEF_USE_CBL_HEIGHT'])
        
        super().__init__(self.userForcing.dir_forcing, is_step, len_step)
        self.deque_forcing = deque(maxlen=len_step) #varforcing1 一共len_step个,尾部增加（最新）,头部删除保持len_step个
        
        self.gforc = Grid_type()#调整nlcom和gblock
        self.datatype = DataType()#调整nlcom和gblock
        self.co2 = CoLM_MonthlyinSituCO2MaunaLoa()
        self.downscaling = CoLM_ForcingDownscaling()
        self.mg2p_forc = MappingGrid2PSet()  # spatial_mapping_type 
        self.netfile = NetCDFFile()

    def forcing_init(self, deltatime, ststamp, lc_year, landelm, patchtype, pctshrpch=None):        
        global_cache.logger.info("Init Forcing...")
        # self.varforcing1 = CoLM_Vars_1DForcing()

        # 初始化每月的CO2浓度数据，使用默认的SSP情景
        self.co2.init_monthly_co2_mlo()

        # Set the time interval for forcing data
        self.deltim_int = int(deltatime)
        
        # Initialize lists to store lower and upper boundary timestamps for each variable
        self.tstamp_LB = []
        self.tstamp_UB = []

        # Create Timestamp objects for lower and upper boundary timestamps for each variable
        for _ in range(self.userForcing.NVAR):
            self.tstamp_LB.append(CoLM_TimeManager.Timestamp(-1, -1, -1))
            self.tstamp_UB.append(CoLM_TimeManager.Timestamp(-1, -1, -1))

        # Extract year, day, and second from the start timestamp
        idate = [ststamp.year, ststamp.day, ststamp.sec]

        # Read latitude and longitude data from forcing files
        self.metread_latlon(idate)

        # If the current process is responsible for I/O operations
        # Initialize lists to store forcing data for current, lower boundary, and upper boundary timestamps            
        self.forcn_LB = []
        self.forcn_UB = []

        # Allocate block data for each variable and store in the respective lists
        for ivar in range(self.userForcing.NVAR):
            forcn_LB_temp = self.datatype.allocate_block_data(self.gforc)
            self.forcn_LB.append(forcn_LB_temp)
            forcn_UB_temp = self.datatype.allocate_block_data(self.gforc)
            self.forcn_UB.append(forcn_UB_temp)

        # Allocate block data for meteorological data and average cosine of solar zenith angle
        self.metdata = self.datatype.allocate_block_data(self.gforc)
        self.avgcos = self.datatype.allocate_block_data(self.gforc)

        # If the forcing data does not have missing values
        if not self.userForcing.has_missing_value:
            # Build the forcing mask for land patches
            self.forcmask = self.mg2p_forc.build(self.gforc, global_cache.landpatch.landpatch, global_cache.mesh.mesh, global_cache.pixel)
            # If downscaling is enabled, build the forcing mask for land elements
            # if global_cache.nl_colm_default['DEF_USE_Forcing_Downscaling']:
            #     self.forcmask_elm = self.mg2p_forc_elm.build(self.gforc, landelm)
        else:
            # If forcing data has missing values, set the lower boundary timestamp and read the forcing data
            year, month, day, time_i = self.setstampLB(ststamp, 0)
            filename = f"{self.userForcing.dir_forcing}{self.userForcing.metfilename(year, month, day, 0)}"
            self.tstamp_LB[0] = CoLM_TimeManager.Timestamp(-1, -1, -1)

            # If the current process is a worker process
            if global_cache.mpi.p_is_worker:
                # Initialize the forcing mask for land patches
                if global_cache.landpatch.numpatch > 0:
                    self.forcmask = np.full(global_cache.landpatch.numpatch, True)
                # If downscaling is enabled, initialize the forcing mask for land elements
                # if global_cache.nl_colm_default['DEF_USE_Forcing_Downscaling']:
                #     if global_cache.numelm > 0:
                #         forcmask_elm = np.full(global_cache.numelm, True)

            # Initialize missing value
            missing_value = None
            # If the current process is the master process, read the missing value attribute from the file
            if global_cache.mpi.p_is_master:
                missing_value = self.netfile.ncio_get_attr(filename, self.userForcing.vname[0], self.userForcing.missing_value_name)

            # Read the forcing data for the specified time and variable
            CoLM_NetCDFBlock.ncio_read_block_time(filename, self.userForcing.vname[0], self.gforc, time_i, self.metdata)

            # Build the forcing mask for land patches using the read data and missing value
            self.forcmask = self.mg2p_forc.build(self.gforc, global_cache.landpatch, self.metdata, missing_value=missing_value, pfilter=self.forcmask)
            # If downscaling is enabled, build the forcing mask for land elements
            # if global_cache.nl_colm_default['DEF_USE_Forcing_Downscaling']:
            #     self.mg2p_forc_elm.build(self.gforc, landelm, self.metdata, missing_value=missing_value, pfilter=forcmask_elm)

        # If downscaling is enabled
        # if global_cache.nl_colm_default['DEF_USE_Forcing_Downscaling']:
        #     # Set the current year and read topography data for land patches
        #     cyear = lc_year
        #     lndname = f"{global_cache.nl_colm_default['DEF_dir_landdata']}/topography/{cyear}/topography_patches.nc"
        #     self.varforcing1.forc_topo = CoLM_NetCDFVectorBlk.ncio_read_vector(lndname, 'topography_patches', global_cache.landpatch,
        #                                                                   self.varforcing1.forc_topo, None)
        #
        #     # If the current process is a worker process
        #     if global_cache.mpi.p_is_worker:
        #         # Build the element-patch mapping for land elements
        #         if global_cache.nl_colm_default['CROP']:
        #             global_cache.landpatch.elm_patch.build(landelm, global_cache.landpatch, use_frac=True, sharedfrac=pctshrpch)
        #         else:
        #             global_cache.landpatch.elm_patch.build(landelm, global_cache.landpatch, use_frac=True)
        #
        #         # Calculate the topography for land elements based on the land patches
        #         self.varforcing1.forc_topo_elm = [
        #             sum(self.varforcing1.forc_topo[istt:iend] * global_cache.landpatch.elm_patch.subfrc[istt:iend])
        #             for istt, iend in zip(global_cache.landpatch.elm_patch.substt, global_cache.landpatch.elm_patch.subend)]
        #
        #         # Identify glacier patches based on patch type
        #         if global_cache.landpatch.numpatch > 0:
        #             self.glacierss = [patchtype[i] == 3 for i in range(global_cache.landpatch.numpatch)]
        
    def metread_latlon(self, idate):
        """Reads latitude and longitude data from forcing files."""
        # Local variables
        lat_in = None
        lon_in = None

        # Assume DEF_forcing and gforc are objects or dictionaries with attributes
        if self.userForcing.dataset == 'POINT' or self.userForcing.dataset == 'CPL7':
            self.gforc.define_by_ndims(360, 180)
        else:
            temp = CoLM_TimeManager.Timestamp(idate[0], idate[1], idate[2])
            year, month, day, time_i = self.setstampLB(temp, 0)
            filename = self.userForcing.dir_forcing + self.userForcing.metfilename(year, month, day, 0)
            self.tstamp_LB[0] = CoLM_TimeManager.Timestamp(-1, -1, -1)

            if self.userForcing.dim2d:
                latxy = self.netfile.ncio_read_bcast_serial(filename, self.userForcing.latname)
                lonxy = self.netfile.ncio_read_bcast_serial(filename, self.userForcing.lonname)

                lat_in = latxy[:, 0]
                lon_in = lonxy[0, :]

                del latxy
                del lonxy
            else:
                lat_in = self.netfile.ncio_read_bcast_serial(filename, self.userForcing.latname)
                lon_in = self.netfile.ncio_read_bcast_serial(filename, self.userForcing.lonname)

            if not self.userForcing.regional:
                self.gforc.define_by_center(lat_in, lon_in)
            else:
                self.gforc.define_by_center(lat_in, lon_in,
                                            south=self.userForcing.regbnd[0],
                                            north=self.userForcing.regbnd[1],
                                            west=self.userForcing.regbnd[2],
                                            east=self.userForcing.regbnd[3])

            del lat_in
            del lon_in

        self.gforc.set_rlon()
        self.gforc.set_rlat()

    def getdata(self, get_type=0):
        # 判断是否ai,ai传处理的,不是返回args的tensor
        if get_type == 0:
            return self.getvarforcing1()
        else:
            return self.getvarforcing1_batch()

    def getforcinggird(self):
        return self.gforc

    def getlen(self):
        return len(self.deque_forcing)

    def read_forcing(self, idate, dir_forcing, rgas):
        varforcing1 = CoLM_Vars_1DForcing()
        varforcing2 = CoLM_Vars_2DForcing(self.gforc)
        forcn = []
        for ivar in range(self.userForcing.NVAR):
            forcn_tmep = self.datatype.allocate_block_data(self.gforc)
            forcn.append(forcn_tmep)

        self.metreadLBUB(idate, dir_forcing)

        id_date = copy.copy(idate)
        mtstamp = id_date
        has_u = True
        has_v = True

        for ivar in range(self.userForcing.NVAR):
            if ivar == 4 and self.userForcing.vname[ivar] == 'None':
                has_u = False
            if ivar == 5 and self.userForcing.vname[ivar] == 'None':
                has_v = False
            if self.userForcing.vname[ivar] == 'None' or self.userForcing.tintalgo[ivar] == 'None':
                continue

            if mtstamp < self.tstamp_LB[ivar] or self.tstamp_UB[ivar] < mtstamp:
                global_cache.logger.error("the data required is out of range! STOP!")

            dtLB = mtstamp - self.tstamp_LB[ivar]
            dtUB = self.tstamp_UB[ivar] - mtstamp

            if self.userForcing.tintalgo[ivar] == 'nearest':
                if dtLB <= dtUB:
                    self.datatype.block_data_copy(self.forcn_LB[ivar], forcn[ivar])
                else:
                    self.datatype.block_data_copy(self.forcn_UB[ivar], forcn[ivar])

            if self.userForcing.tintalgo[ivar] == 'linear':
                if (dtLB + dtUB) > 0:
                    self.datatype.block_data_linear_interp(
                        self.forcn_LB[ivar], dtUB / (dtLB + dtUB),
                        self.forcn_UB[ivar], dtLB / (dtLB + dtUB),
                        forcn[ivar])
                else:
                    self.datatype.block_data_copy(self.forcn_LB[ivar], forcn[ivar])

            if self.userForcing.tintalgo[ivar] == 'coszen':
                for iblkme in range(global_cache.gblock.nblkme):
                    ib = global_cache.gblock.xblkme[iblkme]
                    jb = global_cache.gblock.yblkme[iblkme]

                    for j in range(self.gforc.ycnt[jb]):
                        for i in range(self.gforc.xcnt[ib]):
                            ilat = self.gforc.ydsp[jb] + j + 1
                            ilon = self.gforc.xdsp[ib] + i + 1
                            if ilon + 1> self.gforc.nlon:
                                ilon = ilon - self.gforc.nlon + 1
                            calday = CoLM_TimeManager.calendarday_date(mtstamp)
                            cosz = max(0.001, CoLM_OrbCoszen.orb_coszen(calday, self.gforc.rlon[ilon], self.gforc.rlat[ilat]))
                            forcn[ivar].blk[ib, jb].val[i, j] = cosz / self.avgcos.blk[ib, jb].val[i, j] * self.forcn_LB[ivar].blk[ib, jb].val[i, j]

        # Preprocess for forcing data
        self.userForcing.metpreprocess(self.gforc, forcn)
        forc_xy_solarin = self.datatype.allocate_block_data(self.gforc)
        self.datatype.block_data_copy(forcn[0], varforcing2.forc_xy_t)
        self.datatype.block_data_copy(forcn[1], varforcing2.forc_xy_q)
        self.datatype.block_data_copy(forcn[2], varforcing2.forc_xy_psrf)
        self.datatype.block_data_copy(forcn[2], varforcing2.forc_xy_pbot)
        self.datatype.block_data_copy(forcn[3], varforcing2.forc_xy_prl, sca=2 / 3.0)
        self.datatype.block_data_copy(forcn[3], varforcing2.forc_xy_prc, sca=1 / 3.0)
        self.datatype.block_data_copy(forcn[6], forc_xy_solarin)
        self.datatype.block_data_copy(forcn[7], varforcing2.forc_xy_frl)
        if global_cache.nl_colm_default['DEF_USE_CBL_HEIGHT']:
            self.datatype.block_data_copy(forcn[8], varforcing2.forc_xy_hpbl)

        if has_u and has_v:
            self.datatype.block_data_copy(forcn[4], varforcing2.forc_xy_us)
            self.datatype.block_data_copy(forcn[5], varforcing2.forc_xy_vs)
        elif has_u:
            self.datatype.block_data_copy(forcn[4], varforcing2.forc_xy_us, sca=1 / math.sqrt(2.0))
            self.datatype.block_data_copy(forcn[4], varforcing2.forc_xy_vs, sca=1 / math.sqrt(2.0))
        elif has_v:
            self.datatype.block_data_copy(forcn[5], varforcing2.forc_xy_us, sca=1 / math.sqrt(2.0))
            self.datatype.block_data_copy(forcn[5], varforcing2.forc_xy_vs, sca=1 / math.sqrt(2.0))
        else:
            if self.userForcing.dataset != 'CPL7':
                global_cache.logger.error("At least one of the wind components must be provided! STOP!")

        # Additional processing and mapping
        self.datatype.flush_block_data(varforcing2.forc_xy_hgt_u, self.userForcing.HEIGHT_V)
        self.datatype.flush_block_data(varforcing2.forc_xy_hgt_t, self.userForcing.HEIGHT_T)
        self.datatype.flush_block_data(varforcing2.forc_xy_hgt_q, self.userForcing.HEIGHT_Q)

        if self.userForcing.solarin_all_band:
            if self.userForcing.dataset == 'QIAN':
                for iblkme in range(global_cache.gblock.nblkme):
                    ib = global_cache.gblock.xblkme[iblkme]
                    jb = global_cache.gblock.yblkme[iblkme]
                    # for j in range(self.gforc.ycnt[jb]):
                    #     for i in range(self.gforc.xcnt[ib]):
                    #         hsolar = forc_xy_solarin.blk[ib, jb].val[i, j] * 0.5
                    #         ratio_rvrf = min(0.99, max(0.29548 + 0.00504 * hsolar - 1.4957e-05 * hsolar ** 2 + 1.4881e-08 * hsolar ** 3, 0.01))
                    #         varforcing2.forc_xy_soll.blk[ib, jb].val[i, j] = ratio_rvrf * hsolar
                    #         varforcing2.forc_xy_solld.blk[ib, jb].val[i, j] = (1.0 - ratio_rvrf) * hsolar
                    #         ratio_rvrf = min(0.99, max(0.17639 + 0.00380 * hsolar - 9.0039e-06 * hsolar ** 2 + 8.1351e-09 * hsolar ** 3, 0.01))
                    #         varforcing2.forc_xy_sols.blk[ib, jb].val[i, j] = ratio_rvrf * hsolar
                    #         varforcing2.forc_xy_solsd.blk[ib, jb].val[i, j] = (1.0 - ratio_rvrf) * hsolar

                    solarin_block = forc_xy_solarin.blk[ib, jb].val

                    x_len = self.gforc.xcnt[ib]
                    y_len = self.gforc.ycnt[jb]
                    solarin = solarin_block[:x_len, :y_len]  # shape=(x_len, y_len)
                    hsolar = solarin * 0.5  # 每个元素都乘以0.5，shape=(x_len, y_len)
                    poly1 = 0.29548 + 0.00504 * hsolar - 1.4957e-05 * (hsolar ** 2) + 1.4881e-08 * (hsolar ** 3)
                    ratio_rvrf1 = np.minimum(0.99, np.maximum(0.01, poly1))
                    varforcing2.forc_xy_soll.blk[ib, jb].val[:x_len, :y_len] = ratio_rvrf1 * hsolar
                    varforcing2.forc_xy_solld.blk[ib, jb].val[:x_len, :y_len] = (1.0 - ratio_rvrf1) * hsolar
                    poly2 = 0.17639 + 0.00380 * hsolar - 9.0039e-06 * (hsolar ** 2) + 8.1351e-09 * (hsolar ** 3)
                    ratio_rvrf2 = np.minimum(0.99, np.maximum(0.01, poly2))
                    varforcing2.forc_xy_sols.blk[ib, jb].val[:x_len, :y_len] = ratio_rvrf2 * hsolar
                    varforcing2.forc_xy_solsd.blk[ib, jb].val[:x_len, :y_len] = (1.0 - ratio_rvrf2) * hsolar
                    del solarin_block, x_len,y_len,solarin,hsolar,poly1,ratio_rvrf1,poly2,ratio_rvrf2
            else:
                for iblkme in range(global_cache.gblock.nblkme):
                    ib = global_cache.gblock.xblkme[iblkme]
                    jb = global_cache.gblock.yblkme[iblkme]
                    for j in range(self.gforc.ycnt[jb]):
                        for i in range(self.gforc.xcnt[ib]):
                            ilat = self.gforc.ydsp[jb] + j +1
                            ilon = self.gforc.xdsp[ib] + i +1
                            if ilon + 1 > self.gforc.nlon:
                                ilon = ilon - self.gforc.nlon + 1
                            a = forc_xy_solarin.blk[ib, jb].val[i, j]
                            calday = CoLM_TimeManager.calendarday_date(idate)
                            sunang = CoLM_OrbCoszen.orb_coszen(calday, self.gforc.rlon[ilon], self.gforc.rlat[ilat])
                            cloud = (1160.0 * sunang - a) / (963.0 * sunang)
                            cloud = max(cloud, 0.0)
                            cloud = min(cloud, 1.)
                            cloud = max(0.58, cloud)
                            difrat = 0.0604 / (sunang - 0.0223) + 0.0683
                            if difrat < 0:
                                difrat =0.0
                            if difrat >1.0:
                                difrat=1.0
                            difrat = difrat + (1.0 - difrat) * cloud
                            vnrat = (580.0 - cloud * 464.0) / ((580.0 - cloud * 499.0) + (580.0 - cloud * 464.0))
                            varforcing2.forc_xy_sols.blk[ib, jb].val[i, j] = a * (1.0 - difrat) * vnrat
                            varforcing2.forc_xy_soll.blk[ib, jb].val[i, j] = a * (1.0 - difrat) * (1.0 - vnrat)
                            varforcing2.forc_xy_solsd.blk[ib, jb].val[i, j] = a * difrat * vnrat
                            varforcing2.forc_xy_solld.blk[ib, jb].val[i, j] = a * difrat * (1.0 - vnrat)

        # Get atmosphere CO2 concentration data
        year = idate.year
        month, mday = CoLM_TimeManager.julian2monthday(idate.year, idate.day)
        pco2m = self.co2.get_monthly_co2_mlo(year, month) * 1.e-6
        self.datatype.block_data_copy(varforcing2.forc_xy_pbot, varforcing2.forc_xy_pco2m, sca=pco2m)
        self.datatype.block_data_copy(varforcing2.forc_xy_pbot, varforcing2.forc_xy_po2m, sca=0.209)

        varforcing1.forc_pco2m = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_pco2m)
        varforcing1.forc_po2m = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_po2m)
        varforcing1.forc_us = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_us)
        varforcing1.forc_vs = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_vs)
        varforcing1.forc_psrf = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_psrf)
        varforcing1.forc_sols = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_sols)
        varforcing1.forc_soll = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_soll)
        varforcing1.forc_solsd = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_solsd)
        varforcing1.forc_solld = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_solld)
        varforcing1.forc_hgt_t = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_hgt_t)
        varforcing1.forc_hgt_u = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_hgt_u)
        varforcing1.forc_hgt_q = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_hgt_q)

        if global_cache.nl_colm_default['DEF_USE_CBL_HEIGHT']:
            varforcing1.forc_hpbl = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_hpbl)

        if not global_cache.nl_colm_default['DEF_USE_Forcing_Downscaling']:
            varforcing1.forc_t = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_t)
            varforcing1.forc_q = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_q)
            varforcing1.forc_prc = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_prc)
            varforcing1.forc_prl = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_prl)
            varforcing1.forc_pbot = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_pbot)
            varforcing1.forc_frl = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_frl)

            for npp in range(global_cache.landpatch.numpatch):
                if self.userForcing.has_missing_value and not self.forcmask[npp]:
                    continue

                # Temperature adjustments (nan 免疫: nan 会穿透所有比较, 需显式处理)
                t = varforcing1.forc_t[npp]
                if not (180.0 <= t <= 326.0):
                    if np.isnan(t):
                        t = 288.0
                    elif t > 326.0:
                        t = 326.0
                    else:
                        t = 180.0
                    varforcing1.forc_t[npp] = t
                # 湿度/气压钳制: 置零/缺测格点会使下方 rhoair 计算产生 invalid (nan)
                q = varforcing1.forc_q[npp]
                if not (0.0 <= q <= 0.1):
                    if np.isnan(q):
                        q = 0.01
                    elif q > 0.1:
                        q = 0.1
                    else:
                        q = 0.0
                    varforcing1.forc_q[npp] = q
                if not (40000.0 <= varforcing1.forc_pbot[npp] <= 110000.0):
                    varforcing1.forc_pbot[npp] = 101325.0

                rhoair = (
                        (varforcing1.forc_pbot[npp] - 0.378 * varforcing1.forc_q[npp] * varforcing1.forc_pbot[npp] / ( 0.622 + 0.378 * varforcing1.forc_q[npp])) / (global_cache.const_physical.rgas * varforcing1.forc_t[npp]))
                if not (0.1 <= rhoair <= 2.0):
                    rhoair = 1.16
                varforcing1.forc_rhoair[npp] = rhoair
        else:
            varforcing1.forc_t_elm = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_t)
            varforcing1.forc_q_elm = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_q)
            varforcing1.forc_prc_elm = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_prc)
            varforcing1.forc_prl_elm = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_prl)
            varforcing1.forc_pbot_elm = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_pbot)
            varforcing1.forc_lwrad_elm = self.mg2p_forc.map_aweighted(varforcing2.forc_xy_frl)
            varforcing1.forc_hgt_elm =  self.mg2p_forc.map_aweighted(varforcing2.forc_xy_hgt_t)

            for ne in range(global_cache.numelm):
                if self.userForcing.has_missing_value and not self.forcmask_elm[ne]:
                    continue

                # Temperature adjustments (nan 免疫: nan 会穿透所有比较, 需显式处理)
                t_elm = varforcing1.forc_t_elm[ne]
                if not (180.0 <= t_elm <= 326.0):
                    if np.isnan(t_elm):
                        t_elm = 288.0
                    elif t_elm > 326.0:
                        t_elm = 326.0
                    else:
                        t_elm = 180.0
                    varforcing1.forc_t_elm[ne] = t_elm
                # 湿度/气压钳制: 置零/缺测格点会使下方 rho/th 计算产生 invalid (nan)
                q_elm = varforcing1.forc_q_elm[ne]
                if not (0.0 <= q_elm <= 0.1):
                    if np.isnan(q_elm):
                        q_elm = 0.01
                    elif q_elm > 0.1:
                        q_elm = 0.1
                    else:
                        q_elm = 0.0
                    varforcing1.forc_q_elm[ne] = q_elm
                if not (40000.0 <= varforcing1.forc_pbot_elm[ne] <= 110000.0):
                    varforcing1.forc_pbot_elm[ne] = 101325.0

                rho_elm = (
                        (varforcing1.forc_pbot_elm[ne] - 0.378 * varforcing1.forc_q_elm[ne] *
                            varforcing1.forc_pbot_elm[ne] / (0.622 + 0.378 * varforcing1.forc_q_elm[ne]))
                        / (global_cache.const_physical.rgas * varforcing1.forc_t_elm[ne])
                )
                if not (0.1 <= rho_elm <= 2.0):
                    rho_elm = 1.16
                varforcing1.forc_rho_elm[ne] = rho_elm
                th_elm = varforcing1.forc_t_elm[ne] * (
                        1.e5 / varforcing1.forc_pbot_elm[ne]) ** (self.downscaling.rair / self.downscaling.cpair)
                if not (150.0 <= th_elm <= 400.0):
                    th_elm = 288.0
                varforcing1.forc_th_elm[ne] = th_elm

            forc_t_c, forc_th_c, forc_q_c, forc_pbot_c, forc_rho_c, forc_prc_c, forc_prl_c, forc_lwrad_c, forc_swrad_c, forc_us_c, forc_vs_c = self.downscaling.downscale_forcings(
                global_cache.numelm, global_cache.landpatch.numpatch, global_cache.landpatch.elm_patch.substt, global_cache.landpatch.elm_patch.subend,
                self.glacierss, global_cache.landpatch.elm_patch.subfrc,
                varforcing1.forc_topo_elm, varforcing1.forc_t_elm, varforcing1.forc_th_elm, varforcing1.forc_q_elm,
                varforcing1.forc_pbot_elm,
                varforcing1.forc_rho_elm, varforcing1.forc_prc_elm, varforcing1.forc_prl_elm,
                varforcing1.forc_lwrad_elm, varforcing1.forc_hgt_elm,
                varforcing1.forc_topo, varforcing1.forc_t, varforcing1.forc_th, varforcing1.forc_q,
                varforcing1.forc_pbot,
                varforcing1.forc_rhoair, varforcing1.forc_prc, varforcing1.forc_prl, varforcing1.forc_frl)

        self.deque_forcing.append(copy.copy(varforcing1))

        del forcn

        if global_cache.nl_colm_default['RangeCheck']:
            global_cache.logger.info("TimeStamp:" + str(idate.year) + "_" + str(idate.day) + "_" + str(
                idate.sec) + "  " + 'Checking forcing ...')
            CoLM_RangeCheck.check_vector_data('Forcing us    [m/s]   ', varforcing1.forc_us)
            CoLM_RangeCheck.check_vector_data('Forcing vs    [m/s]   ', varforcing1.forc_vs)
            CoLM_RangeCheck.check_vector_data('Forcing t     [kelvin]', varforcing1.forc_t)
            CoLM_RangeCheck.check_vector_data('Forcing q     [kg/kg] ', varforcing1.forc_q)
            CoLM_RangeCheck.check_vector_data('Forcing prc   [mm/s]  ', varforcing1.forc_prc)
            CoLM_RangeCheck.check_vector_data('Forcing psrf  [pa]    ', varforcing1.forc_psrf)
            CoLM_RangeCheck.check_vector_data('Forcing prl   [mm/s]  ', varforcing1.forc_prl)
            CoLM_RangeCheck.check_vector_data('Forcing sols  [W/m2]  ', varforcing1.forc_sols)
            CoLM_RangeCheck.check_vector_data('Forcing soll  [W/m2]  ', varforcing1.forc_soll)
            CoLM_RangeCheck.check_vector_data('Forcing solsd [W/m2]  ', varforcing1.forc_solsd)
            CoLM_RangeCheck.check_vector_data('Forcing solld [W/m2]  ', varforcing1.forc_solld)
            CoLM_RangeCheck.check_vector_data('Forcing frl   [W/m2]  ', varforcing1.forc_frl)
            if global_cache.nl_colm_default['DEF_USE_CBL_HEIGHT']:
                CoLM_RangeCheck.check_vector_data('Forcing hpbl  ', varforcing1.forc_hpbl)

    def metreadLBUB(self, idate, dir_forcing):
        mtstamp = copy.copy(idate)

        for ivar in range(self.userForcing.NVAR):
            if self.userForcing.vname[ivar] == 'None':
                continue  # No data, skip

            # Lower and upper boundary data already exist, skip
            if self.tstamp_LB[ivar].year > 0 and self.tstamp_UB[ivar].year > 0 and self.tstamp_LB[ivar] <= mtstamp and mtstamp < self.tstamp_UB[ivar]:
                continue
            
            # Set lower boundary time stamp and get data
            if self.tstamp_LB[ivar].year < 0 or global_cache.nl_colm_default['DEF_simulation_time%timestep'] >= 10800:
                year, month, day, time_i = self.setstampLB(mtstamp, ivar)

                filename = dir_forcing + '/' + self.userForcing.metfilename(year, month, day, ivar)
                self.metdata = CoLM_NetCDFBlock.ncio_read_block_time(filename,self.userForcing.vname[ivar], self.gforc, time_i, self.metdata)

                self.datatype.block_data_copy(self.metdata, self.forcn_LB[ivar])

            if self.tstamp_UB[ivar].year < 0 or self.tstamp_UB[ivar] <= mtstamp:
                if self.tstamp_UB[ivar].year > 0 and global_cache.nl_colm_default['DEF_simulation_time%timestep'] < 10800:
                    self.datatype.block_data_copy(self.forcn_UB[ivar], self.forcn_LB[ivar])
                year, month, day, time_i = self.setstampUB(ivar)

                if year <= self.userForcing.endyr:
                    filename = dir_forcing + '/' + self.userForcing.metfilename(year, month, day, ivar)
                    self.metdata = CoLM_NetCDFBlock.ncio_read_block_time(filename, self.userForcing.vname[ivar], self.gforc, time_i,self.metdata)

                    self.datatype.block_data_copy(self.metdata, self.forcn_UB[ivar])
                else:
                    global_cache.logger.warning(f"NOTE: reaching the END of forcing data, always reuse the last time step data!")
                    print(year, self.userForcing.endyr)

                if ivar == 6:  # Calculate time average coszen, for shortwave radiation
                    self.calavgcos(idate)

    def forcing_reset(self):
        for ivar in range(self.userForcing.NVAR):
            self.tstamp_LB[ivar] = CoLM_TimeManager.Timestamp(-1, -1, -1)
            self.tstamp_UB[ivar] = CoLM_TimeManager.Timestamp(-1, -1, -1)

    def setstampLB(self, mtstamp, var_i):
        year = mtstamp.year  # mtstamp.year
        month = 0
        mday = 0
        time_i = 0
        day = mtstamp.day  # mtstamp.day
        sec = mtstamp.sec  # mtstamp.sec

        self.tstamp_LB[var_i].year = year
        self.tstamp_LB[var_i].day = day

        if self.userForcing.groupby == 'month':
            months = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334, 365]
            if CoLM_TimeManager.isleapyear(year):
                months = [0, 31, 60, 91, 121, 152, 182, 213, 244, 274, 305, 335, 366]

            # Calculate initial month and day values
            month, mday = CoLM_TimeManager.julian2monthday(year, day)

            # Calculate initial second value
            sec = 86400 * (mday - 1) + sec      

            time_i = math.floor((sec - self.userForcing.offset[var_i]) * 1.0 /
                                int(self.userForcing.dtime[var_i])) + 1

            sec = (time_i - 1) * self.userForcing.dtime[var_i] + \
                  self.userForcing.offset[var_i] - 86400 * (mday - 1)
            self.tstamp_LB[var_i].sec = sec

            # Set time stamp (ststamp_LB)
            if sec < 0:
                self.tstamp_LB[var_i].sec = 86400 + sec
                self.tstamp_LB[var_i].day = day - 1
                if self.tstamp_LB[var_i].day == 0:
                    self.tstamp_LB[var_i].year = year - 1
                    if CoLM_TimeManager.isleapyear(self.tstamp_LB[var_i].year):
                        self.tstamp_LB[var_i].day = 366
                    else:
                        self.tstamp_LB[var_i].day = 365

            # Set record info (year, month, time_i)
            if sec < 0 or (sec == 0 and int(self.userForcing.offset[var_i]) != 0):
                if year == self.userForcing.startyr and month == self.userForcing.startmo and mday == 1:
                    sec = self.userForcing.offset[var_i]
                else:
                    sec = 86400 + sec
                    mday -= 1
                    if mday == 0:
                        month -= 1
                        if month == 0:
                            month = 12
                            year -= 1
                            mday = 31
                        else:
                            mday = months[month] - months[month - 1]

            # In case of leap year with a non-leap year calendar
            if not self.userForcing.leapyear and CoLM_TimeManager.isleapyear(year) and month == 2 and mday == 29:
                mday = 28

            # Get record time index
            sec = 86400 * (mday - 1) + sec
            time_i = math.floor((sec - self.userForcing.offset[var_i]) / self.userForcing.dtime[var_i]) + 1

        if time_i <= 0:
            global_cache.logger.error("got the wrong time record of forcing! STOP!")

        return year, month, mday, time_i
    
    def setstampUB(self, var_i):
        """
        Set the upper boundary timestamp and return year, month, day, and time index.
        Parameters:
            var_i (int): Variable index.
        Returns:
            tuple: (year, month, mday, time_i)
        """
        year = month = mday = time_i = 0

        # Calculate timestamps
        if self.tstamp_UB[var_i].year < 0 or global_cache.nl_colm_default['DEF_simulation_time%timestep'] >= 10800:
            self.tstamp_UB[var_i] = self.tstamp_LB[var_i] + self.userForcing.dtime[var_i]
        else:
            self.tstamp_LB[var_i] = self.tstamp_UB[var_i]
            self.tstamp_UB[var_i] = self.tstamp_UB[var_i] + self.userForcing.dtime[var_i]

        year = self.tstamp_UB[var_i].year
        day = self.tstamp_UB[var_i].day
        sec = self.tstamp_UB[var_i].sec
        # Adjust based on groupby
        months = []
        
        if self.userForcing.groupby == 'month':
            if CoLM_TimeManager.isleapyear(year):
                months = [0,31,60,91,121,152,182,213,244,274,305,335,366]
            else:
                months = [0,31,59,90,120,151,181,212,243,273,304,334,365]
            month, mday = CoLM_TimeManager.julian2monthday(year, day)

            if sec == 86400 and self.userForcing.offset[var_i] == 0:
                sec = 0
                mday += 1
                if mday > months[month] - months[month - 1]:
                    mday = 1
                    if month == 12:
                        month = 1
                        year += 1
                    else:
                        month += 1

            if not self.userForcing.leapyear and CoLM_TimeManager.isleapyear(year) and month == 2 and mday == 29:
                mday = 28

            sec = 86400 * (mday - 1) + sec
            time_i = math.floor((sec - self.userForcing.offset[var_i]) / self.userForcing.dtime[var_i]) + 1

        if time_i <= 0:
            raise ValueError("Got the wrong time record of forcing! STOP!")

        return year, month, mday, time_i

    def calavgcos(self, idate):
        """
        Calculate the average cosine of the solar zenith angle.

        Parameters:
        idate (tuple): A tuple representing the date (year, month, day).
        tstamp_LB (datetime): Lower boundary timestamp.
        tstamp_UB (datetime): Upper boundary timestamp.
        deltim_int (timedelta): Time increment.
        avgcos (object): Object holding average cosine values.
        gblock (object): Object holding block data.
        gforc (object): Object holding forcing data.
        """
        tstamp = copy.copy(idate)
        ntime = 0

        while tstamp < self.tstamp_UB[6]:
            ntime += 1
            tstamp += self.deltim_int

        tstamp = copy.copy(idate)
        self.datatype.flush_block_data(self.avgcos, 0.0)  # Initialize avgcos with zero

        while tstamp < self.tstamp_UB[6]:
            for iblkme in range(global_cache.gblock.nblkme):
                ib = global_cache.gblock.xblkme[iblkme]
                jb = global_cache.gblock.yblkme[iblkme]

                for j in range(self.gforc.ycnt[jb]):
                    for i in range(self.gforc.xcnt[ib]):
                        ilat = self.gforc.ydsp[jb] + j +1
                        ilon = self.gforc.xdsp[ib] + i+1

                        if ilon+1 > self.gforc.nlon:
                            ilon = ilon - self.gforc.nlon + 1

                        calday = CoLM_TimeManager.calendarday_date(copy.copy(tstamp))
                        cosz = CoLM_OrbCoszen.orb_coszen(calday, self.gforc.rlon[ilon], self.gforc.rlat[ilat])
                        cosz = max(0.001, cosz)
                        self.avgcos.blk[ib, jb].val[i, j] += cosz / ntime

            tstamp += self.deltim_int

    def getvarforcing1(self):
        return self.deque_forcing[-1]
    
    def getvarforcing1_batch(self):
        assert self.deque_forcing.count != self.len_step, f"数组数量不足 {self.len_step}，当前数组长度为 {len(self.deque_forcing)}"
        return self.deque_forcing
    
    def getforcmask(self):
        return self.forcmask
        
def train_collate_fn(batch):
    b, m, s, v, e = zip(*batch)
    return b, m, s, v, e