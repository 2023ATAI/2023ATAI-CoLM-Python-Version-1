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
class DatasetForcingOld(DatasetBase):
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
        self.deque_forcing = deque(maxlen=len_step) #self.varforcing1 一共len_step个,尾部增加（最新）,头部删除保持len_step个
        
        self.gforc = Grid_type()#调整nlcom和gblock
        self.datatype = DataType()#调整nlcom和gblock
        self.co2 = CoLM_MonthlyinSituCO2MaunaLoa()
        self.downscaling = CoLM_ForcingDownscaling()
        self.mg2p_forc = MappingGrid2PSet()  # spatial_mapping_type 
        self.netfile = NetCDFFile()
        self.name_files = {1:"",2:"",3:""}#三种类型文件，上边界文件名
        self.name_files_LB = {1: "", 2: "", 3: ""}  # 三种类型文件，下边界的文件名，只有第一次需要下边界，后续只用上边界文件名
        self.dic_type = {"TBOT":1,"QBOT":1,"PSRF":1,"PRECTmms":2,"WIND":1,"FSDS":3,"FLDS":1}#分别隶属三个文件，所以分成三个字典项
        self.dic_names = {1:["TBOT","QBOT","PSRF","WIND","FLDS"],2:["PRECTmms"],3:["FSDS"]}#为了优化，对于第一个文件，需要根据不同变量对文件的要求不同，计算加载文件并整合
        self.files = [None, None, None]#当前加载的forcing文件数据，3个数据，每个数据是字典

        self.list_time_lb = [None, None, None]#记录当前时间信息和文件名
        self.list_time_ub = [None, None, None]  # 记录当前时间信息和文件名
        self.list_load = np.zeros(3, dtype=int) #是否加载新文件
        self.list_init_l = np.zeros(self.userForcing.NVAR,dtype=int)#用来记录是否是初始化下边界
        self.list_init_u = np.zeros(self.userForcing.NVAR, dtype=int)#用来记录是否是初始化上边界

        # Initialize lists to store lower and upper boundary timestamps for each variable
        self.tstamp_LB = []
        self.tstamp_UB = []

        # Create Timestamp objects for lower and upper boundary timestamps for each variable
        for _ in range(self.userForcing.NVAR):
            self.tstamp_LB.append(CoLM_TimeManager.Timestamp(-1, -1, -1))
            self.tstamp_UB.append(CoLM_TimeManager.Timestamp(-1, -1, -1))

        
    def forcing_init(self, deltatime, ststamp, lc_year, landelm, patchtype, pctshrpch=None):        
        global_cache.logger.info("Init Forcing...")
        self.varforcing1 = CoLM_Vars_1DForcing()

        # 初始化每月的CO2浓度数据，使用默认的SSP情景
        self.co2.init_monthly_co2_mlo()

        # Set the time interval for forcing data
        self.deltim_int = int(deltatime)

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
            if global_cache.nl_colm_default['DEF_USE_Forcing_Downscaling']:
                self.forcmask_elm = self.mg2p_forc_elm.build(self.gforc, landelm)
        else:
            # If forcing data has missing values, set the lower boundary timestamp and read the forcing data
            year, month, day, time_i = self.setstampLB(ststamp, 0)
            filename = f"{self.userForcing.dir_forcing}{self.userForcing.metfilename(year, month, day, 1)}"
            self.tstamp_LB[0] = CoLM_TimeManager.Timestamp(-1, -1, -1)

            # If the current process is a worker process
            if global_cache.mpi.p_is_worker:
                # Initialize the forcing mask for land patches
                if global_cache.landpatch.numpatch > 0:
                    self.forcmask = np.full(global_cache.landpatch.numpatch, True)
                # If downscaling is enabled, initialize the forcing mask for land elements
                if global_cache.nl_colm_default['DEF_USE_Forcing_Downscaling']:
                    if global_cache.numelm > 0:
                        forcmask_elm = np.full(global_cache.numelm, True)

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
            if global_cache.nl_colm_default['DEF_USE_Forcing_Downscaling']:
                self.mg2p_forc_elm.build(self.gforc, landelm, self.metdata, missing_value=missing_value, pfilter=forcmask_elm)

        # If downscaling is enabled
        if global_cache.nl_colm_default['DEF_USE_Forcing_Downscaling']:
            # Set the current year and read topography data for land patches
            cyear = lc_year
            lndname = f"{global_cache.nl_colm_default['DEF_dir_landdata']}/topography/{cyear}/topography_patches.nc"
            self.varforcing1.forc_topo = CoLM_NetCDFVectorBlk.ncio_read_vector(lndname, 'topography_patches', global_cache.landpatch,
                                                                          self.varforcing1.forc_topo, None)

            # If the current process is a worker process
            if global_cache.mpi.p_is_worker:
                # Build the element-patch mapping for land elements
                if global_cache.nl_colm_default['CROP']:
                    global_cache.landpatch.elm_patch.build(landelm, global_cache.landpatch, use_frac=True, sharedfrac=pctshrpch)
                else:
                    global_cache.landpatch.elm_patch.build(landelm, global_cache.landpatch, use_frac=True)

                # Calculate the topography for land elements based on the land patches
                self.varforcing1.forc_topo_elm = [
                    sum(self.varforcing1.forc_topo[istt:iend] * global_cache.landpatch.elm_patch.subfrc[istt:iend])
                    for istt, iend in zip(global_cache.landpatch.elm_patch.substt, global_cache.landpatch.elm_patch.subend)]

                # Identify glacier patches based on patch type
                if global_cache.landpatch.numpatch > 0:
                    self.glacierss = [patchtype[i] == 3 for i in range(global_cache.landpatch.numpatch)]
        
        self.varforcing2 = CoLM_Vars_2DForcing(self.gforc)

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
            filename = self.userForcing.dir_forcing + self.userForcing.metfilename(year, month, day, 1)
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

    def set_forcing_time(self, idate):
        self.list_load[:] = 0
        for ivar in range(self.userForcing.NVAR):
            if self.userForcing.vname[ivar] == 'None' or self.userForcing.tintalgo[ivar] == 'None':
                continue

            if self.tstamp_LB[ivar].year > 0 and self.tstamp_UB[ivar].year > 0 and self.tstamp_LB[ivar] <= idate and idate < self.tstamp_UB[ivar]:
                continue

            i_type = self.dic_type[self.userForcing.vname[ivar]] # 判断加载的文件是那个类型，1，2，3

            if self.tstamp_LB[ivar].year<0:#判断是否下边界需要计算
                yearl, monthl, dayl, time_i = self.setstampLB(idate, ivar)
                name_file = self.userForcing.dir_forcing + self.userForcing.metfilename(yearl, monthl, dayl, ivar)#获得需要加载的下边界文件名
                if self.name_files[i_type] != name_file:#如果文件名发生变化，则设置为1，需要加载新文件
                    self.list_load[i_type-1] = 1
                    self.name_files_LB[i_type] = name_file  # 文件以上边界为依据，一个文件一个月数据，每次加载一个文件，所以只需记录上边界文件即可
                    self.list_time_lb[i_type - 1] = LUB(yearl, monthl, dayl, time_i - 1, name_file)

            if self.tstamp_UB[ivar].year < 0 or self.tstamp_UB[ivar]<idate:#判断是否上边界需要计算
                yearu, monthu, dayu, time_i = self.setstampUB(ivar)
                name_file = self.userForcing.dir_forcing + self.userForcing.metfilename(yearu, monthu, dayu, ivar)#获得需要加载的上边界文件名
                if self.name_files[i_type] != name_file:#如果文件名发生变化，则设置为1，需要加载新文件
                    self.list_load[i_type - 1] = 1
                    self.name_files[i_type] = name_file#文件以上边界为依据，一个文件一个月数据，每次加载一个文件，所以只需记录上边界文件即可
                    self.list_time_ub[i_type - 1] = LUB(yearu, monthu, dayu, time_i - 1, name_file)

        for index in range(len(self.list_load)):#根据上面文件信息，加载需要更新的文件self.files
            if self.list_load[index] == 1:
                index = index + 1
                global_cache.logger.info(self.name_files[index])
                self.files[index-1] = CoLM_NetCDFBlock.ncio_read_block_time(self.name_files[index] , self.gforc, len(self.dic_names[index]), self.dic_names[index])

        for ivar in range(self.userForcing.NVAR):#将文件信息转到具体的变量下self.files-->self.forcn_LB和self.forcn_UB
            if self.userForcing.vname[ivar] == 'None' or self.userForcing.tintalgo[ivar] == 'None':
                continue
            i_type = self.dic_type[self.userForcing.vname[ivar]]

            if self.list_init_l[ivar] ==0:#初始化下边界
                self.list_init_l[ivar] = 1
                forcn_LB_temp = self.datatype.allocate_block_data(self.gforc)
                if self.name_files_LB[i_type] != self.name_files[i_type]:
                    temp = CoLM_NetCDFBlock.ncio_read_block_time(self.name_files[i_type] , self.gforc, len(self.dic_names[i_type]), self.dic_names[i_type])
                    global_cache.logger.info(self.name_files[i_type])
                    self.loadtoFileLB(temp, forcn_LB_temp, self.userForcing.vname[ivar], self.list_time_lb[i_type-1].itime)
                else:
                    self.loadtoFile(forcn_LB_temp, self.userForcing.vname[ivar], self.list_time_lb[i_type-1].itime)
                self.forcn_LB[ivar] = forcn_LB_temp

            if self.list_load[i_type-1]==1:
                if self.list_init_u[ivar]==1:
                    self.datatype.block_data_copy(self.forcn_UB[ivar], self.forcn_LB[ivar])

                if self.list_time_ub[i_type-1].year <= self.userForcing.endyr:
                    forcn_UB_temp = self.datatype.allocate_block_data(self.gforc)
                    self.loadtoFile(forcn_UB_temp, self.userForcing.vname[ivar], self.list_time_ub[i_type-1].itime)
                    self.forcn_UB[ivar] = forcn_UB_temp
                else:
                    global_cache.logger.warning(
                        f"NOTE: reaching the END of forcing data, always reuse the last time step data!")
                    print(self.list_time_ub[i_type-1].year, self.userForcing.endyr)

                if ivar == 7:  # Calculate time average coszen, for shortwave radiation
                    self.calavgcos(idate)

        self.lbub2forcing(idate)

    def loadtoFile(self, meta, key, itime):
        """_summary_

        Args:
            block (Block_data): Forcn_LB和Forcn_UB的block类型
            dic_type(int): 0:dic_old, 1:dic_new
            key (string): forcing文件(.nc)中的变量名
            itime (int): 时间索引,3h为1个索引
        """
        i_type = self.dic_type[key] - 1

        for iblkme in range(global_cache.gblock.nblkme):
            iblk = global_cache.gblock.xblkme[iblkme]
            jblk = global_cache.gblock.yblkme[iblkme]
            temp = self.files[i_type][str(iblk) + '_' + str(jblk) + '_' + key][itime, :, :]

            if temp is None:
                global_cache.logger.error('Error: loadtoFile FUNCTION (dic to files)', key,itime)

            if temp.shape[0] == meta.blk[iblk, jblk].val.shape[0]:
                meta.blk[iblk, jblk].val = temp
            else:
                meta.blk[iblk, jblk].val = np.transpose(temp)

    def loadtoFileLB(self, file_LB, meta, key, itime):
        """_summary_

        Args:
            block (Block_data): Forcn_LB和Forcn_UB的block类型
            dic_type(int): 0:dic_old, 1:dic_new
            key (string): forcing文件(.nc)中的变量名
            itime (int): 时间索引,3h为1个索引
        """
        for iblkme in range(global_cache.gblock.nblkme):
            iblk = global_cache.gblock.xblkme[iblkme]
            jblk = global_cache.gblock.yblkme[iblkme]
            temp = file_LB[str(iblk) + '_' + str(jblk) + '_' + key][itime, :, :]

            if temp is None:
                global_cache.logger.error('Error: loadtoFileLB FUNCTION (dic to files)', key,itime)

            if temp.shape[0] == meta.blk[iblk, jblk].val.shape[0]:
                meta.blk[iblk, jblk].val = temp
            else:
                meta.blk[iblk, jblk].val = np.transpose(temp)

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
    def lbub2forcing(self, idate):
        forcn = []
        for ivar in range(self.userForcing.NVAR):
            forcn_tmep = self.datatype.allocate_block_data(self.gforc)
            forcn.append(forcn_tmep)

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
                            if ilon > self.gforc.nlon:
                                ilon -= self.gforc.nlon
                            calday = CoLM_TimeManager.calendarday_date(mtstamp)
                            cosz = max(0.001, CoLM_OrbCoszen.orb_coszen(calday, self.gforc.rlon[ilon], self.gforc.rlat[ilat]))
                            forcn[ivar].blk[ib, jb].val[i, j] = cosz / self.avgcos.blk[ib, jb].val[i, j] * self.forcn_LB[ivar].blk[ib, jb].val[i, j]

        # Preprocess for forcing data
        self.userForcing.metpreprocess(self.gforc, forcn)
        forc_xy_solarin = self.datatype.allocate_block_data(self.gforc)
        self.datatype.block_data_copy(forcn[0], self.varforcing2.forc_xy_t)
        self.datatype.block_data_copy(forcn[1], self.varforcing2.forc_xy_q)
        self.datatype.block_data_copy(forcn[2], self.varforcing2.forc_xy_psrf)
        self.datatype.block_data_copy(forcn[2], self.varforcing2.forc_xy_pbot)
        self.datatype.block_data_copy(forcn[3], self.varforcing2.forc_xy_prl, sca=2 / 3.0)
        self.datatype.block_data_copy(forcn[3], self.varforcing2.forc_xy_prc, sca=1 / 3.0)
        self.datatype.block_data_copy(forcn[6], forc_xy_solarin)
        self.datatype.block_data_copy(forcn[7], self.varforcing2.forc_xy_frl)
        if global_cache.nl_colm_default['DEF_USE_CBL_HEIGHT']:
            self.datatype.block_data_copy(forcn[8], self.varforcing2.forc_xy_hpbl)

        if has_u and has_v:
            self.datatype.block_data_copy(forcn[4], self.varforcing2.forc_xy_us)
            self.datatype.block_data_copy(forcn[5], self.varforcing2.forc_xy_vs)
        elif has_u:
            self.datatype.block_data_copy(forcn[4], self.varforcing2.forc_xy_us, sca=1 / math.sqrt(2.0))
            self.datatype.block_data_copy(forcn[4], self.varforcing2.forc_xy_vs, sca=1 / math.sqrt(2.0))
        elif has_v:
            self.datatype.block_data_copy(forcn[5], self.varforcing2.forc_xy_us, sca=1 / math.sqrt(2.0))
            self.datatype.block_data_copy(forcn[5], self.varforcing2.forc_xy_vs, sca=1 / math.sqrt(2.0))
        else:
            if self.userForcing.dataset != 'CPL7':
                global_cache.logger.error("At least one of the wind components must be provided! STOP!")

        # Additional processing and mapping
        self.datatype.flush_block_data(self.varforcing2.forc_xy_hgt_u, self.userForcing.HEIGHT_V)
        self.datatype.flush_block_data(self.varforcing2.forc_xy_hgt_t, self.userForcing.HEIGHT_T)
        self.datatype.flush_block_data(self.varforcing2.forc_xy_hgt_q, self.userForcing.HEIGHT_Q)

        if self.userForcing.solarin_all_band:
            if self.userForcing.dataset == 'QIAN':
                for iblkme in range(global_cache.gblock.nblkme):
                    ib = global_cache.gblock.xblkme[iblkme]
                    jb = global_cache.gblock.yblkme[iblkme]
                    for j in range(self.gforc.ycnt[jb]):
                        for i in range(self.gforc.xcnt[ib]):
                            hsolar = forc_xy_solarin.blk[ib, jb].val[i, j] * 0.5
                            ratio_rvrf = min(0.99, max(0.29548 + 0.00504 * hsolar - 1.4957e-05 * hsolar ** 2 + 1.4881e-08 * hsolar ** 3, 0.01))
                            self.varforcing2.forc_xy_soll.blk[ib, jb].val[i, j] = ratio_rvrf * hsolar
                            self.varforcing2.forc_xy_solld.blk[ib, jb].val[i, j] = (1.0 - ratio_rvrf) * hsolar
                            ratio_rvrf = min(0.99, max(0.17639 + 0.00380 * hsolar - 9.0039e-06 * hsolar ** 2 + 8.1351e-09 * hsolar ** 3, 0.01))
                            self.varforcing2.forc_xy_sols.blk[ib, jb].val[i, j] = ratio_rvrf * hsolar
                            self.varforcing2.forc_xy_solsd.blk[ib, jb].val[i, j] = (1.0 - ratio_rvrf) * hsolar
            else:
                for iblkme in range(global_cache.gblock.nblkme):
                    ib = global_cache.gblock.xblkme[iblkme]
                    jb = global_cache.gblock.yblkme[iblkme]
                    for j in range(self.gforc.ycnt[jb]):
                        for i in range(self.gforc.xcnt[ib]):
                            ilat = self.gforc.ydsp[jb] + j +1
                            ilon = self.gforc.xdsp[ib] + i +1
                            if ilon > self.gforc.nlon:
                                ilon -= self.gforc.nlon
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
                            self.varforcing2.forc_xy_sols.blk[ib, jb].val[i, j] = a * (1.0 - difrat) * vnrat
                            self.varforcing2.forc_xy_soll.blk[ib, jb].val[i, j] = a * (1.0 - difrat) * (1.0 - vnrat)
                            self.varforcing2.forc_xy_solsd.blk[ib, jb].val[i, j] = a * difrat * vnrat
                            self.varforcing2.forc_xy_solld.blk[ib, jb].val[i, j] = a * difrat * (1.0 - vnrat)

        # Get atmosphere CO2 concentration data
        year = idate.year
        month, mday = CoLM_TimeManager.julian2monthday(idate.year, idate.day)
        pco2m = self.co2.get_monthly_co2_mlo(year, month) * 1.e-6
        self.datatype.block_data_copy(self.varforcing2.forc_xy_pbot, self.varforcing2.forc_xy_pco2m, sca=pco2m)
        self.datatype.block_data_copy(self.varforcing2.forc_xy_pbot, self.varforcing2.forc_xy_po2m, sca=0.209)

        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_pco2m, self.varforcing1.forc_pco2m)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_po2m, self.varforcing1.forc_po2m)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_us, self.varforcing1.forc_us)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_vs, self.varforcing1.forc_vs)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_psrf, self.varforcing1.forc_psrf)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_sols, self.varforcing1.forc_sols)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_soll, self.varforcing1.forc_soll)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_solsd, self.varforcing1.forc_solsd)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_solld, self.varforcing1.forc_solld)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_hgt_t, self.varforcing1.forc_hgt_t)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_hgt_u, self.varforcing1.forc_hgt_u)
        self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_hgt_q, self.varforcing1.forc_hgt_q)

        if global_cache.nl_colm_default['DEF_USE_CBL_HEIGHT']:
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_hpbl, self.varforcing1.forc_hpbl)

        if not global_cache.nl_colm_default['DEF_USE_Forcing_Downscaling']:
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_t, self.varforcing1.forc_t)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_q, self.varforcing1.forc_q)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_prc, self.varforcing1.forc_prc)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_prl, self.varforcing1.forc_prl)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_pbot, self.varforcing1.forc_pbot)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_frl, self.varforcing1.forc_frl)

            for npp in range(global_cache.landpatch.numpatch):
                if self.userForcing.has_missing_value and not self.forcmask[npp]:
                    continue

                # Temperature adjustments
                if self.varforcing1.forc_t[npp] < 180.0:
                    self.varforcing1.forc_t[npp] = 180.0
                if self.varforcing1.forc_t[npp] > 326.0:
                    self.varforcing1.forc_t[npp] = 326.0

                self.varforcing1.forc_rhoair[npp] = (
                        (self.varforcing1.forc_pbot[npp] - 0.378 * self.varforcing1.forc_q[npp] * self.varforcing1.forc_pbot[npp] / ( 0.622 + 0.378 * self.varforcing1.forc_q[npp])) / (global_cache.const_physical.rgas * self.varforcing1.forc_t[npp]))
        else:
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_t, self.varforcing1.forc_t_elm)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_q, self.varforcing1.forc_q_elm)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_prc, self.varforcing1.forc_prc_elm)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_prl, self.varforcing1.forc_prl_elm)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_pbot, self.varforcing1.forc_pbot_elm)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_frl, self.varforcing1.forc_lwrad_elm)
            self.mg2p_forc.map_aweighted(self.varforcing2.forc_xy_hgt_t, self.varforcing1.forc_hgt_elm)

            for ne in range(global_cache.numelm):
                if self.userForcing.has_missing_value and not self.forcmask_elm[ne]:
                    continue

                # Temperature adjustments
                if self.varforcing1.forc_t_elm[ne] < 180.0:
                    self.varforcing1.forc_t_elm[ne] = 180.0
                if self.varforcing1.forc_t_elm[ne] > 326.0:
                    self.varforcing1.forc_t_elm[ne] = 326.0

                self.varforcing1.forc_rho_elm[ne] = (
                        (self.varforcing1.forc_pbot_elm[ne] - 0.378 * self.varforcing1.forc_q_elm[ne] *
                            self.varforcing1.forc_pbot_elm[ne] / (0.622 + 0.378 * self.varforcing1.forc_q_elm[ne]))
                        / (global_cache.const_physical.rgas * self.varforcing1.forc_t_elm[ne])
                )
                self.varforcing1.forc_th_elm[ne] = self.varforcing1.forc_t_elm[ne] * (
                        1.e5 / self.varforcing1.forc_pbot_elm[ne]) ** (
                                                        self.downscaling.rair / self.downscaling.cpair)

            forc_t_c, forc_th_c, forc_q_c, forc_pbot_c, forc_rho_c, forc_prc_c, forc_prl_c, forc_lwrad_c, forc_swrad_c, forc_us_c, forc_vs_c = self.downscaling.downscale_forcings(
                global_cache.numelm, global_cache.landpatch.numpatch, global_cache.landpatch.elm_patch.substt, global_cache.landpatch.elm_patch.subend,
                self.glacierss, global_cache.landpatch.elm_patch.subfrc,
                self.varforcing1.forc_topo_elm, self.varforcing1.forc_t_elm, self.varforcing1.forc_th_elm, self.varforcing1.forc_q_elm,
                self.varforcing1.forc_pbot_elm,
                self.varforcing1.forc_rho_elm, self.varforcing1.forc_prc_elm, self.varforcing1.forc_prl_elm,
                self.varforcing1.forc_lwrad_elm, self.varforcing1.forc_hgt_elm,
                self.varforcing1.forc_topo, self.varforcing1.forc_t, self.varforcing1.forc_th, self.varforcing1.forc_q,
                self.varforcing1.forc_pbot,
                self.varforcing1.forc_rhoair, self.varforcing1.forc_prc, self.varforcing1.forc_prl, self.varforcing1.forc_frl)

        self.deque_forcing.append(self.varforcing1)

        del forcn

        # Range check (if enabled)
        global_cache.logger.info("TimeStamp:"+str(idate.year)+"_"+str(idate.day)+"_"+str(idate.sec)+"  "+'Checking forcing ...')
        if global_cache.nl_colm_default['RangeCheck']:
            CoLM_RangeCheck.check_vector_data('Forcing us    [m/s]   ', self.varforcing1.forc_us)
            CoLM_RangeCheck.check_vector_data('Forcing vs    [m/s]   ', self.varforcing1.forc_vs)
            CoLM_RangeCheck.check_vector_data('Forcing t     [kelvin]', self.varforcing1.forc_t)
            CoLM_RangeCheck.check_vector_data('Forcing q     [kg/kg] ', self.varforcing1.forc_q)
            CoLM_RangeCheck.check_vector_data('Forcing prc   [mm/s]  ', self.varforcing1.forc_prc)
            CoLM_RangeCheck.check_vector_data('Forcing psrf  [pa]    ', self.varforcing1.forc_psrf)
            CoLM_RangeCheck.check_vector_data('Forcing prl   [mm/s]  ', self.varforcing1.forc_prl)
            CoLM_RangeCheck.check_vector_data('Forcing sols  [W/m2]  ', self.varforcing1.forc_sols)
            CoLM_RangeCheck.check_vector_data('Forcing soll  [W/m2]  ', self.varforcing1.forc_soll)
            CoLM_RangeCheck.check_vector_data('Forcing solsd [W/m2]  ', self.varforcing1.forc_solsd)
            CoLM_RangeCheck.check_vector_data('Forcing solld [W/m2]  ', self.varforcing1.forc_solld)
            CoLM_RangeCheck.check_vector_data('Forcing frl   [W/m2]  ', self.varforcing1.forc_frl)
            if global_cache.nl_colm_default['DEF_USE_CBL_HEIGHT']:
                CoLM_RangeCheck.check_vector_data('Forcing hpbl  ', self.varforcing1.forc_hpbl)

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
        tstamp_LB (dict): Lower boundary timestamps.
        tstamp_UB (dict): Upper boundary timestamps.
        dtime (dict): Time step values.
        self.iforctime (dict): Forcing time indices.
        offset (dict): Offset values.
        groupby (str): Time grouping ('year', 'month', 'day').
        leapyear (bool): Flag indicating if the calendar is leap year.
        isleapyear (bool): Flag indicating if the year is a leap year.
        DEF_forcing (object): Forcing definitions with 'dataset' and 'vname' attributes.

        Returns:
        tuple: (year, month, mday, time_i)
        """
        year = month = mday = time_i = 0

        # Calculate timestamps
        if self.tstamp_UB[var_i].year < 0:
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

                        if ilon > self.gforc.nlon:
                            ilon -= self.gforc.nlon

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
        
class LUB(object):
    def __init__(self, year, month, day, itime, name_file):
        self.year = year
        self.month = month
        self.day = day
        self.itime = itime
        self.name_file = name_file
        self.dt = datetime(year, month, day)

def train_collate_fn(batch):
    b, m, s, v, e = zip(*batch)
    return b, m, s, v, e