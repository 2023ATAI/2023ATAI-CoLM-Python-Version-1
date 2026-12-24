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
import os
from .dataset import  DatasetBase
from ..utils import  factory
from netCDF4 import Dataset
from ..utils import global_cache

@factory.DATASETS.add_component
class DatasetObs(DatasetBase):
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
        self.nc_file = None
        self.name = ""

    def getdata(self, idate):
        # 根据时间获取文件名字
        filename = os.path.join(global_cache.cfg.config_dic["path_obs"], str(idate.year), "Et_" + str(idate.year) + "_GLEAM_v4.1a_new_remapped.nc")
        if self.name == filename:
            print("obs day:", idate.day - 1)
            temp = self.nc_file.variables['LE'][idate.day-1, :, :]

            return temp
        else:
            self.name = filename
            if os.path.exists(filename):
                try:
                    if self.nc_file is not None:
                        self.nc_file.close()
                    self.nc_file = Dataset(filename, 'r')

                    temp = self.nc_file.variables['LE'][idate.day-1, :, :]
                    # temp = temp[:, ::-1]
                    return temp
                except FileNotFoundError:
                    print("Error: File not found.")
                    return None
            else:
                print(f"Error: File not found: {filename}")
