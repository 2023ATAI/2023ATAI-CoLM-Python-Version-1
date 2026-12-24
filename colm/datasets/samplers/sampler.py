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
import numpy as np
from netCDF4 import Dataset
from collections import deque
from colm.utils import factory
import torch
from ...utils import global_cache

class SamplerBase():
    def __init__(self, config_focring, len_step):
        pass

    def getdata(self):
        pass


@factory.SAMPLERS.add_component
class SamplerRss(SamplerBase):
    """
    Iterate samples sequentially, yield :code:`0, 1, 2, ..., len(data_source) -1`
    generally,

    Args:
        data_source(Dataset): dataset to sample, this could be an
                instance of :code:`colm.dataset.Dataset`

    Returns:
        Sampler: a Sampler yield sample index sequentially

    Examples:

        .. code-block:: python

            # >>> from colm.dataset import Dataset
            # >>> from colm.dataset.samplers import SequenceSampler
            #
            # >>> class LTDataset(Dataset):
            # ...     def __init__(self,  dataset_root, mode='test'):
            # ...         super().__init__(dataset_root, mode, test_path=dataset_root)  # 调用父类的初始化方法
            # ...
            # ...     def __getitem__(self, idx):
            # ...         【data process】
            # ...         bas:(site var)
            # ...         met:(meteorological var)
            # ...         soil:(soil var)
            # ...         veg:(gegetable var)
            # ...         ene:(energy var)
            # ...         return bas, met, soil, veg, ene
            # ...
            # >>> sampler = SequenceSampler(data_source=LTDataset('/home/xxx/train_list.txt','test'))
            #
            # >>> for index in sampler:
            # ...     print(index)
            0
            1
            2
            ...
            99
    """

    def __init__(self, config_forcing, len_step):
        # self.len_step = params["len_step"]#ai input data time length  *params
        self.len_step = len_step
        self.parameters = []
        self.dictionary = {index: value for index, value in enumerate(config_forcing)} 
        self.deque_forcing = deque(maxlen=self.len_step)

    def getdata(self, *args, **kwargs):
        is_batch = kwargs['is_batch']
        is_tensor = kwargs['is_tensor']
        id_patch = kwargs['id_patch']
        varforcings = kwargs['varforcings']

        # args: forc_rhoair, hksati, porsl, psi0, bsw, theta_r, alpha_vgm, n_vgm,
        #       L_vgm, sc_vgm, fc_vgm, dz_soisno, t_soisno, wliq_soisno, wice_soisno, fsno, qg
        # 提取土壤状态参数（取表层值，即索引0）
        soil_state = []
        # 土壤参数数组（取第0层作为表层特征）
        for arg in args[1:-2]:  # hksati ~ wice_soisno
            try:
                val = float(arg[0]) if hasattr(arg, '__getitem__') and len(arg) > 0 else float(arg)
            except (TypeError, IndexError):
                val = float(arg) if not hasattr(arg, '__getitem__') else 0.0
            soil_state.append(val)
        # 加上 forc_rhoair, fsno, qg（标量）
        soil_state.append(float(args[0]))   # forc_rhoair
        soil_state.append(float(args[-2]))  # fsno
        soil_state.append(float(args[-1]))  # qg
        n_soil = len(soil_state)
        
        if is_batch:
            n_forcing_vars = len(self.dictionary)  # 12
            n_steps = len(varforcings)              # len_step (e.g., 3)
            
            # 构造 (n_steps, n_forcing_vars) 的大气强迫历史
            forcing_seq = np.zeros((n_steps, n_forcing_vars))
            for i in range(n_steps):
                for key in self.dictionary.keys():
                    varforc = varforcings[i]
                    forcing_name = self.dictionary[key]
                    if hasattr(varforc, forcing_name):
                        forcing_seq[i, key] = getattr(varforc, forcing_name)[id_patch]
            
            # 将土壤状态拼接到每个时间步的特征中 (n_steps, n_forcing_vars + n_soil)
            soil_tiled = np.tile(np.array(soil_state), (n_steps, 1))
            seq_features = np.concatenate([forcing_seq, soil_tiled], axis=1)  # (n_steps, n_total_features)
            
            # LSTM 期望输入: (batch=1, seq_len=n_steps, input_size=n_total_features)
            c = np.expand_dims(seq_features, axis=0)  # (1, n_steps, n_total_features)
            
            if is_tensor:
                return torch.tensor(c).to(torch.float32)
            else:
                return c
        else:
            if is_tensor:
                return torch.tensor(args).to(torch.float32)
            else:
                return args

    def setdata(self, *args):
        temp = np.concatenate(np.array(args[1:-2])).flatten()
        np.append(temp, args[0])
        np.append(temp,args[15])
        np.append(temp, args[16])
        self.deque_forcing.append(temp)


    def getsize(self):
        return len(self.deque_forcing)

# @factory.SAMPLERS.add_component
# class SamplerObsLfevpa(SamplerBase):
#     def __init__(self, dictionary):
#         self.dictionary = dictionary
#         self.nc_file = None
#         self.name = ""
#
#     def getdata(self, *args):
#         idate = args[0]
#         #根据时间获取文件名字
#         filename = os.path.join(self.dictionary, idate.year,"Et_"+str(idate.year)+"_GLEAM_v4.1a_new_remapped.nc")
#         if self.name == filename:
#             temp =self.nc_file.variables['ET'][idate.day, :, :]
#             return  temp
#         else:
#             self.name = filename
#             if os.path.exists(filename):
#                 try:
#                     if self.nc_file is not None:
#                         self.nc_file.close()
#                     self.nc_file = Dataset(filename, 'r')
#
#                     temp =self.nc_file.variables['ET'][idate.day, :, :]
#                     return  temp
#                 except FileNotFoundError:
#                     print("Error: File not found.")
#                     return None
#             else:
#                 print(f"Error: File not found: {filename}")