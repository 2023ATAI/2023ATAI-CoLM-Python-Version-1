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
is_ai = False #是否开启ai融合
is_train = False #开启ai融合后，采样是否满足训练条件
is_val = True #开启ai融合后，当前是否验证模式
is_pretrain = False #是否加载预训练模型
is_ai_simulation = False
device = None
cfg = None
mpi = None
nl_colm_default = None
nl_colm_forcing = None
nl_colm_history = None
landpatch = None
gblock = None
var_global = None
const_physical = None
const_lc = None
mesh = None
pixel = None
numelm = 0
numhru = 0
VTI = None
VTV = None
land_builder = None #builder中的LandBuilder类
logger = None
device = None
list_patch_resistance = []
day_step_count = 0

