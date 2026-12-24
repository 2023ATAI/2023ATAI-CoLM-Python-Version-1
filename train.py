# Copyright (c) 2020 PaddlePaddle Authors. All Rights Reserved.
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

import argparse
import os
import os.path as osp
import time

# 修复 Intel MPI (impi_rt) 在 Windows 上 OFI 层初始化失败的问题:
# OFI 需要 libfabric.dll (位于 qt 环境 Library\bin), 若 conda 环境未激活
# (PATH 中缺少 Library\bin) 则加载失败, MPI_Init 会直接 Abort。
# 改用 shm 网络层可完全避开 libfabric 依赖, 单机单进程/多进程均可正常运行。
# 如需覆盖(例如激活环境后使用 ofi), 请在启动前自行设置 I_MPI_FABRICS 环境变量。
os.environ.setdefault('I_MPI_FABRICS', 'shm')

from colm.utils.config import Config    
from colm.utils.logger import Logger
from colm.utils.config_land import build_define, build_config
from colm.utils.env_util import collect_env, get_device
from colm.core import test, createobs
from colm.core.CoLM_SPMD_Task import CoLM_SPMD_Task
from colm.utils import global_cache, builder
# from colm.datasets.dataset_forcing import DatasetForcing

def parse_args():
    parser = argparse.ArgumentParser(description='Model training')
    parser.add_argument(
        "--config", dest="cfg", help="The config file.", default='./configs/SoilSurfaceResistance.yml', type=str)
   
    parser.add_argument(
        '--batch_size',
        dest='batch_size',
        help='Mini batch size of one gpu or cpu',
        type=int,
        default='64')
    parser.add_argument(
        '--learning_rate',
        dest='learning_rate',
        help='Learning rate',
        type=float,
        default='0.001')
    parser.add_argument(
        '--save_interval',
        dest='save_interval',
        help='How many iters to save a model snapshot and val once during training.',
        type=int,
        default=200)
    parser.add_argument(
        '--resume_model',
        dest='resume_model',
        help='The path of resume model',
        type=str,
        default=None)
    parser.add_argument(
        '--save_dir',
        dest='save_dir',
        help='The directory for saving the model snapshot',
        type=str,
        default='./output')
    parser.add_argument(
        '--keep_checkpoint_max',
        dest='keep_checkpoint_max',
        help='Maximum number of checkpoints to save',
        type=int,
        default=5)
  
    parser.add_argument(
        '--do_val',
        dest='do_eval',
        help='Eval while training',
        action='store_true')
    
    parser.add_argument(
        '--log_iters',
        dest='log_iters',
        help='Display logging information at every log_iters',
        default=10,
        type=int)
    parser.add_argument(
        '--seed',
        dest='seed',
        help='Set the random seed during training.',
        default=None,
        type=int)

    parser.add_argument(
        '--len_pre',
        dest='len_pre',
        default=7,
        type=int)        
    
    parser.add_argument('--gpu_ids', type=int, default=2, help='id of gpu to use')
    
    parser.add_argument(
        '--device',
        dest='device',
        help='Device place to be set, which can be GPU, XPU, NPU, CPU',
        default='gpu',
        type=str)
    parser.add_argument('--local_rank', type=int, default=0)    

    return parser.parse_args()

def main(args):    
    global_cache.cfg = Config(args)

    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    if not osp.exists(global_cache.cfg.dir_work):
        os.mkdir(global_cache.cfg.dir_work)
    log_file = osp.join(global_cache.cfg.dir_work, f'{timestamp}.log')
    global_cache.logger = Logger(log_file=log_file, log_level=3)
    global_cache.is_ai = global_cache.cfg.is_ai
    global_cache.is_val = global_cache.cfg.is_val
    global_cache.is_pretrain = global_cache.cfg.is_pretrain
    global_cache.is_ai_simulation = global_cache.cfg.is_ai_simulation

    meta = dict()
    # log env info
    env_info_dict = collect_env()
    env_info = '\n'.join([(f'{k}: {v}') for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    global_cache.logger.info('Environment info:\n' + dash_line + env_info + '\n' + dash_line)
    meta['env_info'] = env_info

    config_info = '\n'.join([(f'{k}: {v}') for k, v in global_cache.cfg.config_dic.items()])

    global_cache.logger.info('Config info:\n '+ dash_line + config_info + '\n' + dash_line)

    global_cache.cfg.device = get_device()

    # set random seeds
    seed = 1234
    # seed = init_random_seed(args.seed, device=cfg.device)
    # seed = seed + dist.get_rank() if args.diff_seed else seed
    global_cache.logger.info(f'Set random seed to {seed}, ')
    # set_random_seed(seed, deterministic=True)
    global_cache.cfg.seed = seed
    meta['seed'] = seed
    meta['exp_name'] = osp.basename(args.cfg)

    file_define = build_define()

    global_cache.mpi = CoLM_SPMD_Task(file_define['USEMPI'])

    global_cache.nl_colm_default, global_cache.nl_colm_history, global_cache.nl_colm_forcing = build_config(dic_define=file_define)

    global_cache.logger.info_important('CoLM Execution Start ...')

    global_cache.land_builder = builder.LandBuilder(global_cache.cfg)

    test.landmodel()
    
if __name__ == '__main__':
    args = parse_args()
    main(args)
