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

"""CoLMPy 命令行入口 (由 setup.py 注册为 console_scripts)。

- colm-train:  单进程训练, 等价于 ``python train.py <config> [...]``。
- colm-launch: 分布式多卡训练, 等价于 ``bash train.sh <config> <gpus> [...]``,
  内部调用 ``python -m torch.distributed.launch``, Linux 与 Windows 均可使用。
"""
import os
import subprocess
import sys
from importlib.util import find_spec


def _train_file():
    """定位 train.py: 安装后取 py_modules 的安装位置, 否则回退到仓库根目录。"""
    spec = find_spec('train')
    if spec is not None and spec.origin is not None:
        return spec.origin
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, 'train.py')


def train():
    """单进程训练入口: colm-train <config> [...]。"""
    from train import main, parse_args
    main(parse_args())


def launch():
    """分布式多卡训练入口: colm-launch <config> <gpus> [...]。

    与 train.sh 一致, 支持环境变量 NNODES / NODE_RANK / MASTER_ADDR / PORT;
    命令行选项 --nnodes / --node_rank / --master_addr / --master_port 优先级更高。
    """
    import argparse

    env = os.environ
    parser = argparse.ArgumentParser(
        prog='colm-launch',
        description='Distributed training launcher, equivalent to '
                    '`bash train.sh <config> <gpus> [...]`.')
    parser.add_argument('config', help='Path of the config file (yaml).')
    parser.add_argument('gpus', type=int,
                        help='Number of GPUs per node (nproc_per_node).')
    parser.add_argument('--nnodes', default=env.get('NNODES', '1'),
                        help='Number of nodes (default: $NNODES or 1).')
    parser.add_argument('--node_rank', default=env.get('NODE_RANK', '0'),
                        help='Rank of the current node (default: $NODE_RANK or 0).')
    parser.add_argument('--master_addr', default=env.get('MASTER_ADDR', '127.0.0.1'),
                        help='Master address (default: $MASTER_ADDR or 127.0.0.1).')
    parser.add_argument('--master_port', default=env.get('PORT', '29500'),
                        help='Master port (default: $PORT or 29500).')
    args, extra = parser.parse_known_args()

    cmd = [
        sys.executable, '-m', 'torch.distributed.launch',
        '--nnodes={}'.format(args.nnodes),
        '--node_rank={}'.format(args.node_rank),
        '--master_addr={}'.format(args.master_addr),
        '--master_port={}'.format(args.master_port),
        '--nproc_per_node={}'.format(args.gpus),
        _train_file(),
        args.config,
        '--seed', '0',
    ] + extra
    raise SystemExit(subprocess.call(cmd))
