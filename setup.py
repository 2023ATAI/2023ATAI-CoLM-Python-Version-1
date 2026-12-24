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

"""CoLMPy 安装配置。

安装后提供与 train.py / train.sh 等价的命令行入口 (跨平台, Windows 亦可):

    colm-train  <config> [...]          # 单进程训练, 等价 `python train.py <config> [...]`
    colm-launch <config> <gpus> [...]   # 分布式训练, 等价 `bash train.sh <config> <gpus> [...]`

用法示例:
    pip install -e .                    # 开发模式安装
    pip install -e ".[analysis]"        # 附带 script/ 数据分析脚本所需的依赖
"""
import re
from pathlib import Path

from setuptools import find_namespace_packages, setup

ROOT = Path(__file__).parent


def get_version():
    """从 colm/__init__.py 读取版本号, 保持单一版本来源。"""
    init = (ROOT / 'colm' / '__init__.py').read_text(encoding='utf-8')
    match = re.search(r"__version__\s*=\s*'([^']+)'", init)
    if match is None:
        raise RuntimeError('Cannot find __version__ in colm/__init__.py')
    return match.group(1)


def parse_requirements(fname='requirements.txt'):
    """读取 requirements.txt, 返回所有非注释、非空行。"""
    text = (ROOT / fname).read_text(encoding='utf-8')
    return [line.strip() for line in text.splitlines()
            if line.strip() and not line.strip().startswith('#')]


setup(
    name='CoLMPy',
    version=get_version(),
    description='Python 化的通用陆面模式 CoLM: 物理与 AI 参数化方案的开发、调试与验证',
    long_description=(ROOT / 'README.md').read_text(encoding='utf-8'),
    long_description_content_type='text/markdown',
    license='Apache License 2.0',
    python_requires='>=3.8',
    # colm/datasets/samplers 暂无 __init__.py, 使用 find_namespace_packages 保证其被打包
    packages=find_namespace_packages(include=['colm', 'colm.*']),
    # 将 train.py 作为模块安装, 供 colm-train / colm-launch 命令定位与调用
    py_modules=['train'],
    install_requires=parse_requirements(),
    extras_require={
        # script/ 目录中数据分析与制图脚本的依赖 (按需安装)
        # 注: rasterio 仅被单个脚本使用且 Windows 安装困难, 如有需要请自行安装
        'analysis': [
            'matplotlib>=3.5',
            'pandas>=1.3',
            'xarray>=2022.3',
            'scipy>=1.7',
            'seaborn>=0.11',
            'tabulate>=0.8',
            'h5py>=3.6',
        ],
    },
    entry_points={
        'console_scripts': [
            'colm-train=colm.cli:train',
            'colm-launch=colm.cli:launch',
        ],
    },
    zip_safe=False,
)
