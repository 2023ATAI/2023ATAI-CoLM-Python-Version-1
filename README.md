# CoLM2024-AI (CoLMPy)

## 简介

Python 化的通用陆面模式（CoLM, Common Land Model）。项目将 CoLM 的核心陆面物理过程移植为 Python 实现，并引入 AI 参数化方案，用于：

- 模式中各种参数化方案的调试，如冠层截留、土壤表面阻抗的 AI 参数化方案；
- 传统物理参数化方案与 AI 参数化方案的对照实验；
- 多平台（Linux / Windows）的模式开发与验证。

## 主要特性

- 完整的陆面物理过程：积雪分层、土壤水热、径流与坡面汇流、湖泊、冰川、冠层辐射等；
- AI 参数化：基于 PyTorch 的 LSTM / ImprovedLSTM / CNN-LSTM 模型，可替换土壤表面阻抗等参数化方案；
- 高性能计算：numba JIT 加速核心物理过程，mpi4py 支持 MPI 分布式并行；
- 数据 I/O：基于 netCDF4 的网格 / 矢量 / 块状 NetCDF 输入输出；
- 灵活的训练框架：YAML 配置驱动，支持单卡与多卡分布式训练。

## 软件架构

```
CoLMPy
├── colm
│   ├── core        # CoLM 物理过程内核（土壤/积雪/水文/湖泊/冠层等）
│   ├── models
│   │   ├── dl      # 深度学习模型（LSTM / ImprovedLSTM / CNN-LSTM）
│   │   ├── loss    # 损失函数
│   │   └── ph      # 物理参数化方案（如土壤表面阻抗）
│   ├── datasets    # 强迫场与观测数据加载、采样器
│   └── utils       # 配置解析、日志、构建器等工具
├── configs         # 运行配置（yml）
│   ├── models      # 模型配置
│   ├── datasets    # 数据配置
│   └── landmodels  # 陆面模式配置（namelist / forcing / history / simulation）
├── script          # 数据分析与制图脚本（可选依赖）
├── train.py        # 训练主入口
├── train.sh        # Linux 多卡分布式启动脚本
├── setup.py        # 安装脚本（提供 colm-train / colm-launch 命令）
└── requirements.txt
```

## 环境要求

- Python >= 3.8
- Linux 或 Windows
- GPU 可选（CPU 亦可运行）；多卡训练需要 CUDA 版 PyTorch

## 安装

1. 克隆仓库：

   ```bash
   git clone <仓库地址> CoLMPy
   cd CoLMPy
   ```

2. 安装 PyTorch：请按官方指引安装与 CUDA 版本匹配的发行包，例如 CUDA 12.1：

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   ```

3. 安装其余依赖：

   ```bash
   pip install -r requirements.txt
   ```

4. （可选）安装本仓库，获得 `colm-train` / `colm-launch` 命令：

   ```bash
   pip install -e .
   # 如需运行 script/ 目录中的数据分析与制图脚本：
   pip install -e ".[analysis]"
   ```

## 使用说明

### 1. 准备配置

编辑 [configs/SoilSurfaceResistance.yml](configs/SoilSurfaceResistance.yml)（或编写自己的配置文件）：

| 字段 | 说明 |
| --- | --- |
| `path_root` | 配置根目录（`configs` 所在目录） |
| `path_data` | 强迫场数据路径 |
| `path_obs` | 观测数据路径 |
| `is_ai` | 是否启用 AI 参数化 |
| `is_val` | AI 模式下是否进行验证测试 |
| `is_pretrain` | 是否加载预训练模型 |
| `max_epoch` | AI 训练轮数 |
| `model_soil_resistance` | 土壤表面阻抗模型：`CoLM_SoilSurfaceResistance` / `lstm` / `ImprovedLSTMModel` / `CNNLSTMModel` |
| `file_define` / `file_run` / `file_landmodel` / `file_forcing` / `file_history` / `file_simulation` | 陆面模式各配置文件 |

### 2. 启动训练

单卡 / CPU 训练：

```bash
python train.py --config configs/SoilSurfaceResistance.yml
```

常用训练参数：`--batch_size`、`--learning_rate`、`--save_interval`、`--save_dir`、`--keep_checkpoint_max`、`--do_val`、`--log_iters`、`--seed`、`--device` 等，可通过 `python train.py --help` 查看。

多卡分布式训练（Linux，单机 4 卡）：

```bash
bash train.sh configs/SoilSurfaceResistance.yml 4
```


### 3. 输出

训练日志与模型快照默认保存在 `./output`（可通过配置中的 `work_dir` 或 `--save_dir` 修改）。

## 参与贡献

1. Fork 本仓库
2. 新建 Feat_xxx 分支
3. 提交代码
4. 新建 Pull Request

## 许可证

本项目采用 [Apache License 2.0](LICENSE) 开源许可证。
