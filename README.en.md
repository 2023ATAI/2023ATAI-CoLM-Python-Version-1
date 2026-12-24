# CoLM2024-AI (CoLMPy)

## Introduction

A Python implementation of the Common Land Model (CoLM). This project ports the core land-surface physical processes of CoLM into Python and introduces AI-based parameterization schemes for:

- Debugging various parameterization schemes in the model, e.g. AI parameterizations of canopy interception and soil surface resistance;
- Controlled experiments comparing traditional physical parameterizations with AI parameterizations;
- Multi-platform (Linux / Windows) model development and validation.

## Key Features

- Complete land-surface physics: multi-layer snow, soil water and heat, runoff and hillslope routing, lakes, glaciers, canopy radiation, etc.;
- AI parameterization: PyTorch-based LSTM / ImprovedLSTM / CNN-LSTM models that can replace parameterizations such as soil surface resistance;
- High performance: numba JIT acceleration of core physics and MPI distributed parallelism via mpi4py;
- Data I/O: gridded / vector / block NetCDF input and output based on netCDF4;
- Flexible training framework: YAML-driven configuration with single- and multi-GPU distributed training.

## Software Architecture

```
CoLMPy
├── colm
│   ├── core        # CoLM physics kernel (soil / snow / hydrology / lakes / canopy, etc.)
│   ├── models
│   │   ├── dl      # Deep learning models (LSTM / ImprovedLSTM / CNN-LSTM)
│   │   ├── loss    # Loss functions
│   │   └── ph      # Physical parameterization schemes (e.g. soil surface resistance)
│   ├── datasets    # Forcing and observation data loaders, samplers
│   └── utils       # Config parsing, logging, builders and other utilities
├── configs         # Runtime configuration (yml)
│   ├── models      # Model configs
│   ├── datasets    # Dataset configs
│   └── landmodels  # Land model configs (namelist / forcing / history / simulation)
├── script          # Data analysis and plotting scripts (optional dependencies)
├── train.py        # Training entry point
├── train.sh        # Multi-GPU distributed launch script (Linux)
├── setup.py        # Install script (provides colm-train / colm-launch commands)
└── requirements.txt
```

## Requirements

- Python >= 3.8
- Linux or Windows
- GPU optional (CPU-only runs are supported); multi-GPU training requires a CUDA-enabled PyTorch

## Installation

1. Clone the repository:

   ```bash
   git clone <repository-url> CoLMPy
   cd CoLMPy
   ```

2. Install PyTorch: follow the official guide to install the build matching your CUDA version, e.g. CUDA 12.1:

   ```bash
   pip install torch --index-url https://download.pytorch.org/whl/cu121
   ```

3. Install the remaining dependencies:

   ```bash
   pip install -r requirements.txt
   ```

4. (Optional) Install this repository to get the `colm-train` / `colm-launch` commands:

   ```bash
   pip install -e .
   # If you need the data analysis and plotting scripts under script/:
   pip install -e ".[analysis]"
   ```

## Getting Started

### 1. Prepare the configuration

Edit [configs/SoilSurfaceResistance.yml](configs/SoilSurfaceResistance.yml) (or write your own config file):

| Field | Description |
| --- | --- |
| `path_root` | Root directory of the configs (where `configs` lives) |
| `path_data` | Path to the forcing data |
| `path_obs` | Path to the observation data |
| `is_ai` | Whether to enable AI parameterization |
| `is_val` | Whether to run validation in AI mode |
| `is_pretrain` | Whether to load a pretrained model |
| `max_epoch` | Number of AI training epochs |
| `model_soil_resistance` | Soil surface resistance model: `CoLM_SoilSurfaceResistance` / `lstm` / `ImprovedLSTMModel` / `CNNLSTMModel` |
| `file_define` / `file_run` / `file_landmodel` / `file_forcing` / `file_history` / `file_simulation` | Land model configuration files |

### 2. Launch training

Single GPU / CPU training:

```bash
python train.py --config configs/SoilSurfaceResistance.yml
```

Common training options: `--batch_size`, `--learning_rate`, `--save_interval`, `--save_dir`, `--keep_checkpoint_max`, `--do_val`, `--log_iters`, `--seed`, `--device`, etc. Run `python train.py --help` for the full list.

Multi-GPU distributed training (Linux, 4 GPUs on one node):

```bash
bash train.sh configs/SoilSurfaceResistance.yml 4
```

Cross-platform multi-GPU training (after installing this repository, equivalent to `train.sh`):

```bash
colm-launch configs/SoilSurfaceResistance.yml 4
# Or use the single-process entry point directly:
colm-train configs/SoilSurfaceResistance.yml
```

### 3. Outputs

Training logs and model snapshots are saved to `./output` by default (configurable via `work_dir` in the config or `--save_dir`).

## Contribution

1. Fork the repository
2. Create a Feat_xxx branch
3. Commit your code
4. Create a Pull Request

## License

This project is released under the [Apache License 2.0](LICENSE).
