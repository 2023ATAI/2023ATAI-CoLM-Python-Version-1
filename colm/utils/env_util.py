import sys
import os
import os.path as osp
import subprocess
from collections import defaultdict
from functools import partial
import warnings
# import platform
# import torch.multiprocessing as mp
# import torch
# from .data_parallel import MMDataParallel
# from .distributed import MMDistributedDataParallel
# from .data_parallel_util import MLUDataParallel
# from .distributed_util import MLUDistributedDataParallel
from packaging.version import parse

# TORCH_VERSION = torch.__version__

# dp_factory = {'cuda': MMDataParallel, 'cpu': MMDataParallel}

# ddp_factory = {'cuda': MMDistributedDataParallel}


def digit_version(version_str: str, length: int = 4):
    """Convert a version string into a tuple of integers.

    This method is usually used for comparing two versions. For pre-release
    versions: alpha < beta < rc.

    Args:
        version_str (str): The version string.
        length (int): The maximum number of version levels. Default: 4.

    Returns:
        tuple[int]: The version info in digits (integers).
    """
    assert 'parrots' not in version_str
    version = parse(version_str)
    assert version.release, f'failed to parse version {version_str}'
    release = list(version.release)
    release = release[:length]
    if len(release) < length:
        release = release + [0] * (length - len(release))
    if version.is_prerelease:
        mapping = {'a': -3, 'b': -2, 'rc': -1}
        val = -4
        # version.pre can be None
        if version.pre:
            if version.pre[0] not in mapping:
                warnings.warn(f'unknown prerelease version {version.pre[0]}, '
                              'version checking may go wrong')
            else:
                val = mapping[version.pre[0]]
            release.extend([val, version.pre[-1]])
        else:
            release.extend([val, 0])

    elif version.is_postrelease:
        release.extend([1, version.post])  # type: ignore
    else:
        release.extend([0, 0])
    return tuple(release)


# def build_dp(model, device='cuda', dim=0, *args, **kwargs):
#     """build DataParallel module by device type.

#     if device is cuda, return a MMDataParallel model; if device is mlu,
#     return a MLUDataParallel model.

#     Args:
#         model (:class:`nn.Module`): model to be parallelized.
#         device (str): device type, cuda, cpu or mlu. Defaults to cuda.
#         dim (int): Dimension used to scatter the data. Defaults to 0.

#     Returns:
#         nn.Module: the model to be parallelized.
#     """
#     if device == 'cuda':
#         model = model.cuda()
#     elif device == 'mlu':
#         dp_factory['mlu'] = MLUDataParallel
#         model = model.mlu()

#     return dp_factory[device](model, dim=dim, *args, **kwargs)


# def build_ddp(model, device='cuda', *args, **kwargs):
#     """Build DistributedDataParallel module by device type.

#     If device is cuda, return a MMDistributedDataParallel model;
#     if device is mlu, return a MLUDistributedDataParallel model.

#     Args:
#         model (:class:`nn.Module`): module to be parallelized.
#         device (str): device type, mlu or cuda.

#     Returns:
#         :class:`nn.Module`: the module to be parallelized

#     References:
#         .. [1] https://pytorch.org/docs/stable/generated/torch.nn.parallel.
#                      DistributedDataParallel.html
#     """
#     assert device in ['cuda', 'mlu'], 'Only available for cuda or mlu devices.'
#     if device == 'cuda':
#         model = model.cuda()
#     elif device == 'mlu':
#         ddp_factory['mlu'] = MLUDistributedDataParallel
#         model = model.mlu()

#     return ddp_factory[device](model, *args, **kwargs)


def collect_env():
    """Collect the information of the running environments."""
    env_info = collect_base_env()
    env_info['SQ'] = "1.0.0" + '+' + get_git_hash()[:7]
    return env_info


def get_device():
    """Returns an available device, cpu or cuda."""
    # is_gpu_available = torch.cuda.is_available()
    is_gpu_available =True
    return 'cuda' if is_gpu_available else 'cpu'

def _minimal_ext_cmd(cmd):
    # construct minimal environment
    env = {}
    for k in ['SYSTEMROOT', 'PATH', 'HOME']:
        v = os.environ.get(k)
        if v is not None:
            env[k] = v
    # LANGUAGE is used on win32
    env['LANGUAGE'] = 'C'
    env['LANG'] = 'C'
    env['LC_ALL'] = 'C'
    out = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, env=env).communicate()[0]
    return out

def get_git_hash(fallback='unknown', digits=None):
    """Get the git hash of the current repo.

    Args:
        fallback (str, optional): The fallback string when git hash is
            unavailable. Defaults to 'unknown'.
        digits (int, optional): kept digits of the hash. Defaults to None,
            meaning all digits are kept.

    Returns:
        str: Git commit hash.
    """

    if digits is not None and not isinstance(digits, int):
        raise TypeError('digits must be None or an integer')

    try:
        out = _minimal_ext_cmd(['git', 'rev-parse', 'HEAD'])
        sha = out.strip().decode('ascii')
        if digits is not None:
            sha = sha[:digits]
    except OSError:
        sha = fallback

    return sha

# def _get_cuda_home():
#     if TORCH_VERSION == 'parrots':
#         from parrots.utils.build_extension import CUDA_HOME
#     else:
#         if is_rocm_pytorch():
#             from torch.utils.cpp_extension import ROCM_HOME
#             CUDA_HOME = ROCM_HOME
#         else:
#             from torch.utils.cpp_extension import CUDA_HOME
#     return CUDA_HOME

def collect_base_env():
    """Collect the information of the running environments.

    Returns:
        dict: The environment information. The following fields are contained.

            - sys.platform: The variable of ``sys.platform``.
            - Python: Python version.
            - CUDA available: Bool, indicating if CUDA is available.
            - GPU devices: Device type of each GPU.
            - CUDA_HOME (optional): The env var ``CUDA_HOME``.
            - NVCC (optional): NVCC version.
            - GCC: GCC version, "n/a" if GCC is not installed.
            - MSVC: Microsoft Virtual C++ Compiler version, Windows only.
            - PyTorch: PyTorch version.
            - PyTorch compiling details: The output of \
                ``torch.__config__.show()``.
            - TorchVision (optional): TorchVision version.
            - OpenCV: OpenCV version.
            - MMCV: MMCV version.
            - MMCV Compiler: The GCC version for compiling MMCV ops.
            - MMCV CUDA Compiler: The CUDA version for compiling MMCV ops.
    """
    env_info = {}
    env_info['sys.platform'] = sys.platform
    env_info['Python'] = sys.version.replace('\n', '')

    # cuda_available = torch.cuda.is_available()
    # env_info['CUDA available'] = cuda_available

    # if cuda_available:
    #     devices = defaultdict(list)
    #     for k in range(torch.cuda.device_count()):
    #         devices[torch.cuda.get_device_name(k)].append(str(k))
    #     for name, device_ids in devices.items():
    #         env_info['GPU ' + ','.join(device_ids)] = name
        
    #     CUDA_HOME = _get_cuda_home()
    #     env_info['CUDA_HOME'] = CUDA_HOME

    #     if CUDA_HOME is not None and osp.isdir(CUDA_HOME):
    #         if CUDA_HOME == '/opt/rocm':
    #             try:
    #                 nvcc = osp.join(CUDA_HOME, 'hip/bin/hipcc')
    #                 nvcc = subprocess.check_output(
    #                     f'"{nvcc}" --version', shell=True)
    #                 nvcc = nvcc.decode('utf-8').strip()
    #                 release = nvcc.rfind('HIP version:')
    #                 build = nvcc.rfind('')
    #                 nvcc = nvcc[release:build].strip()
    #             except subprocess.SubprocessError:
    #                 nvcc = 'Not Available'
    #         else:
    #             try:
    #                 nvcc = osp.join(CUDA_HOME, 'bin/nvcc')
    #                 nvcc = subprocess.check_output(f'"{nvcc}" -V', shell=True)
    #                 nvcc = nvcc.decode('utf-8').strip()
    #                 release = nvcc.rfind('Cuda compilation tools')
    #                 build = nvcc.rfind('Build ')
    #                 nvcc = nvcc[release:build].strip()
    #             except subprocess.SubprocessError:
    #                 nvcc = 'Not Available'
    #         env_info['NVCC'] = nvcc

    try:
        # Check C++ Compiler.
        # For Unix-like, sysconfig has 'CC' variable like 'gcc -pthread ...',
        # indicating the compiler used, we use this to get the compiler name
        import sysconfig
        cc = sysconfig.get_config_var('CC')
        if cc:
            cc = osp.basename(cc.split()[0])
            cc_info = subprocess.check_output(f'{cc} --version', shell=True)
            env_info['GCC'] = cc_info.decode('utf-8').partition(
                '\n')[0].strip()
        else:
            # on Windows, cl.exe is not in PATH. We need to find the path.
            # distutils.ccompiler.new_compiler() returns a msvccompiler
            # object and after initialization, path to cl.exe is found.
            import locale
            import os
            from distutils.ccompiler import new_compiler
            ccompiler = new_compiler()
            ccompiler.initialize()
            cc = subprocess.check_output(
                f'{ccompiler.cc}', stderr=subprocess.STDOUT, shell=True)
            encoding = os.device_encoding(
                sys.stdout.fileno()) or locale.getpreferredencoding()
            env_info['MSVC'] = cc.decode(encoding).partition('\n')[0].strip()
            env_info['GCC'] = 'n/a'
    except subprocess.CalledProcessError:
        env_info['GCC'] = 'n/a'

    # env_info['PyTorch'] = torch.__version__

    return env_info