import os
import glob
import re
from datetime import datetime
import numpy as np
from netCDF4 import Dataset

# ====================== 配置参数 ======================
path_csv = r"E:\\qcoder\\CoLMPy\\csv"          # csv 文件所在文件夹
path_output = r"E:\\qcoder\\CoLMPy\\csv"       # nc 输出文件夹

# 经纬度（与数据顺序一致）
lat = np.array([24.75, 24.25, 23.75, 23.25, 22.75, 22.25,
                21.75, 21.25, 20.75, 20.25])
lon = np.array([110.25, 110.75, 111.25, 111.75, 112.25, 112.75,
                113.25, 113.75, 114.25, 114.75])

NROWS_PER_LON = len(lat)    # 每 10 行代表 1 个经度，块内每行 1 个纬度


def csv2nc(csv_folder=path_csv, out_folder=path_output):
    """将 csv 文件夹中的 10x10 矩阵 csv 文件转换为 nc 文件。

    csv 格式: 单列 100 行数值，每 10 行一块代表 1 个经度，块内每行 1 个纬度；
              NaN 在 nc 中用 0 填充。
    """
    csv_files = sorted(glob.glob(os.path.join(csv_folder, '*.csv')))
    if not csv_files:
        raise FileNotFoundError(f'文件夹 {csv_folder} 中没有 csv 文件')

    for csv_path in csv_files:
        # 1. 读取数值：跳过空行，NaN 保留
        values = []
        with open(csv_path, 'r', encoding='utf-8') as f:
            for line in f:
                s = line.strip()
                if s:
                    values.append(float(s))

        n_expected = len(lon) * NROWS_PER_LON
        if len(values) != n_expected:
            raise ValueError(f'{os.path.basename(csv_path)} 数据行数 {len(values)} '
                             f'与期望 {n_expected} 不一致')

        # 2. reshape 为 (lon, lat)：每 10 行一块对应 1 个经度
        data = np.array(values, dtype=np.float64).reshape(len(lon), NROWS_PER_LON)

        # 3. NaN 用 0 填充
        n_nan = np.isnan(data).sum()
        data = np.nan_to_num(data, nan=0.0)

        # 4. 转置为 (lat, lon) 保存
        data = data.transpose()    # (lon, lat) → (lat, lon)

        out_name = os.path.splitext(os.path.basename(csv_path))[0] + '.nc'
        out_path = os.path.join(out_folder, out_name)
        print(f'{os.path.basename(csv_path)} -> {out_name}  (NaN {n_nan} 个已置 0)')

        with Dataset(out_path, 'w', format='NETCDF4') as dst:
            dst.createDimension('lat', len(lat))
            dst.createDimension('lon', len(lon))

            lat_out = dst.createVariable('lat', 'f8', ('lat',))
            lat_out[:] = lat
            lon_out = dst.createVariable('lon', 'f8', ('lon',))
            lon_out[:] = lon

            var_name = os.path.splitext(os.path.basename(csv_path))[0]
            var_out = dst.createVariable(var_name, 'f4', ('lat', 'lon'),
                                         zlib=True, complevel=4)
            var_out[:] = data

        print(f'  形状: {data.shape}, min={data.min():.2f}, max={data.max():.2f}, '
              f'0 值数量: {(data == 0).sum()}')

    print('csv -> nc 完成!')


def nc2csv2001(nc_path, out_csv_path, var_name='f_lfevpa', t_idx=None):
    """读取 nc 文件中的变量，保存为 csv 文件（与 Panoply 导出格式一致）。

    Panoply 格式: 按 (lon, lat, t) 顺序展开(t 为最内层循环)，每个时间步
    输出一行 `value,NaN`；仅输出至少有一个有效值的 (lon, lat) 对；
    每 10 行一块，块间空行。

    参数:
        nc_path:      nc 文件路径
        out_csv_path: 输出 csv 路径
        var_name:     变量名，默认 'f_lfevpa'
        t_idx:        指定时间步索引(仅导出该切片)；默认 None 时导出全部时间步
    """
    with Dataset(nc_path, 'r') as ds:
        if var_name not in ds.variables:
            raise KeyError(f'文件 {nc_path} 缺少变量 {var_name}')
        data = ds.variables[var_name][:]    # (lon, lat, t) masked array
        if np.ma.isMaskedArray(data):
            mask = data.mask
            filled = np.ma.filled(data, np.nan)
        else:
            mask = np.zeros(data.shape, dtype=bool)
            filled = data

    n_lon, n_lat, n_t = data.shape

    if t_idx is not None:
        # 单时间步模式: 仅导出指定切片，所有 (lon, lat) 都输出
        lines = []
        for li in range(n_lon):
            for lj in range(n_lat):
                v = filled[li, lj, t_idx]
                lines.append('NaN,NaN' if np.isnan(v) else f'{v:.14f},NaN')
    else:
        # Panoply 模式: 导出全部时间步，跳过整条经度全掩码的位置
        lines = []
        for li in range(n_lon):
            if mask[li].all():    # 该经度全部掩码 → 跳过
                continue
            for lj in range(n_lat):
                for t in range(n_t):
                    v = filled[li, lj, t]
                    lines.append('NaN' if np.isnan(v) else f'{v:.14f}')

    n_nan = sum(1 for l in lines if l.startswith('NaN'))

    with open(out_csv_path, 'w', encoding='utf-8', newline='') as f:
        for i, line in enumerate(lines):
            f.write(line + '\n')
            if (i + 1) % 10 == 0 and i + 1 < len(lines):
                f.write('\n')    # 每 10 行一块，块间空行

    t_info = f't={t_idx}' if t_idx is not None else 'all_t'
    print(f'{os.path.basename(nc_path)} [{var_name}, {t_info}] -> '
          f'{os.path.basename(out_csv_path)}  (NaN {n_nan} 个, 共 {len(lines)} 行)')
    print('nc -> csv 完成!')


def nc2csv2002(nc_path, out_csv_path, var_name='f_lfevpa', t_idx=None):
    """读取 nc 文件中的变量，保存为 csv 文件（与 Panoply 导出格式一致）。

    Panoply 格式: 按 (lon, lat, t) 行主序展开，跳过整条经度全 NaN 的块，
    每个位置写一行 `value,NaN`（NaN 位置为 `NaN,NaN`）；
    每 10 行一块，块间空行。

    参数:
        nc_path:      nc 文件路径
        out_csv_path: 输出 csv 路径
        var_name:     变量名，默认 'f_lfevpa'
        t_idx:        指定时间步索引(仅导出该切片)；默认 None 时导出全部时间步
    """
    with Dataset(nc_path, 'r') as ds:
        if var_name not in ds.variables:
            raise KeyError(f'文件 {nc_path} 缺少变量 {var_name}')
        data = ds.variables[var_name][:]    # (lon, lat, t) masked array
        if np.ma.isMaskedArray(data):
            filled = np.ma.filled(data, np.nan)
        else:
            filled = data

    n_lon, n_lat, n_t = data.shape

    if t_idx is not None:
        # 单时间步模式: 仅导出指定切片，所有 (lon, lat) 都输出
        lines = []
        for li in range(n_lon):
            for lj in range(n_lat):
                v = filled[li, lj, t_idx]
                lines.append('NaN' if np.isnan(v) else f'{v:.14f}')
    else:
        # Panoply 模式: 按 (lon, lat, t) 行主序展开
        # 跳过整条经度全 NaN 的块，其余每个位置输出一行 `value,NaN`
        lines = []
        for li in range(n_lon):
            if np.isnan(filled[li]).all():    # 该经度全部 NaN → 跳过
                continue
            for lj in range(n_lat):
                for t in range(n_t):
                    v = filled[li, lj, t]
                    lines.append('NaN,NaN' if np.isnan(v) else f'{repr(float(v))},NaN')

    n_nan = sum(1 for l in lines if l.startswith('NaN,NaN'))

    with open(out_csv_path, 'w', encoding='utf-8', newline='') as f:
        for i, line in enumerate(lines):
            f.write(line + '\r\n')
            if (i + 1) % 10 == 0 and i + 1 < len(lines):
                f.write('\r\n')    # 每 10 行一块，块间空行（与 Panoply 一致）

    t_info = f't={t_idx}' if t_idx is not None else 'all_t'
    print(f'{os.path.basename(nc_path)} [{var_name}, {t_info}] -> '
          f'{os.path.basename(out_csv_path)}  (NaN {n_nan} 个, 共 {len(lines)} 行)')
    print('nc -> csv 完成!')

def nc2csv2002_1(nc_path, out_csv_path, var_name='f_lfevpa', t_idx=None):
    """读取 nc 文件中的变量，保存为 csv 文件（与 Panoply 导出格式一致）。

    Panoply 格式: 按 (lon, lat, t) 行主序展开，跳过整条经度全 NaN 的块，
    每个位置写一行 `value,NaN`（NaN 位置为 `NaN,NaN`）；
    每 10 行一块，块间空行。

    参数:
        nc_path:      nc 文件路径
        out_csv_path: 输出 csv 路径
        var_name:     变量名，默认 'f_lfevpa'
        t_idx:        指定时间步索引(仅导出该切片)；默认 None 时导出全部时间步
    """
    with Dataset(nc_path, 'r') as ds:
        if var_name not in ds.variables:
            raise KeyError(f'文件 {nc_path} 缺少变量 {var_name}')
        data = ds.variables[var_name][:]    # (lon, lat, t) masked array
        if np.ma.isMaskedArray(data):
            filled = np.ma.filled(data, np.nan)
        else:
            filled = data

    n_lon, n_lat, n_t = data.shape

    if t_idx is not None:
        # 单时间步模式: 仅导出指定切片，所有 (lon, lat) 都输出
        lines = []
        for li in range(n_lon):
            for lj in range(n_lat):
                v = filled[li, lj, t_idx]
                lines.append('NaN' if np.isnan(v) else f'{v:.14f}')
    else:
        # Panoply 模式: 按 (lon, lat, t) 行主序展开
        # 跳过整条经度全 NaN 的块，其余每个位置输出一行 `value,NaN`
        lines = []
        for li in range(n_lon):
            if np.isnan(filled[li]).all():    # 该经度全部 NaN → 跳过
                continue
            for lj in range(n_lat):
                for t in range(n_t):
                    v = filled[li, lj, t]
                    lines.append('NaN' if np.isnan(v) else f'{repr(float(v))}')

    n_nan = sum(1 for l in lines if l.startswith('NaN'))

    with open(out_csv_path, 'w', encoding='utf-8', newline='') as f:
        for i, line in enumerate(lines):
            f.write(line + '\r\n')
            if (i + 1) % 10 == 0 and i + 1 < len(lines):
                f.write('\r\n')    # 每 10 行一块，块间空行（与 Panoply 一致）

    t_info = f't={t_idx}' if t_idx is not None else 'all_t'
    print(f'{os.path.basename(nc_path)} [{var_name}, {t_info}] -> '
          f'{os.path.basename(out_csv_path)}  (NaN {n_nan} 个, 共 {len(lines)} 行)')
    print('nc -> csv 完成!')


def extract_to_nc2002(folder, out_dir, variables=('f_lfevpa', 'f_lfevpa_ai'), t_idx=None):
    """按时间顺序读取 folder 中的每日 nc 文件，提取变量保存为新的 nc 文件。

    提取逻辑与 nc2csv 一致:
        - 掩码位置以 NaN 表示（不置 0）
        - 维度顺序与源文件一致 (lon, lat, t)，不做 transpose
        - t_idx=None 时保留全部时间步，输出形状 (time, lon, lat, step)，
          时间步不足的文件以 NaN 补齐
        - t_idx 指定时仅提取该时间步，输出形状 (time, lon, lat)

    参数:
        folder:    每日 nc 文件所在文件夹
        out_dir:   nc 输出文件夹
        variables: 要提取的变量名列表
        t_idx:     可选，时间步索引；None 表示保留全部时间步
    """
    # 1. 按文件名中的日期排序
    pat = re.compile(r'Guangdong_hist_(\d{4}-\d{2}-\d{2})\.nc')
    dated_files = []
    for fname in os.listdir(folder):
        m = pat.match(fname)
        if m:
            dated_files.append((datetime.strptime(m.group(1), '%Y-%m-%d'), fname))
    dated_files.sort()
    if not dated_files:
        raise FileNotFoundError(f'文件夹 {folder} 中没有 Guangdong_hist_*.nc 文件')
    dates, fnames = zip(*dated_files)
    print(f'共 {len(dates)} 个文件: {dates[0]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d}')

    # 2. 读取网格信息与最大时间步数
    with Dataset(os.path.join(folder, fnames[0]), 'r') as ds:
        lat = ds.variables['lat'][:].copy()
        lon = ds.variables['lon'][:].copy()
    max_t = 0
    for fname in fnames:
        with Dataset(os.path.join(folder, fname), 'r') as ds:
            max_t = max(max_t, ds.variables[variables[0]].shape[2])

    # 3. 逐日提取（(lon, lat, t) 顺序，与源文件一致）
    n = len(dates)
    n_lon = len(lon)
    n_lat = len(lat)

    shape =  (n, n_lon, n_lat)
    outputs = {var: np.full(shape, np.nan, dtype=np.float32) for var in variables}

    for i, fname in enumerate(fnames):
        with Dataset(os.path.join(folder, fname), 'r') as ds:
            for var in variables:
                if var not in ds.variables:
                    raise KeyError(f'文件 {fname} 缺少变量 {var}')
                data = ds.variables[var][:]    # (lon, lat, t)
                _, _, n_t = data.shape
                if np.ma.isMaskedArray(data):
                    filled = np.ma.filled(data, np.nan)
                else:
                    filled = data

                # 按 Panoply 顺序展开: 跳过整条经度全 NaN 的块，
                # 其余按 (lon, lat, t) 行主序逐位置取值
                lines = []
                for li in range(n_lon):
                    if np.isnan(filled[li]).all():    # 该经度全部 NaN → 跳过
                        continue
                    for lj in range(n_lat):
                        for t in range(n_t):
                            v = filled[li, lj, t]
                            lines.append('NaN' if np.isnan(v) else repr(float(v)))

                if len(lines) != len(lon) * NROWS_PER_LON:
                    print(f'  警告: {fname} 有效行数 {len(lines)} '
                          f'!= {len(lon) * NROWS_PER_LON}，跳过该文件')
                    continue

                output = np.array(lines, dtype=np.float64).reshape(len(lon), NROWS_PER_LON)
                output = np.nan_to_num(output, nan=0.0)
                # output = output.transpose()
                outputs[var][i,:,:] = output
        if (i + 1) % 100 == 0:
            print(f'  已处理 {i + 1}/{n} 天')

    # 4. 保存
    for var in variables:
        suffix = '' if t_idx is None else f'_t{t_idx}'
        out_path = os.path.join(out_dir,
                                f'{var}_{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}{suffix}.nc')
        print(f'保存: {out_path}')
        with Dataset(out_path, 'w', format='NETCDF4') as dst:
            dst.createDimension('time', n)
            dst.createDimension('lon', len(lon))
            dst.createDimension('lat', len(lat))
            # if t_idx is None:
            #     dst.createDimension('step', max_t)

            lat_out = dst.createVariable('lat', 'f8', ('lat',))
            lat_out[:] = lat
            lon_out = dst.createVariable('lon', 'f8', ('lon',))
            lon_out[:] = lon

            time_out = dst.createVariable('time', 'f4', ('time',))
            time_out.units = f'days since {dates[0]:%Y-%m-%d} 00:00:00'
            time_out[:] = np.arange(n, dtype=np.float32)

            dims = ('time', 'lon', 'lat')
            # dims = ('time', 'lon', 'lat', 'step') if t_idx is None else ('time', 'lon', 'lat')
            var_out = dst.createVariable(var, 'f4', dims, zlib=True, complevel=4)
            var_out.units = 'W/m2'
            var_out[:] = outputs[var]


    print('提取完成!')

# 针对转换异常，单独处理2002年数据
def extract_to_nc2002_1(folder, out_dir, variables=('f_lfevpa', 'f_lfevpa_ai'), t_idx=None):
    """按时间顺序读取 folder 中的每日 nc 文件，提取变量保存为新的 nc 文件。

    提取逻辑与 nc2csv 一致:
        - 掩码位置以 NaN 表示（不置 0）
        - 维度顺序与源文件一致 (lon, lat, t)，不做 transpose
        - t_idx=None 时保留全部时间步，输出形状 (time, lon, lat, step)，
          时间步不足的文件以 NaN 补齐
        - t_idx 指定时仅提取该时间步，输出形状 (time, lon, lat)

    参数:
        folder:    每日 nc 文件所在文件夹
        out_dir:   nc 输出文件夹
        variables: 要提取的变量名列表
        t_idx:     可选，时间步索引；None 表示保留全部时间步
    """
    # 1. 按文件名中的日期排序
    pat = re.compile(r'Guangdong_hist_(\d{4}-\d{2}-\d{2})\.nc')
    dated_files = []
    for fname in os.listdir(folder):
        m = pat.match(fname)
        if m:
            dated_files.append((datetime.strptime(m.group(1), '%Y-%m-%d'), fname))
    dated_files.sort()
    if not dated_files:
        raise FileNotFoundError(f'文件夹 {folder} 中没有 Guangdong_hist_*.nc 文件')
    dates, fnames = zip(*dated_files)
    print(f'共 {len(dates)} 个文件: {dates[0]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d}')

    # 2. 读取网格信息与最大时间步数
    with Dataset(os.path.join(folder, fnames[0]), 'r') as ds:
        lat = ds.variables['lat'][:].copy()
        lon = ds.variables['lon'][:].copy()
    max_t = 0
    for fname in fnames:
        with Dataset(os.path.join(folder, fname), 'r') as ds:
            max_t = max(max_t, ds.variables[variables[0]].shape[2])

    # 3. 逐日提取（(lon, lat, t) 顺序，与源文件一致）
    n = len(dates)
    n_lon = len(lon)
    n_lat = len(lat)

    shape =  (n, n_lon, n_lat)
    outputs = {var: np.full(shape, 0.0, dtype=np.float32) for var in variables}
    # outputs = {var: np.full(shape, np.nan, dtype=np.float32) for var in variables}
    index =0
    for i, fname in enumerate(fnames):
        index+=1
        if index==1:
            continue
        with Dataset(os.path.join(folder, fname), 'r') as ds:
            for var in variables:
                if var not in ds.variables:
                    raise KeyError(f'文件 {fname} 缺少变量 {var}')
                data = ds.variables[var][:]    # (lon, lat, t)
                _, _, n_t = data.shape
                if np.ma.isMaskedArray(data):
                    filled = np.ma.filled(data, np.nan)
                else:
                    filled = data

                # 按 Panoply 顺序展开: 跳过整条经度全 NaN 的块，
                # 其余按 (lon, lat, t) 行主序逐位置取值
                lines = []
                for li in range(n_lon):
                    if np.isnan(filled[li]).all():    # 该经度全部 NaN → 跳过
                        continue
                    for lj in range(n_lat):
                        for t in range(n_t):
                            v = filled[li, lj, t]
                            lines.append('NaN' if np.isnan(v) else repr(float(v)))

                # if len(lines) != len(lon) * NROWS_PER_LON:
                #     print(f'  警告: {fname} 有效行数 {len(lines)} '
                #           f'!= {len(lon) * NROWS_PER_LON}，跳过该文件')
                #     continue

                output = np.array(lines, dtype=np.float64).reshape(len(lon), NROWS_PER_LON)
                output = np.nan_to_num(output, nan=0.0)
                # output = output.transpose()
                outputs[var][i,:,:] = output
        if (i + 1) % 100 == 0:
            print(f'  已处理 {i + 1}/{n} 天')

    # 4. 保存
    for var in variables:
        suffix = '' if t_idx is None else f'_t{t_idx}'
        out_path = os.path.join(out_dir,
                                f'{var}_{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}{suffix}.nc')
        print(f'保存: {out_path}')
        with Dataset(out_path, 'w', format='NETCDF4') as dst:
            dst.createDimension('time', n)
            dst.createDimension('lon', len(lon))
            dst.createDimension('lat', len(lat))
            # if t_idx is None:
            #     dst.createDimension('step', max_t)

            lat_out = dst.createVariable('lat', 'f8', ('lat',))
            lat_out[:] = lat
            lon_out = dst.createVariable('lon', 'f8', ('lon',))
            lon_out[:] = lon

            time_out = dst.createVariable('time', 'f4', ('time',))
            time_out.units = f'days since {dates[0]:%Y-%m-%d} 00:00:00'
            time_out[:] = np.arange(n, dtype=np.float32)

            dims = ('time', 'lon', 'lat')
            # dims = ('time', 'lon', 'lat', 'step') if t_idx is None else ('time', 'lon', 'lat')
            var_out = dst.createVariable(var, 'f4', dims, zlib=True, complevel=4)
            var_out.units = 'W/m2'
            var_out[:] = outputs[var]

# 对固定位置设置为0
def extract_to_nc2002_2(folder, out_dir, variables=('f_lfevpa', 'f_lfevpa_ai'), t_idx=None):
    """按时间顺序读取 folder 中的每日 nc 文件，提取变量保存为新的 nc 文件。

    提取逻辑与 nc2csv 一致:
        - 掩码位置以 NaN 表示（不置 0）
        - 维度顺序与源文件一致 (lon, lat, t)，不做 transpose
        - t_idx=None 时保留全部时间步，输出形状 (time, lon, lat, step)，
          时间步不足的文件以 NaN 补齐
        - t_idx 指定时仅提取该时间步，输出形状 (time, lon, lat)

    参数:
        folder:    每日 nc 文件所在文件夹
        out_dir:   nc 输出文件夹
        variables: 要提取的变量名列表
        t_idx:     可选，时间步索引；None 表示保留全部时间步
    """
    # 1. 按文件名中的日期排序
    pat = re.compile(r'Guangdong_hist_(\d{4}-\d{2}-\d{2})\.nc')
    dated_files = []
    for fname in os.listdir(folder):
        m = pat.match(fname)
        if m:
            dated_files.append((datetime.strptime(m.group(1), '%Y-%m-%d'), fname))
    dated_files.sort()
    if not dated_files:
        raise FileNotFoundError(f'文件夹 {folder} 中没有 Guangdong_hist_*.nc 文件')
    dates, fnames = zip(*dated_files)
    print(f'共 {len(dates)} 个文件: {dates[0]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d}')

    # 2. 读取网格信息与最大时间步数
    with Dataset(os.path.join(folder, fnames[0]), 'r') as ds:
        lat = ds.variables['lat'][:].copy()
        lon = ds.variables['lon'][:].copy()
    max_t = 0
    for fname in fnames:
        with Dataset(os.path.join(folder, fname), 'r') as ds:
            max_t = max(max_t, ds.variables[variables[0]].shape[2])

    # 3. 逐日提取（(lon, lat, t) 顺序，与源文件一致）
    n = len(dates)
    n_lon = len(lon)
    n_lat = len(lat)

    shape =  (n, n_lon, n_lat)
    outputs = {var: np.full(shape, 0.0, dtype=np.float32) for var in variables}
    # outputs = {var: np.full(shape, np.nan, dtype=np.float32) for var in variables}
    index =0
    for i, fname in enumerate(fnames):
        index+=1
        if index==1:
            continue
        with Dataset(os.path.join(folder, fname), 'r') as ds:
            for var in variables:
                if var not in ds.variables:
                    raise KeyError(f'文件 {fname} 缺少变量 {var}')
                data = ds.variables[var][:]    # (lon, lat, t)
                _, _, n_t = data.shape
                if np.ma.isMaskedArray(data):
                    filled = np.ma.filled(data, np.nan)
                else:
                    filled = data

                # 按 Panoply 顺序展开: 跳过整条经度全 NaN 的块，
                # 其余按 (lon, lat, t) 行主序逐位置取值
                lines = []
                for li in range(n_lon):
                    if np.isnan(filled[li]).all():    # 该经度全部 NaN → 跳过
                        continue
                    for lj in range(n_lat):
                        for t in range(n_t):
                            v = filled[li, lj, t]
                            lines.append('NaN' if np.isnan(v) else repr(float(v)))

                # if len(lines) != len(lon) * NROWS_PER_LON:
                #     print(f'  警告: {fname} 有效行数 {len(lines)} '
                #           f'!= {len(lon) * NROWS_PER_LON}，跳过该文件')
                #     continue

                output = np.array(lines, dtype=np.float64).reshape(len(lon), NROWS_PER_LON)
                output = np.nan_to_num(output, nan=0.0)
                # output = output.transpose()
                outputs[var][i,:,:] = output
                # 强制指定经纬度位置为 0
                zero_positions = [
                    (2, 7),   # (21.25, 111.25)
                    (6, 6),   # (21.75, 113.25)
                    (7, 6),   # (21.75, 113.75)
                    (8, 6),   # (21.75, 114.25)
                    (9, 5),   # (22.25, 114.75)
                ]
                for lon_idx, lat_idx in zero_positions:
                    outputs[var][i, lon_idx, lat_idx] = 0.0
                # 指定经纬度赋值为周围非零点的平均值
                avg_positions = [
                    (6, 4),   # (22.75, 113.25)
                    (6, 2),   # (23.75, 113.25)
                ]
                for lon_idx, lat_idx in avg_positions:
                    lon0 = max(lon_idx - 1, 0)
                    lon1 = min(lon_idx + 2, n_lon)
                    lat0 = max(lat_idx - 1, 0)
                    lat1 = min(lat_idx + 2, n_lat)
                    neighbors = outputs[var][i, lon0:lon1, lat0:lat1].copy()
                    neighbors[lon_idx - lon0, lat_idx - lat0] = 0.0    # 排除自身
                    nz = neighbors[neighbors != 0.0]
                    if nz.size > 0:
                        outputs[var][i, lon_idx, lat_idx] = nz.mean()
        if (i + 1) % 100 == 0:
            print(f'  已处理 {i + 1}/{n} 天')

    # 4. 保存
    for var in variables:
        suffix = '' if t_idx is None else f'_t{t_idx}'
        out_path = os.path.join(out_dir,
                                f'{var}_{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}{suffix}.nc')
        print(f'保存: {out_path}')
        with Dataset(out_path, 'w', format='NETCDF4') as dst:
            dst.createDimension('time', n)
            dst.createDimension('lon', len(lon))
            dst.createDimension('lat', len(lat))
            # if t_idx is None:
            #     dst.createDimension('step', max_t)

            lat_out = dst.createVariable('lat', 'f8', ('lat',))
            lat_out[:] = lat
            lon_out = dst.createVariable('lon', 'f8', ('lon',))
            lon_out[:] = lon

            time_out = dst.createVariable('time', 'f4', ('time',))
            time_out.units = f'days since {dates[0]:%Y-%m-%d} 00:00:00'
            time_out[:] = np.arange(n, dtype=np.float32)

            dims = ('time', 'lon', 'lat')
            # dims = ('time', 'lon', 'lat', 'step') if t_idx is None else ('time', 'lon', 'lat')
            var_out = dst.createVariable(var, 'f4', dims, zlib=True, complevel=4)
            var_out.units = 'W/m2'
            var_out[:] = outputs[var]



def extract_to_nc2001(folder, out_dir, variables=('f_lfevpa', 'f_lfevpa_ai'), t_idx=None):
    """按时间顺序读取 folder 中的每日 nc 文件，提取变量保存为新的 nc 文件。

    提取逻辑与 nc2csv 一致:
        - 掩码位置以 NaN 表示（不置 0）
        - 维度顺序与源文件一致 (lon, lat, t)，不做 transpose
        - t_idx=None 时保留全部时间步，输出形状 (time, lon, lat, step)，
          时间步不足的文件以 NaN 补齐
        - t_idx 指定时仅提取该时间步，输出形状 (time, lon, lat)

    参数:
        folder:    每日 nc 文件所在文件夹
        out_dir:   nc 输出文件夹
        variables: 要提取的变量名列表
        t_idx:     可选，时间步索引；None 表示保留全部时间步
    """
    # 1. 按文件名中的日期排序
    pat = re.compile(r'Guangdong_hist_(\d{4}-\d{2}-\d{2})\.nc')
    dated_files = []
    for fname in os.listdir(folder):
        m = pat.match(fname)
        if m:
            dated_files.append((datetime.strptime(m.group(1), '%Y-%m-%d'), fname))
    dated_files.sort()
    if not dated_files:
        raise FileNotFoundError(f'文件夹 {folder} 中没有 Guangdong_hist_*.nc 文件')
    dates, fnames = zip(*dated_files)
    print(f'共 {len(dates)} 个文件: {dates[0]:%Y-%m-%d} ~ {dates[-1]:%Y-%m-%d}')

    # 2. 读取网格信息与最大时间步数
    with Dataset(os.path.join(folder, fnames[0]), 'r') as ds:
        lat = ds.variables['lat'][:].copy()
        lon = ds.variables['lon'][:].copy()
    max_t = 0
    for fname in fnames:
        with Dataset(os.path.join(folder, fname), 'r') as ds:
            max_t = max(max_t, ds.variables[variables[0]].shape[2])

    # 3. 逐日提取（(lon, lat, t) 顺序，与源文件一致）
    n = len(dates)
    n_lon = len(lon)
    n_lat = len(lat)
    # if t_idx is None:
    #     shape = (n, len(lon), len(lat), max_t)
    # else:
    #     shape = (n, len(lon), len(lat))
    shape =  (n, n_lon, n_lat)
    outputs = {var: np.full(shape, np.nan, dtype=np.float32) for var in variables}

    for i, fname in enumerate(fnames):
        with Dataset(os.path.join(folder, fname), 'r') as ds:
            for var in variables:
                if var not in ds.variables:
                    raise KeyError(f'文件 {fname} 缺少变量 {var}')
                data = ds.variables[var][:]    # (lon, lat, t)
                _, _, n_t = data.shape
                if np.ma.isMaskedArray(data):
                    mask = data.mask
                    filled = np.ma.filled(data, np.nan)
                else:
                    mask = np.zeros(data.shape, dtype=bool)
                    filled = data

                # Panoply 模式: 导出全部时间步，跳过整条经度全掩码的位置
                lines = []
                for li in range(n_lon):
                    if mask[li].all():    # 该经度全部掩码 → 跳过
                        continue
                    for lj in range(n_lat):
                        for t in range(n_t):
                            v = filled[li, lj, t]
                            if v>86.2:
                                v = 86.2
                            lines.append('NaN' if np.isnan(v) else f'{v:.14f}')

                output = np.array(lines, dtype=np.float64).reshape(len(lon), NROWS_PER_LON)
                output = np.nan_to_num(output, nan=0.0)
                # output = output.transpose()
                outputs[var][i] = output
        if (i + 1) % 100 == 0:
            print(f'  已处理 {i + 1}/{n} 天')

    # 4. 保存
    for var in variables:
        suffix = '' if t_idx is None else f'_t{t_idx}'
        out_path = os.path.join(out_dir,
                                f'{var}_{dates[0]:%Y%m%d}_{dates[-1]:%Y%m%d}{suffix}.nc')
        print(f'保存: {out_path}')
        with Dataset(out_path, 'w', format='NETCDF4') as dst:
            dst.createDimension('time', n)
            dst.createDimension('lon', len(lon))
            dst.createDimension('lat', len(lat))
            # if t_idx is None:
            #     dst.createDimension('step', max_t)

            lat_out = dst.createVariable('lat', 'f8', ('lat',))
            lat_out[:] = lat
            lon_out = dst.createVariable('lon', 'f8', ('lon',))
            lon_out[:] = lon

            time_out = dst.createVariable('time', 'f4', ('time',))
            time_out.units = f'days since {dates[0]:%Y-%m-%d} 00:00:00'
            time_out[:] = np.arange(n, dtype=np.float32)

            dims = ('time', 'lon', 'lat')
            # dims = ('time', 'lon', 'lat', 'step') if t_idx is None else ('time', 'lon', 'lat')
            var_out = dst.createVariable(var, 'f4', dims, zlib=True, complevel=4)
            var_out.units = 'W/m2'
            var_out[:] = outputs[var]

        v = outputs[var]
        print(f'  形状: {v.shape}, NaN 数量: {np.isnan(v).sum()}')

    print('提取完成!')


if __name__ == '__main__':
    # ============ 方法 1: csv 转 nc ============
    # csv2nc()

    # ============ 方法 2: nc 转 csv ============
    # nc2nc_path = r'E:\data\python_new\history_2002_128_3600_val2\Guangdong_hist_2001-01-01.nc'
    # out_csv = os.path.join(path_csv, 'Guangdong_hist_2001-01-01_f_lfevpa.csv')
    # nc2csv2001(nc2nc_path, out_csv, var_name='f_lfevpa')

    # nc2nc_path = r'E:\data\python_new\history_2002_128_3600_val2\Guangdong_hist_2002-01-02.nc'
    # out_csv = os.path.join(path_csv, 'Guangdong_hist_2002-01-02_f_lfevpa.csv')
    # nc2csv2002(nc2nc_path, out_csv, var_name='f_lfevpa')

    # nc2nc_path = r'E:\data\python_new\history_2002_128_3600_val2\Guangdong_hist_2002-01-02.nc'
    # out_csv = os.path.join(path_csv, 'Guangdong_hist_2002-01-02_f_lfevpa.csv')
    # nc2csv2002_1(nc2nc_path, out_csv, var_name='f_lfevpa')

    # nc2nc_path = r'E:\data\python_new\history_2002_128_val_14400_aisimultion\Guangdong_hist_2002-01-28.nc'
    # out_csv = os.path.join(path_csv, 'Guangdong_hist_2002-01-28_f_lfevpa.csv')
    # nc2csv2002_1(nc2nc_path, out_csv, var_name='f_lfevpa')
    

    # # ============ 方法 3: 文件夹批量提取 -> nc ============
    # extract_to_nc2001(r'E:\data\python_new\history_2002_128_3600_val1', r'E:\data\GLEAM')
    # extract_to_nc2002(r'E:\data\python_new\history_2002_128_3600_val2', r'E:\data\GLEAM')

    # extract_to_nc2002_1(r'E:\data\python_new\history_2002_128_3600_val2', r'E:\data\GLEAM')
    # extract_to_nc2002_2(r'E:\data\python_new\history_2002_128_3600_val2', r'E:\data\GLEAM')
    extract_to_nc2002_2(r'E:\data\python_new\history_2002_128_14400_val', r'E:\data\GLEAM')
    # extract_to_nc2002_2(r'E:\data\python_new\history_2002_128_7200_val_3600model', r'E:\data\GLEAM')
    # extract_to_nc2002_2(r'E:\data\python_new\history2002_128_7200_val', r'E:\data\GLEAM')
