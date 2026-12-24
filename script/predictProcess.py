import os
from datetime import datetime, timedelta
import numpy as np
from netCDF4 import Dataset

# ====================== 配置参数 ======================
path_predict = "E:\\data\\python_new\\history_2002_128_3600_val1"
path_output_lfevpa = "E:\\data\\GLEAM\\f_lfevpa_2002_10x10.nc"
path_output_lfevpa_ai = "E:\\data\\GLEAM\\f_lfevpa_ai_2002_10x10.nc"

YEAR = 2002
NDAYS = 365

# ====================== 1. 从首个文件读取网格信息 ======================
start_date = datetime(YEAR, 1, 1)
first_file = os.path.join(path_predict, f'Guangdong_hist_2002-01-01.nc')
with Dataset(first_file, 'r') as ds:
    lat = ds.variables['lat'][:].copy()
    lon = ds.variables['lon'][:].copy()

print(f'网格: lat [{lat[0]:.2f}..{lat[-1]:.2f}], lon [{lon[0]:.2f}..{lon[-1]:.2f}]')

# ====================== 2. 逐日读取预测文件 ======================
dates = [start_date + timedelta(days=i) for i in range(NDAYS)]
vars_to_read = ['f_lfevpa', 'f_lfevpa_ai']
outputs = {var: np.zeros((NDAYS, len(lat), len(lon)), dtype=np.float32)
           for var in vars_to_read}

for i, date in enumerate(dates):
    fname = f'Guangdong_hist_{date.strftime("%Y-%m-%d")}.nc'
    fpath = os.path.join(path_predict, fname)
    if not os.path.exists(fpath):
        print(f'警告: 文件不存在 {fname}，该日置 0')
        continue

    with Dataset(fpath, 'r') as ds:
        for var in vars_to_read:
            if var not in ds.variables:
                raise KeyError(f'文件 {fname} 缺少变量 {var}')
            data = ds.variables[var][:]    # (lon, lat, t)
            data = np.ma.filled(data, np.nan) if np.ma.isMaskedArray(data) else data
            # 取 time 维第 3 个切片(索引2)，t<3 的文件取最后一个切片
            t_idx = min(2, data.shape[2] - 1)
            outputs[var][i] = data[:, :, t_idx].transpose()   # (lon, lat) → (lat, lon)

    if (i + 1) % 50 == 0:
        print(f'  已处理 {i + 1}/{NDAYS} 天')

# ====================== 3. NaN 用 0 填充 ======================
for var in vars_to_read:
    outputs[var] = np.nan_to_num(outputs[var], nan=0.0)

# ====================== 4. 保存为 nc 文件 ======================
path_outputs = {
    'f_lfevpa': path_output_lfevpa,
    'f_lfevpa_ai': path_output_lfevpa_ai,
}

for var in vars_to_read:
    outpath = path_outputs[var]
    print(f'保存: {outpath}')
    with Dataset(outpath, 'w', format='NETCDF4') as dst:
        dst.createDimension('time', NDAYS)
        dst.createDimension('lat', len(lat))
        dst.createDimension('lon', len(lon))

        lat_out = dst.createVariable('lat', 'f8', ('lat',))
        lat_out[:] = lat
        lon_out = dst.createVariable('lon', 'f8', ('lon',))
        lon_out[:] = lon

        time_out = dst.createVariable('time', 'f4', ('time',))
        time_out.units = f'days since {YEAR}-01-01 00:00:00'
        time_out[:] = np.arange(NDAYS, dtype=np.float32)

        var_out = dst.createVariable(var, 'f4', ('time', 'lat', 'lon'),
                                     zlib=True, complevel=4)
        var_out.units = 'W/m2'
        var_out[:] = outputs[var]

    v = outputs[var]
    print(f'  形状: {v.shape}, min={v.min():.2f}, max={v.max():.2f}, mean={v.mean():.2f}, '
          f'0 值数量: {(v == 0).sum()}')

print('完成!')