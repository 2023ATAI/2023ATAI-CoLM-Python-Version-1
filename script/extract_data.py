import numpy as np
from netCDF4 import Dataset
from scipy import stats
import os


# 主程序
if __name__ == "__main__":
    # 指定nc文件所在目录
    path_input = 'E:\\data\\GLEAM\\Et_2001_GLEAM_v4.1a_new_remapped.nc'
    path_output = 'E:\\data\\GLEAM\\Et_2001_GLEAM_v4.1a_new_remapped_10.nc'

    # path_input = 'E:\\data\\GLEAM\\Et_2002_GLEAM_v4.1a_new_remapped.nc'
    # path_output = 'E:\\data\\GLEAM\\Et_2002_GLEAM_v4.1a_new_remapped_10.nc'

    # 目标经纬度范围
    lat_min, lat_max = 20.0, 25.0
    lon_min, lon_max = 110.0, 115.0

    print(f'读取输入文件: {path_input}')
    with Dataset(path_input, 'r') as src:
        # 打印文件中的变量信息
        print('文件中的变量:')
        for name, var in src.variables.items():
            dims = ', '.join(var.dimensions)
            print(f'  {name}: ({dims}) shape={var.shape}')

        # 识别经纬度变量名（常见命名）
        lat_name = None
        lon_name = None
        for name in src.variables.keys():
            low = name.lower()
            if low in ('lat', 'latitude', 'lats'):
                lat_name = name
            elif low in ('lon', 'longitude', 'long', 'lons'):
                lon_name = name

        if lat_name is None or lon_name is None:
            raise KeyError(f'未找到经纬度变量。可用变量: {list(src.variables.keys())}')

        print(f'\n纬度变量: {lat_name}, 经度变量: {lon_name}')

        lat = src.variables[lat_name][:]
        lon = src.variables[lon_name][:]
        print(f'纬度范围: {lat.min():.2f} ~ {lat.max():.2f}, 经度范围: {lon.min():.2f} ~ {lon.max():.2f}')

        # 找到目标范围内的索引
        lat_mask = (lat >= lat_min) & (lat <= lat_max)
        lon_mask = (lon >= lon_min) & (lon <= lon_max)
        lat_idx = np.where(lat_mask)[0]
        lon_idx = np.where(lon_mask)[0]

        if len(lat_idx) == 0 or len(lon_idx) == 0:
            raise ValueError(f'目标范围 lat=[{lat_min},{lat_max}], lon=[{lon_min},{lon_max}] 不在数据范围内')

        print(f'纬度索引: {lat_idx[0]}~{lat_idx[-1]} ({len(lat_idx)} 个), 经度索引: {lon_idx[0]}~{lon_idx[-1]} ({len(lon_idx)} 个)')

        # 筛选数据变量（排除坐标变量）
        dim_names = set(src.dimensions.keys())
        data_vars = {}
        for name, var in src.variables.items():
            if name in (lat_name, lon_name):
                continue
            dims = var.dimensions
            if lat_name in dims and lon_name in dims:
                data_vars[name] = var
                print(f'  提取变量: {name} shape={var.shape}')

        if not data_vars:
            raise ValueError(f'没有找到同时包含 {lat_name} 和 {lon_name} 维度的数据变量')

        # 创建输出文件
        print(f'\n写入输出文件: {path_output}')
        with Dataset(path_output, 'w', format='NETCDF4') as dst:
            # 复制全局属性
            for attr in src.ncattrs():
                dst.setncattr(attr, src.getncattr(attr))

            # 创建维度
            for dim_name, dim in src.dimensions.items():
                if dim_name == lat_name:
                    dst.createDimension(dim_name, len(lat_idx))
                elif dim_name == lon_name:
                    dst.createDimension(dim_name, len(lon_idx))
                elif not dim.isunlimited():
                    dst.createDimension(dim_name, len(dim))
                else:
                    dst.createDimension(dim_name, None)  # unlimited

            # 写入经纬度
            for vname, vidx in [(lat_name, lat_idx), (lon_name, lon_idx)]:
                v = src.variables[vname]
                fill_val = getattr(v, '_FillValue', None)
                v_out = dst.createVariable(vname, v.datatype, v.dimensions,
                                           fill_value=fill_val if fill_val is not None else False)
                for attr in v.ncattrs():
                    if attr == '_FillValue':
                        continue
                    v_out.setncattr(attr, v.getncattr(attr))
                v_out[:] = v[vidx]

            # 写入数据变量
            for name, var in data_vars.items():
                dims = var.dimensions
                fill_val = getattr(var, '_FillValue', None)
                v_out = dst.createVariable(name, var.datatype, dims,
                                           zlib=True, complevel=4,
                                           fill_value=fill_val if fill_val is not None else False)
                for attr in var.ncattrs():
                    if attr == '_FillValue':
                        continue
                    try:
                        v_out.setncattr(attr, var.getncattr(attr))
                    except:
                        pass

                # 构建切片
                slicer = []
                for d in dims:
                    if d == lat_name:
                        slicer.append(slice(lat_idx[0], lat_idx[-1] + 1))
                    elif d == lon_name:
                        slicer.append(slice(lon_idx[0], lon_idx[-1] + 1))
                    else:
                        slicer.append(slice(None))
                v_out[:] = var[tuple(slicer)]

        print('完成!')
        print(f'输出文件: {path_output}')