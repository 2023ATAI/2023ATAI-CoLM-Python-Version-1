import xarray as xr
import numpy as np
import warnings

warnings.filterwarnings('ignore')


def downscale_gleam_nc(input_nc_path, output_nc_path):
    """
    处理GLEAM NC文件，降尺度并提取地表热通量

    参数:
    input_nc_path: 输入GLEAM NC文件路径
    output_nc_path: 输出NC文件路径
    """
    # 1. 读取原始NC文件
    print("正在读取原始NC文件...")
    ds = xr.open_dataset(input_nc_path)

    # 查看数据集信息（可选，帮助了解变量名）
    print("数据集变量：", list(ds.variables.keys()))

    # 2. 提取ET数据（根据GLEAM数据集的实际变量名调整，常见为'E'或'ET'）
    # 请根据实际NC文件中的ET变量名修改这里
    if 'E' in ds:
        et_data = ds['E']  # GLEAM数据集通常用E表示蒸散量 (mm/天)
    elif 'ET' in ds:
        et_data = ds['ET']
    elif 'Et' in ds:
        et_data = ds['Et']
    else:
        raise ValueError("未找到ET/E变量，请检查NC文件中的变量名")

    # 3. 计算地表热通量
    print("正在计算地表热通量...")
    # 潜热常数 λ = 2.45 MJ/kg (或 2.45×10^6 J/kg)
    # 水的密度 = 1000 kg/m³
    # 1 mm = 0.001 m，1天 = 86400秒
    # 地表热通量 (W/m²) = ET (mm/day) × 2.45 × 10^6 × 1000 × 0.001 / (86400 × 1)
    # 简化计算公式：ET (mm/day) × 28.356875
    latent_heat = 2.45e6  # J/kg
    water_density = 1000  # kg/m³
    seconds_per_day = 86400

    # 转换ET单位并计算地表热通量 (W/m²)
    et_m_per_s = et_data * 0.001 / seconds_per_day  # 转换mm/day到m/s
    surface_heat_flux = et_m_per_s * water_density * latent_heat  # W/m²

    # 4. 降尺度处理 (1800×3600 → 360×720)
    print("正在进行降尺度处理...")
    # 计算重采样因子 (1800/360=5, 3600/720=5)
    lat_factor = et_data.shape[-2] // 360
    lon_factor = et_data.shape[-1] // 720

    # 使用均值重采样（也可根据需求改为sum, max, min等）
    downscaled_flux = surface_heat_flux.coarsen(
        lat=lat_factor,
        lon=lon_factor,
        boundary='trim'  # 裁剪边界以匹配目标尺寸
    ).mean()

    # 5. 创建新的NC文件
    print("正在生成新的NC文件...")
    # 创建新的数据集
    new_ds = xr.Dataset(
        {
            'Et': downscaled_flux
        },
        coords={
            'time': ds['time'],
            'lat': downscaled_flux['lat'],
            'lon': downscaled_flux['lon']
        }
    )

    # 添加属性信息
    new_ds.attrs = {
        'title': 'Downscaled Surface Heat Flux from GLEAM Dataset',
        'source': 'GLEAM dataset (original resolution: 1800x3600, downscaled to 360x720)',
        'variable': 'surface_heat_flux',
        'units': 'W/m²',
        'calculation': 'surface_heat_flux = ET × 28.356875 (based on latent heat = 2.45 MJ/kg)',
        'creation_date': str(np.datetime64('now')),
        'resolution': '360x720'
    }

    # 添加变量属性
    new_ds['Et'].attrs = {
        'long_name': 'Surface Heat Flux',
        'units': 'W m-2',
        'standard_name': 'surface_heat_flux',
        'comment': 'Calculated from ET (evapotranspiration) of GLEAM dataset'
    }

    # 6. 保存新文件
    # 设置编码以优化存储
    encoding = {
        'Et': {
            'dtype': 'float32',  # 使用float32节省空间
            'zlib': True,  # 启用压缩
            'complevel': 4  # 压缩级别
        }
    }

    new_ds.to_netcdf(output_nc_path, encoding=encoding)
    print(f"新文件已保存至: {output_nc_path}")

    # 关闭数据集
    ds.close()
    new_ds.close()

    return new_ds


# ==============================
# 使用示例
# ==============================
if __name__ == "__main__":
    # 请替换为你的文件路径
    input_file = "/media/zjl/7C24CC1724CBD276/data/gleam/E_2001_GLEAM_v4.2a.nc"
    output_file = "/media/zjl/7C24CC1724CBD276/data/gleam/E_2001_GLEAM_v4.2a_new_remapped.nc"

    # 执行处理
    try:
        result_ds = downscale_gleam_nc(input_file, output_file)
        print("\n处理完成！")
        print(
            f"原始数据形状: 时间维度={len(result_ds.time)}, 纬度={len(result_ds.lat)}, 经度={len(result_ds.lon)}")
        print(
            f"地表热通量范围: {np.nanmin(result_ds.Et.values)} ~ {np.nanmax(result_ds.Et.values)} W/m²")
    except Exception as e:
        print(f"处理过程中出错: {e}")
