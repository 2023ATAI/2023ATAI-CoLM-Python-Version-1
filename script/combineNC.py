import xarray as xr
import numpy as np
import warnings

warnings.filterwarnings('ignore')


def merge_gleam_et_data(file1_path, file2_path, output_path):
    """
    合并两个GLEAM ET NC文件的指定时间段数据，确保输出维度为(365, 360, 720)

    参数:
    file1_path: 第一个文件路径 (Et_2002_GLEAM_v4.1a_new_remapped_old.nc)
    file2_path: 第二个文件路径 (Et_2002_GLEAM_v4.1a_new_remapped.nc)
    output_path: 输出合并后的NC文件路径
    """
    # ==============================
    # 1. 读取两个NC文件并强制对齐坐标
    # ==============================
    print("正在读取NC文件...")
    ds1 = xr.open_dataset(file1_path)
    ds2 = xr.open_dataset(file2_path)

    # 查看数据基本信息
    print(f"文件1时间维度长度: {len(ds1.time)}")
    print(f"文件2时间维度长度: {len(ds2.time)}")
    print(f"文件1空间维度: {ds1.Et.shape[1:] if 'Et' in ds1 else ds1.E.shape[1:]}")
    print(f"文件2空间维度: {ds2.Et.shape[1:] if 'Et' in ds2 else ds2.E.shape[1:]}")

    # 统一ET变量名 (GLEAM可能用E或ET)
    et_var1 = 'Et' if 'Et' in ds1 else 'E'
    et_var2 = 'Et' if 'Et' in ds2 else 'E'

    # 强制对齐lat/lon坐标（避免维度扩展）
    ds2 = ds2.assign_coords(lat=ds1.lat, lon=ds1.lon)

    # ==============================
    # 2. 按时间切片提取数据
    # ==============================
    print("\n正在提取指定时间段数据...")

    # 提取文件1的前330天数据 (1-330天)
    ds1_part1 = ds1[et_var1].isel(time=slice(0, 333))
    print(f"文件1前330天数据形状: {ds1_part1.shape}")
    # 校验切片后维度
    assert ds1_part1.shape == (333, 360, 720), f"ds1_part1 形状错误，当前为 {ds1_part1.shape}"

    # 提取文件2的331-350天数据 (330-349索引，共20天？原代码写的365是笔误，330-365会超出350天)
    # 修正：331-350天对应索引330-349（共20天），330+20=350天；若要凑365天，需确认切片逻辑
    if len(ds2.time) >= 350:
        # 正确切片：331-350天 → 索引330到350（左闭右开，共20天）
        ds2_part = ds2[et_var2].isel(time=slice(333, 365))
        print(f"文件2 331-350天数据形状: {ds2_part.shape}")
        # 校验切片后维度
        assert ds2_part.shape == (32, 360, 720), f"ds2_part 形状错误，当前为 {ds2_part.shape}"
    else:
        raise ValueError("文件2的时间维度长度不足350天，无法提取331-350天数据")

    # # 【可选】若需要凑365天，补充文件1的351-365天（索引350-365）
    # ds1_part3 = ds1[et_var1].isel(time=slice(350, 365)) if len(ds1.time) >= 365 else None
    # if ds1_part3 is not None:
    #     assert ds1_part3.shape == (15, 360, 720), f"ds1_part3 形状错误，当前为 {ds1_part3.shape}"
    #     print(f"文件1 351-365天数据形状: {ds1_part3.shape}")

    # ==============================
    # 3. 拼接数据（强制按time维度，且保持空间维度顺序）
    # ==============================
    print("\n正在拼接数据...")
    # 拼接列表（按顺序：前330天 + 331-350天 + 351-365天）
    concat_list = [ds1_part1, ds2_part]
    # if ds1_part3 is not None:
    #     concat_list.append(ds1_part3)

    # 关键：指定dim='time'，并禁用自动广播（join='exact'确保坐标完全匹配）
    merged_et = xr.concat(concat_list, dim='time', join='exact', compat='equals')

    # 最终维度校验（365天 + 360lat + 720lon）
    assert merged_et.shape == (365, 360, 720), f"拼接后维度错误，当前为 {merged_et.shape}"
    print(f"拼接后数据总形状: {merged_et.shape}")

    # ==============================
    # 4. 创建并保存新的NC文件（强制沿用原空间维度顺序）
    # ==============================
    print("\n正在生成新的NC文件...")

    # 创建新的数据集，严格指定坐标顺序
    new_ds = xr.Dataset(
        {et_var1: merged_et},
        coords={
            'time': merged_et.time,
            'lat': ds1.lat,  # 沿用ds1的lat坐标（360个）
            'lon': ds1.lon  # 沿用ds1的lon坐标（720个）
        }
    )

    # 保留原始属性并添加新的元数据
    new_ds.attrs = ds1.attrs.copy()
    new_ds.attrs.update({
        'title': 'Merged GLEAM ET Dataset 2002',
        'description': 'Combined ET data from two GLEAM files',
        'data_source': f'1-330 days from {file1_path}; 331-350 days from {file2_path}; 351-365 days from {file1_path}',
        'creation_date': str(np.datetime64('now')),
        'spatial_resolution': '360x720 (lat x lon)',
        'time_length': f'{len(merged_et.time)} days'
    })

    # 添加变量属性
    new_ds[et_var1].attrs = ds1[et_var1].attrs.copy()
    new_ds[et_var1].attrs['note'] = 'Merged data from two files, dimension: (time:365, lat:360, lon:720)'

    # 设置编码优化存储（强制float32，避免维度异常）
    encoding = {
        et_var1: {
            'dtype': 'float32',
            'zlib': True,
            'complevel': 4,
            '_FillValue': np.nan,
            'order': 'C'  # 按C顺序存储，保持维度顺序
        }
    }

    # 保存文件（禁用无限坐标扩展）
    new_ds.to_netcdf(output_path, encoding=encoding, unlimited_dims=['time'])
    print(f"\n合并完成！新文件已保存至: {output_path}")

    # 关闭所有数据集
    ds1.close()
    ds2.close()
    new_ds.close()

    return new_ds


# ==============================
# 使用示例
# ==============================
if __name__ == "__main__":
    # 请替换为你的实际文件路径
    file1 = "/media/zjl/7C24CC1724CBD276/data/ET/2002/Et_2002_GLEAM_v4.1a_new_remapped_old.nc"
    file2 = "/media/zjl/7C24CC1724CBD276/data/ET/2002/Et_2002_GLEAM_v4.1a_new_remapped.nc"
    output = "/media/zjl/7C24CC1724CBD276/data/ET/2002/Et_2002_GLEAM_v4.1a_merged.nc"

    # 执行合并
    try:
        merged_ds = merge_gleam_et_data(file1, file2, output)
        print(f"\n最终数据信息:")
        print(f"- 时间维度: {len(merged_ds.time)} 天")
        print(f"- 空间维度: {merged_ds[list(merged_ds.data_vars)[0]].shape[1:]}")
        print(
            f"- 数据范围: {np.nanmin(merged_ds[list(merged_ds.data_vars)[0]].values):.4f} ~ {np.nanmax(merged_ds[list(merged_ds.data_vars)[0]].values):.4f}")
    except Exception as e:
        print(f"处理过程中出错: {str(e)}")
