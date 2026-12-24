import os
import numpy as np
import pandas as pd
import xarray as xr
import netCDF4 as nc
import h5py
from pathlib import Path
import matplotlib.pyplot as plt
import warnings

warnings.filterwarnings('ignore')

class GLEAMDataFinder:
    """GLEAM数据查找器"""

    def __init__(self, root_dir):
        self.root_dir = Path(root_dir)
        self.gleam_files = []

    def find_gleam_files(self, extensions=['.nc', '.h5', '.nc4', '.csv', '.tif']):
        """查找GLEAM数据文件"""
        print(f"在 {self.root_dir} 中搜索GLEAM文件...")

        for ext in extensions:
            for file_path in self.root_dir.rglob(f'*{ext}'):
                # 检查文件名是否包含GLEAM相关关键词
                filename = file_path.name.lower()
                if any(keyword in filename for keyword in ['gleam', 'evaporation', 'et', 'soil', 'moisture']):
                    self.gleam_files.append(file_path)

        print(f"找到 {len(self.gleam_files)} 个可能的GLEAM文件")
        return self.gleam_files

    def show_file_list(self):
        """显示找到的文件列表"""
        print("\n找到的GLEAM文件:")
        for i, file_path in enumerate(self.gleam_files, 1):
            size_mb = file_path.stat().st_size / (1024 * 1024)
            print(f"{i:3d}. {file_path.name:<50} ({size_mb:.1f} MB)")
            print(f"    路径: {file_path}")

    def explore_all(self, max_files=5):
        """探索所有找到的文件"""
        explorer = GLEAMDataExplorer()

        for i, file_path in enumerate(self.gleam_files[:max_files], 1):
            print(f"\n{'=' * 70}")
            print(f"文件 {i}/{min(max_files, len(self.gleam_files))}: {file_path.name}")
            print(f"{'=' * 70}")

            data = explorer.explore_file(file_path)

            # 可视化第一个文件
            if i == 1 and data is not None:
                print("\n生成可视化...")
                if isinstance(data, xr.Dataset):
                    explorer.visualize_data(data)
                elif isinstance(data, pd.DataFrame):
                    explorer.visualize_data(data)

            # 导出信息
            if i == 1 and data is not None:
                explorer.export_info(data, f'gleam_info_{file_path.stem}.txt')


class GLEAMDataExplorer:
    """GLEAM数据集探索器"""

    def __init__(self, data_path=None):
        self.data_path = data_path
        self.data = None
        self.dataset_info = {}


    def explore_file(self, file_path):
        """探索数据文件"""
        print(f"正在探索文件: {file_path}")
        print("=" * 60)

        file_path = Path(file_path)

        if not file_path.exists():
            print(f"错误: 文件不存在 - {file_path}")
            return None

        # 获取文件信息
        file_size = file_path.stat().st_size
        print(f"文件大小: {file_size / (1024 * 1024):.2f} MB")
        print(f"文件类型: {file_path.suffix}")

        # 根据文件类型使用不同的方法打开
        if file_path.suffix in ['.nc', '.nc4']:
            return self._explore_netcdf(file_path)
        elif file_path.suffix == '.h5':
            return self._explore_hdf5(file_path)
        elif file_path.suffix == '.csv':
            return self._explore_csv(file_path)
        elif file_path.suffix == '.tif':
            return self._explore_geotiff(file_path)
        else:
            return self._explore_generic(file_path)

    def _explore_netcdf(self, file_path):
        """探索NetCDF文件"""
        print("\n使用NetCDF4库读取...")
        try:
            with nc.Dataset(file_path, 'r') as ds:
                print(f"文件格式: {ds.data_model}")
                print(f"变量数量: {len(ds.variables)}")
                print(f"维度数量: {len(ds.dimensions)}")

                print("\n维度信息:")
                for dim_name, dim in ds.dimensions.items():
                    print(f"  {dim_name}: {len(dim)} (unlimited: {dim.isunlimited()})")

                print("\n变量信息:")
                for var_name, var in ds.variables.items():
                    print(f"  {var_name}:")
                    print(f"    形状: {var.shape}")
                    print(f"    数据类型: {var.dtype}")
                    print(f"    维度: {var.dimensions}")
                    if hasattr(var, 'units'):
                        print(f"    单位: {var.units}")
                    if hasattr(var, 'long_name'):
                        print(f"    描述: {var.long_name}")

                # 读取全局属性
                if ds.ncattrs():
                    print("\n全局属性:")
                    for attr in ds.ncattrs():
                        print(f"  {attr}: {getattr(ds, attr)}")

                # 显示部分数据
                self._show_sample_data(ds)

                return ds

        except Exception as e:
            print(f"NetCDF4读取错误: {e}")
            # 尝试使用xarray
            return self._explore_netcdf_xarray(file_path)

    def _explore_netcdf_xarray(self, file_path):
        """使用xarray探索NetCDF文件"""
        print("\n使用xarray读取...")
        try:
            ds = xr.open_dataset(file_path)
            print(f"数据集维度: {ds.dims}")
            print(f"数据集坐标: {list(ds.coords.keys())}")
            print(f"数据集变量: {list(ds.data_vars.keys())}")

            # 显示详细信息
            print("\n详细信息:")
            for var_name in ds.data_vars:
                var = ds[var_name]
                print(f"\n变量: {var_name}")
                print(f"  形状: {var.shape}")
                print(f"  数据类型: {var.dtype}")
                print(f"  维度: {var.dims}")
                if 'units' in var.attrs:
                    print(f"  单位: {var.attrs['units']}")
                if 'long_name' in var.attrs:
                    print(f"  描述: {var.attrs['long_name']}")

                # 显示统计信息
                print(f"  统计信息:")
                print(f"    最小值: {float(var.min()):.4f}")
                print(f"    最大值: {float(var.max()):.4f}")
                print(f"    平均值: {float(var.mean()):.4f}")
                print(f"    标准差: {float(var.std()):.4f}")

                # 显示部分数据值
                self._show_variable_sample(var, var_name)

            # 显示全局属性
            if ds.attrs:
                print("\n全局属性:")
                for key, value in list(ds.attrs.items())[:10]:  # 只显示前10个
                    print(f"  {key}: {value}")

            return ds

        except Exception as e:
            print(f"xarray读取错误: {e}")
            return None

    def _explore_hdf5(self, file_path):
        """探索HDF5文件"""
        print("\n使用h5py读取...")
        try:
            with h5py.File(file_path, 'r') as f:
                print(f"HDF5版本: {f.libversion}")

                def print_structure(name, obj):
                    if isinstance(obj, h5py.Group):
                        print(f"组: {name}")
                    elif isinstance(obj, h5py.Dataset):
                        print(f"数据集: {name}")
                        print(f"  形状: {obj.shape}")
                        print(f"  数据类型: {obj.dtype}")
                        if obj.attrs:
                            print(f"  属性: {dict(obj.attrs)}")

                print("\n文件结构:")
                f.visititems(print_structure)

                # 显示部分数据
                self._explore_hdf5_datasets(f)

                return f

        except Exception as e:
            print(f"HDF5读取错误: {e}")
            return None

    def _explore_hdf5_datasets(self, h5_file, path='/'):
        """深入探索HDF5数据集"""
        for key in h5_file[path].keys():
            item = h5_file[path][key]
            if isinstance(item, h5py.Dataset):
                print(f"\n数据集: {path}/{key}")
                print(f"  形状: {item.shape}")
                print(f"  数据类型: {item.dtype}")

                # 读取部分数据
                if item.size > 0:
                    # 对于大数据集，只读取一小部分
                    sample_size = min(10, item.shape[0] if len(item.shape) > 0 else 1)
                    try:
                        if len(item.shape) == 1:
                            sample_data = item[:sample_size]
                        elif len(item.shape) == 2:
                            sample_data = item[:min(5, item.shape[0]), :min(5, item.shape[1])]
                        elif len(item.shape) == 3:
                            sample_data = item[:min(3, item.shape[0]), :min(3, item.shape[1]), :min(3, item.shape[2])]
                        else:
                            # 只读取第一个元素
                            sample_data = item[0] if item.shape[0] > 0 else None

                        print(f"  样本数据: {sample_data}")

                        # 计算统计信息
                        flat_data = item[:].flatten()
                        print(f"  统计信息:")
                        print(f"    最小值: {np.nanmin(flat_data):.4f}")
                        print(f"    最大值: {np.nanmax(flat_data):.4f}")
                        print(f"    平均值: {np.nanmean(flat_data):.4f}")
                        print(f"    中位数: {np.nanmedian(flat_data):.4f}")
                        print(f"    NaN数量: {np.isnan(flat_data).sum()}")
                        print(f"    有效数据比例: {1 - np.isnan(flat_data).sum() / len(flat_data):.2%}")

                    except Exception as e:
                        print(f"  读取数据时出错: {e}")

    def _explore_csv(self, file_path):
        """探索CSV文件"""
        print("\n使用pandas读取...")
        try:
            # 先读取前几行了解结构
            df_head = pd.read_csv(file_path, nrows=5)
            print(f"列名: {list(df_head.columns)}")
            print(f"数据形状: {df_head.shape}")

            # 读取完整数据（对于大文件，可以分块读取）
            df = pd.read_csv(file_path)
            print(f"\n完整数据形状: {df.shape}")
            print(f"数据类型:\n{df.dtypes}")

            print("\n统计信息:")
            print(df.describe())

            print("\n前5行数据:")
            print(df.head())

            print("\n缺失值统计:")
            print(df.isnull().sum())

            return df

        except Exception as e:
            print(f"CSV读取错误: {e}")
            return None

    def _explore_geotiff(self, file_path):
        """探索GeoTIFF文件"""
        try:
            import rasterio
            print("\n使用rasterio读取...")

            with rasterio.open(file_path) as src:
                print(f"波段数量: {src.count}")
                print(f"图像宽度: {src.width}")
                print(f"图像高度: {src.height}")
                print(f"数据类型: {src.dtypes[0]}")
                print(f"NoData值: {src.nodata}")
                print(f"坐标参考系统: {src.crs}")
                print(f"变换矩阵: {src.transform}")

                # 读取第一个波段
                band1 = src.read(1)
                print(f"\n波段1形状: {band1.shape}")

                # 统计信息
                valid_data = band1[band1 != src.nodata] if src.nodata is not None else band1.flatten()
                print(f"统计信息:")
                print(f"  最小值: {np.nanmin(valid_data):.4f}")
                print(f"  最大值: {np.nanmax(valid_data):.4f}")
                print(f"  平均值: {np.nanmean(valid_data):.4f}")
                print(f"  标准差: {np.nanstd(valid_data):.4f}")

                # 显示部分数据
                print(f"\n左上角10x10区域:")
                print(band1[:10, :10])

                return src

        except ImportError:
            print("请安装rasterio: pip install rasterio")
            return None
        except Exception as e:
            print(f"GeoTIFF读取错误: {e}")
            return None

    def _explore_generic(self, file_path):
        """通用文件探索"""
        print("\n尝试通用读取...")
        try:
            # 尝试读取为二进制文件
            with open(file_path, 'rb') as f:
                # 读取文件头
                header = f.read(1024)
                print(f"文件头(前1024字节):")
                print(header[:200])  # 只显示前200字节

            return None
        except Exception as e:
            print(f"通用读取错误: {e}")
            return None

    def _show_sample_data(self, dataset, max_samples=5):
        """显示样本数据"""
        print("\n样本数据:")
        for var_name, var in dataset.variables.items():
            if var.ndim > 0:  # 跳过标量
                print(f"\n变量 '{var_name}':")
                # 获取数据形状
                shape = var.shape

                # 创建索引切片
                slices = []
                for dim_size in shape:
                    if dim_size > 0:
                        slices.append(slice(0, min(max_samples, dim_size)))
                    else:
                        slices.append(slice(0, 0))

                try:
                    # 读取部分数据
                    sample = var[slices]
                    print(f"  形状: {shape}")
                    print(f"  样本值: {sample}")

                    # 计算统计信息
                    data = var[:].flatten()
                    if data.size > 0:
                        print(f"  统计信息:")
                        print(f"    最小值: {np.nanmin(data):.4f}")
                        print(f"    最大值: {np.nanmax(data):.4f}")
                        print(f"    平均值: {np.nanmean(data):.4f}")
                        print(f"    标准差: {np.nanstd(data):.4f}")

                except (IndexError, MemoryError) as e:
                    print(f"  读取数据时出错: {e}")

    def _show_variable_sample(self, var, var_name, max_samples=3):
        """显示变量的样本数据"""
        print(f"  样本数据:")
        try:
            # 根据维度显示不同的切片
            if var.ndim == 0:
                print(f"    标量值: {float(var.values)}")
            elif var.ndim == 1:
                sample_size = min(max_samples, len(var))
                print(f"    前{sample_size}个值: {var[:sample_size].values}")
            elif var.ndim == 2:
                print(f"    左上角{max_samples}x{max_samples}区域:")
                print(var[:max_samples, :max_samples].values)
            elif var.ndim == 3:
                print(f"    第一个时间步的左上角{max_samples}x{max_samples}区域:")
                print(var[0, :max_samples, :max_samples].values)
            elif var.ndim == 4:
                print(f"    第一个时间步、第一个层的左上角{max_samples}x{max_samples}区域:")
                print(var[0, 0, :max_samples, :max_samples].values)
        except Exception as e:
            print(f"    读取样本数据时出错: {e}")

    def visualize_data(self, data, var_name=None, time_index=0, level=0):
        """可视化数据"""
        if data is None:
            print("没有数据可可视化")
            return

        try:
            if isinstance(data, xr.Dataset):
                if var_name is None:
                    var_name = list(data.data_vars.keys())[0]

                var = data[var_name]

                if var.ndim >= 2:
                    # 选择时间维度和层维度
                    if 'time' in var.dims:
                        if var.ndim == 3:  # 时间, lat, lon
                            plot_data = var.isel(time=time_index)
                        elif var.ndim == 4:  # 时间, level, lat, lon
                            plot_data = var.isel(time=time_index, level=level)
                        else:
                            plot_data = var.mean(dim='time')
                    else:
                        if var.ndim == 2:  # lat, lon
                            plot_data = var
                        elif var.ndim == 3:  # level, lat, lon
                            plot_data = var.isel(level=level)
                        else:
                            plot_data = var.mean(dim=var.dims[0])

                    # 绘图
                    plt.figure(figsize=(12, 8))

                    if plot_data.ndim == 2:
                        # 2D数据
                        plt.imshow(plot_data, cmap='viridis', aspect='auto')
                        plt.colorbar(label=f'{var_name} [{var.attrs.get("units", "")}]')
                        plt.title(f'{var_name} - Time index: {time_index}')

                    elif plot_data.ndim == 1:
                        # 1D数据
                        plt.plot(plot_data.values)
                        plt.xlabel('Index')
                        plt.ylabel(f'{var_name} [{var.attrs.get("units", "")}]')
                        plt.title(f'{var_name} - Time series')

                    plt.tight_layout()
                    plt.show()

                    # 显示统计信息
                    print(f"\n可视化统计信息:")
                    print(f"  最小值: {float(plot_data.min()):.4f}")
                    print(f"  最大值: {float(plot_data.max()):.4f}")
                    print(f"  平均值: {float(plot_data.mean()):.4f}")

            elif isinstance(data, pd.DataFrame):
                # 绘制DataFrame
                fig, axes = plt.subplots(2, 2, figsize=(14, 10))

                # 1. 数值列的直方图
                numeric_cols = data.select_dtypes(include=[np.number]).columns
                if len(numeric_cols) > 0:
                    data[numeric_cols].hist(ax=axes[0, 0], bins=30)
                    axes[0, 0].set_title('数值列分布')

                # 2. 时间序列（如果有时间列）
                time_cols = [col for col in data.columns if 'time' in col.lower() or 'date' in col.lower()]
                if len(time_cols) > 0 and len(numeric_cols) > 0:
                    time_col = time_cols[0]
                    num_col = numeric_cols[0]
                    if pd.api.types.is_datetime64_any_dtype(data[time_col]):
                        axes[0, 1].plot(data[time_col], data[num_col])
                        axes[0, 1].set_title(f'{num_col} 时间序列')
                        axes[0, 1].tick_params(axis='x', rotation=45)

                # 3. 散点矩阵（取前4个数值列）
                if len(numeric_cols) >= 2:
                    pd.plotting.scatter_matrix(data[numeric_cols[:2]], ax=axes[1, 0])
                    axes[1, 0].set_title('散点矩阵')

                # 4. 箱线图
                if len(numeric_cols) > 0:
                    data[numeric_cols[:4]].boxplot(ax=axes[1, 1])
                    axes[1, 1].set_title('箱线图')
                    axes[1, 1].tick_params(axis='x', rotation=45)

                plt.tight_layout()
                plt.show()

        except Exception as e:
            print(f"可视化错误: {e}")

    def export_info(self, data, output_file='gleam_info.txt'):
        """导出数据信息到文件"""
        with open(output_file, 'w', encoding='utf-8') as f:
            f.write("GLEAM数据集信息报告\n")
            f.write("=" * 50 + "\n\n")

            if isinstance(data, xr.Dataset):
                f.write(f"数据集维度: {dict(data.dims)}\n\n")
                f.write("变量信息:\n")
                for var_name in data.data_vars:
                    var = data[var_name]
                    f.write(f"\n变量: {var_name}\n")
                    f.write(f"  形状: {var.shape}\n")
                    f.write(f"  数据类型: {var.dtype}\n")
                    f.write(f"  维度: {var.dims}\n")
                    if var.attrs:
                        f.write(f"  属性:\n")
                        for key, value in var.attrs.items():
                            f.write(f"    {key}: {value}\n")

                    # 统计信息
                    try:
                        f.write(f"  统计信息:\n")
                        f.write(f"    最小值: {float(var.min()):.4f}\n")
                        f.write(f"    最大值: {float(var.max()):.4f}\n")
                        f.write(f"    平均值: {float(var.mean()):.4f}\n")
                        f.write(f"    标准差: {float(var.std()):.4f}\n")
                    except:
                        pass

            elif isinstance(data, pd.DataFrame):
                f.write(f"数据形状: {data.shape}\n")
                f.write(f"列名: {list(data.columns)}\n\n")
                f.write("数据类型:\n")
                f.write(str(data.dtypes) + "\n\n")
                f.write("统计信息:\n")
                f.write(str(data.describe()) + "\n\n")
                f.write("缺失值统计:\n")
                f.write(str(data.isnull().sum()) + "\n")

        print(f"信息已导出到: {output_file}")


def main():
    """主函数"""

    # 方法1: 直接查看单个文件
    print("方法1: 直接查看单个文件")
    print("=" * 60)

    # 创建探索器
    explorer = GLEAMDataExplorer()

    # 替换为您的文件路径
    # file_path = "/media/zjl/7C24CC1724CBD276/data/gleam/output_sensible_heat.nc"  # 修改为实际路径
    # file_path = "/media/zjl/7C24CC1724CBD276/data/gleam/Et_2001_GLEAM_v4.1a.nc"  # 修改为实际路径
    file_path = "/media/zjl/7C24CC1724CBD276/data/gleam/Et_2001_GLEAM_v4.1a_sensible_heat.nc"  # 修改为实际路径

    # 探索文件
    data = explorer.explore_file(file_path)

    if data is not None:
        # 可视化数据
        explorer.visualize_data(data)

        # 导出信息
        # explorer.export_info(data)

    # 方法2: 在目录中搜索GLEAM文件
    # print("\n\n方法2: 搜索目录中的GLEAM文件")
    # print("=" * 60)

    # # 替换为您的数据目录
    # data_dir = "/media/zjl/7C24CC1724CBD276/data/gleam"  # 修改为实际路径
    #
    # if Path(data_dir).exists():
    #     finder = GLEAMDataFinder(data_dir)
    #     gleam_files = finder.find_gleam_files()
    #     finder.show_file_list()
    #
    #     if gleam_files:
    #         # 探索前几个文件
    #         finder.explore_all(max_files=3)
    # else:
    #     print(f"目录不存在: {data_dir}")
    #
    # # 方法3: 手动指定常见GLEAM变量
    # print("\n\n方法3: 分析常见GLEAM变量")
    # print("=" * 60)

    # GLEAM数据集常见变量
    gleam_variables = {
        'E': '实际蒸散发',
        'Eb': '裸土蒸发',
        'Ei': '截留蒸发',
        'Es': '积雪升华',
        'Et': '植被蒸腾',
        'Ew': '水体蒸发',
        'S': '地表土壤水分',
        'SMroot': '根区土壤水分',
        'SMtop': '表层土壤水分',
        'potential_evaporation': '潜在蒸散发',
        'interception': '截留量'
    }

    print("GLEAM数据集常见变量:")
    for var, desc in gleam_variables.items():
        print(f"  {var:<15}: {desc}")


def check_gleam_structure():
    """检查GLEAM数据集的标准结构"""
    print("\nGLEAM数据集标准结构:")
    print("=" * 60)

    standard_structure = {
        '维度': {
            'time': '时间维度',
            'lat': '纬度',
            'lon': '经度',
            'level': '垂直层（如果有）'
        },
        '坐标变量': {
            'time': '时间坐标',
            'lat': '纬度坐标',
            'lon': '经度坐标',
            'level': '垂直层坐标'
        },
        '常见数据变量': {
            'E': '总蒸散发',
            'SM': '土壤水分',
            'PET': '潜在蒸散发',
            'interception': '冠层截留'
        },
        '属性': {
            'title': '数据集标题',
            'institution': '机构',
            'source': '数据源',
            'history': '处理历史',
            'references': '参考文献',
            'Conventions': '数据约定',
            'comment': '注释'
        }
    }

    for category, items in standard_structure.items():
        print(f"\n{category}:")
        for key, value in items.items():
            print(f"  {key}: {value}")


def analyze_gleam_sample():
    """分析示例GLEAM数据"""
    print("\nGLEAM数据维度分析:")
    print("=" * 60)

    # 假设的数据结构示例
    sample_data_info = {
        'GLEAM_v3.5a': {
            '时间分辨率': '日',
            '空间分辨率': '0.25度',
            '时间范围': '1980-2020',
            '空间范围': '全球',
            '维度': ['time', 'lat', 'lon'],
            '典型变量': ['E', 'Eb', 'Ei', 'Es', 'Et', 'SMroot', 'SMtop']
        },
        'GLEAM_v3.6b': {
            '时间分辨率': '月',
            '空间分辨率': '0.1度',
            '时间范围': '2003-2022',
            '空间范围': '全球',
            '维度': ['time', 'lat', 'lon', 'depth'],
            '典型变量': ['E_total', 'E_soil', 'E_water', 'soil_moisture']
        }
    }

    for version, info in sample_data_info.items():
        print(f"\n版本: {version}")
        for key, value in info.items():
            print(f"  {key}: {value}")

if __name__ == "__main__":
    # 运行主要功能
    main()

    # 显示标准结构
    # check_gleam_structure()

    # 分析示例
    # analyze_gleam_sample()

    # 提示用户输入
    print("\n使用说明:")
    print("1. 修改代码中的 file_path 和 data_dir 为您的实际路径")
    print("2. 确保安装了必要的库:")
    print("   pip install numpy pandas xarray netCDF4 h5py matplotlib rasterio")
    print("3. 如果遇到文件格式问题，可能需要安装:")
    print("   pip install cfgrib eccodes  # 对于GRIB格式")