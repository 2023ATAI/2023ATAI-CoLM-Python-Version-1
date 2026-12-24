import numpy as np
from netCDF4 import Dataset
from scipy import stats
import os
import re
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


# 加载nc文件数据
def load_nc_data(file_path):
    """加载nc文件中的data数组"""
    with Dataset(file_path, 'r') as ncfile:
        return ncfile.variables['data'][:]


# 计算评价指标
def calculate_metrics(obs, pred):
    """
    计算观测值与预测值之间的评价指标
    obs: 观测数据数组
    pred: 预测数据数组
    """
    # 确保数据形状一致
    assert obs.shape == pred.shape, "观测数据和预测数据形状不一致"

    # 计算R（相关系数）
    r = np.nanmean(np.corrcoef(obs, pred))
    # r = np.median(np.corrcoef(obs, pred))

    # 计算R2（决定系数）
    ss_total = np.sum((obs - np.mean(obs)) ** 2)
    ss_residual = np.sum((obs - pred) ** 2)
    # r2 = 1 - (ss_residual / ss_total)
    r2 = ss_total/abs(ss_residual)

    # 计算BIAS（偏差）
    bias = np.nanmean(np.abs(pred - obs))

    # 计算RMSE（均方根误差）
    rmse = np.sqrt(np.nanmean((pred - obs) ** 2))

    # 计算URMSE（无偏均方根误差）
    pred_unbiased = pred - bias
    urmse = np.sqrt(np.mean((pred_unbiased - obs) ** 2))

    return {
        'R': r,
        'R2': r2,
        'RMSE': rmse,
        'BIAS': bias,
        'URMSE': urmse
    }


# 获取目录中符合格式的文件并按数字排序
def get_sorted_files(directory):
    """
    获取目录中符合数字+output_xxx.nc格式的文件
    并按前缀数字排序
    """
    # 正则表达式匹配数字前缀的文件
    pattern = re.compile(r'^(\d+)output_(ai|obs|ph)\.nc$')
    file_dict = {}

    # 遍历目录中的所有文件
    for filename in os.listdir(directory):
        match = pattern.match(filename)
        if match:
            num = int(match.group(1))  # 提取数字前缀
            file_type = match.group(2)  # 提取文件类型(ai/obs/ph)
            if num not in file_dict:
                file_dict[num] = {}
            file_dict[num][file_type] = os.path.join(directory, filename)

    # 按数字前缀排序并过滤不完整的组（确保每组都有三个文件）
    sorted_files = []
    for num in sorted(file_dict.keys()):
        file_group = file_dict[num]
        if {'ai', 'obs', 'ph'}.issubset(file_group.keys()):
            sorted_files.append((num, file_group))

    return sorted_files


# 绘制R性能曲线
def plot_r_curve(ph_r_values, ai_r_values, numbers):
    """绘制PH和AI的R值性能曲线"""
    plt.figure(figsize=(10, 6))

    # 绘制PH的R值曲线
    plt.plot(numbers, ph_r_values, marker='o', label='PH Model',
             color='blue', linestyle='-', linewidth=2, markersize=6)

    # 绘制AI的R值曲线
    plt.plot(numbers, ai_r_values, marker='s', label='AI Model',
             color='red', linestyle='--', linewidth=2, markersize=6)

    # 设置图表属性
    plt.title('R Value Performance Comparison', fontsize=14)
    plt.xlabel('File Number Prefix', fontsize=12)
    plt.ylabel('R Value', fontsize=12)
    plt.ylim(-1.0, 1.1)  # R值范围固定在[-1, 1]
    plt.xlim(min(numbers) - 1, max(numbers) + 1)
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)

    # x轴使用整数刻度
    ax = plt.gca()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # 调整布局并显示
    plt.tight_layout()
    plt.show()

# 计算并输出统计值（最小、最大、平均）
def print_statistics(metrics_list, model_name):
    """打印模型评价指标的统计结果"""
    print(f"\n{model_name}模型评价指标统计：")
    # 对每个指标计算统计值
    for metric in ['R', 'R2', 'RMSE', 'BIAS', 'URMSE']:
        values = [m[metric] for m in metrics_list]
        min_val = np.min(values)
        max_val = np.max(values)
        mean_val = np.mean(values)
        medi_val = np.median(values)
        print(f"{metric}:")
        print(f"  最小值: {min_val:.4f}")
        print(f"  最大值: {max_val:.4f}")
        print(f"  平均值: {mean_val:.4f}")
        print(f"  中位值: {medi_val:.4f}")


# 绘制箱线图
def plot_boxplot(ph_r_values, ai_r_values):
    """绘制PH和AI模型R值的箱线图"""
    plt.figure(figsize=(8, 6))

    # 准备数据
    data = [ph_r_values, ai_r_values]
    labels = ['PH Model', 'AI Model']

    # 绘制箱线图
    box_plot = plt.boxplot(data,  patch_artist=True,
                           boxprops=dict(facecolor='lightblue', alpha=0.7),
                           medianprops=dict(color='red', linewidth=2),
                           whiskerprops=dict(color='black', linewidth=1.5),
                           capprops=dict(color='black', linewidth=1.5),
                           flierprops=dict(marker='o', markerfacecolor='red', markersize=6))

    # 设置颜色
    colors = ['lightblue', 'lightcoral']
    for patch, color in zip(box_plot['boxes'], colors):
        patch.set_facecolor(color)

    # 添加均值点
    plt.scatter([1, 2], [np.mean(ph_r_values), np.mean(ai_r_values)],
                color='green', marker='*', s=100, label='Mean', zorder=5)

    # 设置图表属性
    plt.title('Distribution of R Values for PH and AI Models', fontsize=14)
    plt.ylabel('R Value', fontsize=12)
    plt.ylim(-1.0, 1.1)
    plt.grid(True, linestyle='--', alpha=0.5, axis='y')
    plt.legend(fontsize=10)

    # 添加数值标注（中位数、均值）
    for i, (values, label) in enumerate(zip(data, labels)):
        median = np.median(values)
        mean = np.mean(values)
        plt.text(i + 1, median - 0.1, f'Median: {median:.3f}',
                 ha='center', fontsize=9, color='darkred')
        plt.text(i + 1, mean + 0.05, f'Mean: {mean:.3f}',
                 ha='center', fontsize=9, color='darkgreen')

    plt.tight_layout()
    plt.show()


# 新增：绘制365天的AI、观测和PH数据曲线
def plot_daily_curves(obs_data, ai_data, ph_data, file_num):
    """
    绘制365天的观测值、AI预测值和PH预测值曲线对比图
    obs_data: 观测数据数组（形状为365或类似时间序列）
    ai_data: AI模型预测数据数组
    ph_data: PH模型预测数据数组
    file_num: 文件组编号，用于标题显示
    """
    # 确保数据长度为365天
    days = np.arange(1, len(obs_data) + 1)
    if len(days) != 365:
        print(f"警告: 数据长度为{len(days)}，不是365天")

    plt.figure(figsize=(12, 6))

    # 绘制观测值曲线
    plt.plot(days, obs_data, label='Observation',
             color='black', linestyle='-', linewidth=2, alpha=0.8)

    # 绘制AI模型曲线
    plt.plot(days, ai_data, label='AI Model',
             color='red', linestyle='--', linewidth=2)

    # 绘制PH模型曲线
    plt.plot(days, ph_data, label='PH Model',
             color='blue', linestyle='-.', linewidth=2)

    # 设置图表属性
    plt.title(f'Daily Comparison (File Group {file_num})', fontsize=14)
    plt.xlabel('Day of Year', fontsize=12)
    plt.ylabel('Value', fontsize=12)
    plt.xlim(1, len(days))
    plt.grid(True, linestyle='--', alpha=0.7)
    plt.legend(fontsize=12)

    # x轴使用整数刻度
    ax = plt.gca()
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))

    # 设置x轴刻度间隔为30天
    ax.xaxis.set_major_locator(plt.MultipleLocator(30))
    plt.xticks(rotation=45)

    plt.tight_layout()
    plt.show()

# 主程序
if __name__ == "__main__":
    # 指定nc文件所在目录
    # nc_directory = '/media/zjl/7C24CC1724CBD276/data/result/128_3600FFF'  # 可根据实际目录修改
    # nc_directory = '/media/zjl/7C24CC1724CBD276/data/result/128_14400_val_2002'  # 可根据实际目录修改
    # nc_directory = '/media/zjl/7C24CC1724CBD276/data/result/128_14400_val_2002_combine'  # 可根据实际目录修改
    # nc_directory = '/media/zjl/7C24CC1724CBD276/data/result/test'  # 可根据实际目录修改
    nc_directory = '/media/zjl/7C24CC1724CBD276/data/result/128_7200_train_2001_newobs'  # 可根据实际目录修改


    # 获取排序后的文件组
    sorted_file_groups = get_sorted_files(nc_directory)

    if not sorted_file_groups:
        print("未找到符合格式的文件组")
        exit(1)

    # 存储所有R值和对应的数字前缀
    ph_metrics_list = []
    ai_metrics_list = []
    numbers = []

    data_obs_curves = []
    data_ai_curves = []
    data_ph_curves = []
    index = 14

    # 按顺序处理每个文件组
    for num, file_group in sorted_file_groups:
        print(f"\n处理文件组: {num}")

        # 加载数据
        data_obs = load_nc_data(file_group['obs'])
        data_ph = load_nc_data(file_group['ph'])
        data_ai = load_nc_data(file_group['ai'])
        # data_ph[data_ph < 0] = 0
        # data_ai[data_ai < 0] = 0

        # mask_2d = ~np.isnan(data_obs) & (data_obs !=0.)
        mask_2d = ~np.isnan(data_obs)

        data_obs = data_obs[mask_2d]
        data_ph = data_ph[mask_2d]
        data_ai = data_ai[mask_2d]

        # data_ai[data_ai < 0] = -data_ai[data_ai < 0]
        # data_ph[data_ph < 0] = -data_ph[data_ph < 0]

        min_ai = np.min(data_ai)
        min_ph = np.min(data_ph)

        if min_ai < 0:
            data_ai = data_ai - min_ai

        if min_ph < 0:
            data_ph = data_ph - min_ph
        #
        # data_obs_curves.append(np.mean(data_obs))
        # data_ph_curves.append(np.mean(data_ph))
        # data_ai_curves.append(np.mean(data_ai))
        data_obs_curves.append(data_obs[index])
        data_ph_curves.append(data_ph[index])
        data_ai_curves.append(data_ai[index])

        # 计算指标
        metrics_ph = calculate_metrics(data_obs, data_ph)
        metrics_ai = calculate_metrics(data_obs, data_ai)

        # 存储R值和数字前缀
        ph_metrics_list.append(metrics_ph)
        ai_metrics_list.append(metrics_ai)
        numbers.append(num)

        # # 打印当前组结果
        # print("PH模型评价指标：")
        # for name, value in metrics_ph.items():
        #     print(f"{name}: {value:.4f}")
        #
        # print("AI模型评价指标：")
        # for name, value in metrics_ai.items():
        #     print(f"{name}: {value:.4f}")
        # print("--------------------------------")
        # 绘制当前文件组的365天曲线对比图
    plot_daily_curves(data_obs_curves, data_ai_curves, data_ph_curves, len(data_obs_curves))

    # 输出统计结果
    print_statistics(ph_metrics_list, "PH")
    print("\n--------------------------------")
    print_statistics(ai_metrics_list, "AI")
    # 绘制R性能曲线

    # 绘制R性能曲线
    ph_r_values = [m['R'] for m in ph_metrics_list]
    ai_r_values = [m['R'] for m in ai_metrics_list]
    # plot_r_curve(ph_r_values, ai_r_values, numbers)

    # 绘制箱线图
    plot_boxplot(ph_r_values, ai_r_values)