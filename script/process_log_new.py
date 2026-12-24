import re
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter1d
import pandas as pd
from scipy.interpolate import make_interp_spline

plt.rcParams["font.family"] = "Times New Roman"

def parse_log_file(file_path):
    """
    解析.log文件，提取时间戳、epoch、obs_loss、phys_loss信息
    返回列表：[(epoch, obs_loss, phys_loss, timestamp), ...]
    """
    epoch_loss = []

    # 正则说明：
    # group1: 日志时间戳 2026-06-15 00:51:29,046
    # group2: epoch 数字
    # group3: obs_loss 浮点数值
    # group4: phys_loss 浮点数值
    pattern = (
        r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3})'  # 时间戳
        r'.*?\[TRAIN\] epoch : (\d+)'  # epoch
        r'.*?obs_loss: ([0-9.]+)'  # obs_loss
        r'.*?phys_loss: ([0-9.]+)'  # phys_loss
    )
    # pattern = r'(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}).*?\[TRAIN\] epoch : (\d+).*?loss: ([0-9.]+)'
    
    with open(file_path, 'r', encoding='gbk', errors='replace') as file:
        for line in file:
            match = re.search(pattern, line)
            if match:
                timestamp = match.group(1)
                epoch = int(match.group(2))
                obs_loss = float(match.group(3))
                phys_loss = float(match.group(4))
                epoch_loss.append((epoch, obs_loss, phys_loss, timestamp))
    
    return epoch_loss

def smooth_data(data, sigma=5):
    """
    使用高斯滤波平滑数据
    """
    return gaussian_filter1d(data, sigma=sigma)


def calculate_every_10_epoch_range(epochs, losses, window_size=10):
    """
    计算每10个epoch的最小和最大loss
    """
    # 确保数据按epoch排序
    sorted_data = sorted(zip(epochs, losses), key=lambda x: x[0])
    epochs_sorted, losses_sorted = zip(*sorted_data)

    epoch_min = []
    epoch_max = []
    epoch_centers = []

    for i in range(0, len(epochs_sorted), window_size):
        end_idx = min(i + window_size, len(epochs_sorted))
        window_epochs = epochs_sorted[i:end_idx]
        window_losses = losses_sorted[i:end_idx]

        if window_epochs:
            min_loss = min(window_losses)
            max_loss = max(window_losses)
            center_epoch = window_epochs[len(window_epochs) // 2]

            epoch_min.append((center_epoch, min_loss))
            epoch_max.append((center_epoch, max_loss))
            epoch_centers.append(center_epoch)

    return epoch_min, epoch_max, epoch_centers


def create_smooth_min_max_curves(epoch_min, epoch_max, epochs_full, method='spline'):
    """
    创建平滑的最小值和最大值曲线
    """
    epochs_min, losses_min = zip(*epoch_min)
    epochs_max, losses_max = zip(*epoch_max)

    if method == 'spline' and len(epochs_min) > 3:
        # 使用样条插值创建平滑曲线
        epochs_min_smooth = np.linspace(min(epochs_min), max(epochs_min), 100)
        epochs_max_smooth = np.linspace(min(epochs_max), max(epochs_max), 100)

        # 创建样条插值函数
        spl_min = make_interp_spline(epochs_min, losses_min, k=3)
        spl_max = make_interp_spline(epochs_max, losses_max, k=3)

        losses_min_smooth = spl_min(epochs_min_smooth)
        losses_max_smooth = spl_max(epochs_max_smooth)

        return epochs_min_smooth, losses_min_smooth, epochs_max_smooth, losses_max_smooth
    else:
        # 使用高斯滤波平滑
        losses_min_smooth = smooth_data(losses_min, sigma=1.5)
        losses_max_smooth = smooth_data(losses_max, sigma=1.5)

        return epochs_min, losses_min_smooth, epochs_max, losses_max_smooth

def calculate_moving_range(data, window_size=10):
    """
    计算移动窗口内的最大值和最小值
    """
    df = pd.DataFrame(data, columns=['loss'])
    df['max'] = df['loss'].rolling(window=window_size, center=True).max()
    df['min'] = df['loss'].rolling(window=window_size, center=True).min()
    return df['max'].values, df['min'].values

def plot_loss_curves(epoch_loss):
    """
    绘制各种loss曲线图
    """
    if not epoch_loss:
        print("未找到有效的loss数据")
        return
    
    # 提取数据
    epochs = [item[0] for item in epoch_loss]
    obs_losses = [item[1] for item in epoch_loss]
    phys_losses = [item[2] for item in epoch_loss]
    
    # 平滑数据
    smoothed_obs_losses = smooth_data(obs_losses)
    smoothed_phys_losses = smooth_data(phys_losses)
    
    # 计算移动范围
    max_losses, min_losses = calculate_moving_range(obs_losses)
    smoothed_max, smoothed_min = calculate_moving_range(smoothed_obs_losses)

    # 计算每10个epoch的最小最大值
    epoch_min, epoch_max, epoch_centers = calculate_every_10_epoch_range(epochs, obs_losses, window_size=10)
    epoch_min_phys, epoch_max_phys, epoch_centers_phys = calculate_every_10_epoch_range(epochs, phys_losses, window_size=10)

    # 创建平滑的最小最大曲线
    (epochs_min_smooth, losses_min_smooth,
     epochs_max_smooth, losses_max_smooth) = create_smooth_min_max_curves(epoch_min, epoch_max, epochs)

    (epochs_min_smooth_phys, losses_min_smooth_phys,
     epochs_max_smooth_phys, losses_max_smooth_phys) = create_smooth_min_max_curves(epoch_min_phys, epoch_max_phys, epochs)

    # 提取原始的最小最大值点
    # epochs_min_raw, losses_min_raw = zip(*epoch_min)
    # epochs_max_raw, losses_max_raw = zip(*epoch_max)
    
    # 创建图表
    fig, axes = plt.subplots(2, 4, figsize=(18, 12))
    # fig.suptitle('Training Loss Analysis', fontsize=16, fontweight='bold')
    
    # 1. 原始loss曲线
    axes[0, 0].plot(epochs, obs_losses, 'b-', linewidth=2, label='Original Loss')
    axes[0, 0].set_title('Original Loss Curve')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Loss')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # 2. 平滑后的loss曲线
    axes[0, 1].plot(epochs, smoothed_obs_losses, 'r-', linewidth=2, label='Smoothed Loss')
    axes[0, 1].set_title('Smoothed Loss Curve')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].legend()
    
    # 3. loss变化趋势（一阶差分）
    loss_diff = np.diff(obs_losses)
    smoothed_diff = smooth_data(loss_diff)

    axes[0, 2].plot(epochs[1:], loss_diff, 'g-', linewidth=2, label='Loss Change', alpha=0.7)
    axes[0, 2].plot(epochs[1:], smoothed_diff, 'purple', linewidth=2,
                    label='Smoothed Change', alpha=0.8)
    axes[0, 2].axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Zero Line')
    axes[0, 2].set_title('Loss Change Trend (First Difference)')
    axes[0, 2].set_xlabel('Epoch')
    axes[0, 2].set_ylabel('Loss Change')
    axes[0, 2].grid(True, alpha=0.3)
    axes[0, 2].legend()

    
    # 4. 平滑loss曲线 + 平滑的最小最大曲线
    axes[0, 3].plot(epochs, smoothed_obs_losses, 'purple', linewidth=2,
                    label='Smoothed Loss', alpha=0.8)
    axes[0, 3].plot(epochs_min_smooth, losses_min_smooth, 'g-', linewidth=2,
                    label='Smoothed Min Curve')
    axes[0, 3].plot(epochs_max_smooth, losses_max_smooth, 'r-', linewidth=2,
                    label='Smoothed Max Curve')
    axes[0, 3].fill_between(epochs_min_smooth, losses_min_smooth, losses_max_smooth,
                            alpha=0.2, color='orange', label='Min-Max Range')
    axes[0, 3].set_title('Smoothed Loss with Smoothed Min-Max Curves')
    axes[0, 3].set_xlabel('Epoch')
    axes[0, 3].set_ylabel('Loss')
    axes[0, 3].grid(True, alpha=0.3)
    axes[0, 3].legend()

    # 5. 原始loss曲线
    axes[1, 0].plot(epochs, phys_losses, 'b-', linewidth=2, label='Original Phys_loss')
    axes[1, 0].set_title('Original Phys_loss Curve')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Loss')
    axes[1, 0].grid(True, alpha=0.3)
    axes[1, 0].legend()

    # 6. 平滑后的loss曲线
    axes[1, 1].plot(epochs, smoothed_phys_losses, 'r-', linewidth=2, label='Smoothed Phys_loss')
    axes[1, 1].set_title('Smoothed Phys_loss Curve')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Loss')
    axes[1, 1].grid(True, alpha=0.3)
    axes[1, 1].legend()

    # 7. loss变化趋势（一阶差分）
    loss_diff_phys = np.diff(phys_losses)
    smoothed_diff_phys = smooth_data(loss_diff_phys)

    axes[1, 2].plot(epochs[1:], loss_diff_phys, 'g-', linewidth=2, label='Phys_loss Change', alpha=0.7)
    axes[1, 2].plot(epochs[1:], smoothed_diff_phys, 'purple', linewidth=2,
                    label='Smoothed Change', alpha=0.8)
    axes[1, 2].axhline(y=0, color='r', linestyle='--', alpha=0.5, label='Zero Line')
    axes[1, 2].set_title('Phys_loss Change Trend (First Difference)')
    axes[1, 2].set_xlabel('Epoch')
    axes[1, 2].set_ylabel('Loss Change')
    axes[1, 2].grid(True, alpha=0.3)
    axes[1, 2].legend()

    # 8. 平滑loss曲线 + 平滑的最小最大曲线
    axes[1, 3].plot(epochs, smoothed_phys_losses, 'purple', linewidth=2,
                    label='Smoothed Loss', alpha=0.8)
    axes[1, 3].plot(epochs_min_smooth_phys, losses_min_smooth_phys, 'g-', linewidth=2,
                    label='Smoothed Min Curve')
    axes[1, 3].plot(epochs_max_smooth_phys, losses_max_smooth_phys, 'r-', linewidth=2,
                    label='Smoothed Max Curve')
    axes[1, 3].fill_between(epochs_min_smooth_phys, losses_min_smooth_phys, losses_max_smooth_phys,
                            alpha=0.2, color='orange', label='Min-Max Range')
    axes[1, 3].set_title('Smoothed Phys_loss with Smoothed Min-Max Curves')
    axes[1, 3].set_xlabel('Epoch')
    axes[1, 3].set_ylabel('Loss')
    axes[1, 3].grid(True, alpha=0.3)
    axes[1, 3].legend()

    
    plt.tight_layout()
    plt.show()
    
    # 打印统计信息
    # print(f"总epoch数: {len(epochs)}")
    # print(f"最终loss: {losses[-1]:.4f}")
    # print(f"最小loss: {min(losses):.4f} (epoch {epochs[losses.index(min(losses))]})")
    # print(f"最大loss: {max(losses):.4f} (epoch {epochs[losses.index(max(losses))]})")

def save_loss_data(epoch_loss, output_file='loss_data.csv'):
    """
    保存解析的loss数据到CSV文件
    """
    df = pd.DataFrame(epoch_loss, columns=['Epoch', 'Loss', 'Timestamp'])
    df.to_csv(output_file, index=False)
    print(f"Loss数据已保存到: {output_file}")

# 主程序
if __name__ == "__main__":
    # 设置日志文件路径
    # log_file_path = "/media/zjl/7C24CC1724CBD276/data/result/128_3600FFF/20251203_155502.log"  # 替换为你的.log文件路径
    # log_file_path = "/media/zjl/7C24CC1724CBD276/data/result/128_14400_train_2001_new/20260614_172630.log"  # 14400第一次训练日志

    # log_file_path = "/media/zjl/7C24CC1724CBD276/data/result/128_7200_val_2002/20260720_191139.log"  # 7200第一次训练日志
    # log_file_path = '/media/zjl/7C24CC1724CBD276/code/CoLMPy/output/20260802_191626.log'  # 7200第一次训练
    log_file_path = 'E:\\qcoder\\CoLMPy\\output\\20260831_185432.log'  # 7200第一次训练


    
    try:
        # 解析日志文件
        print("正在解析日志文件...")
        epoch_loss_data = parse_log_file(log_file_path)
        
        if epoch_loss_data:
            print(f"成功解析 {len(epoch_loss_data)} 条loss记录")
            
            # 保存数据
            # save_loss_data(epoch_loss_data)
            
            # 绘制曲线图
            print("正在生成图表...")
            plot_loss_curves(epoch_loss_data)
            
        else:
            print("未找到符合格式的loss记录")
            
    except FileNotFoundError:
        print(f"错误: 找不到文件 {log_file_path}")
    except Exception as e:
        print(f"处理文件时发生错误: {e}")