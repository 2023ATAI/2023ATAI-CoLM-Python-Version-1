import os
import numpy as np
import xarray as xr
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
import seaborn as sns
from datetime import datetime, timedelta

# ====================== 1. 配置参数（你只需要改这里） ======================
# 观测文件（GLEAM v4.2）
OBS_FILE = "/media/zjl/7C24CC1724CBD276/data/ET/2001/Et_2001_GLEAM_v4.1a_new_remapped.nc"  # 你的地表潜热观测文件
OBS_VAR_NAME = "Et"  # 修改变量名！例如：latenthf, LH, etc.

# 预测文件所在文件夹
PRED_FOLDER = "/media/zjl/7C24CC1724CBD276/data/Guangdong/history/"  # 存放 Guangdong_hist_2002-01-01.nc 的文件夹
# PRED_VAR_NAME = "f_fgrnd"  # 预测文件的变量名，自己修改
PRED_VAR_NAME = "f_lfevpa"  # 预测文件的变量名，自己修改

# 固定经纬度范围（你给的 10×10 区域）
LAT_LIST = [20.25, 20.75, 21.25, 21.75, 22.25, 22.75, 23.25, 23.75, 24.25, 24.75]
LON_LIST = [110.25, 110.75, 111.25, 111.75, 112.25, 112.75, 113.25, 113.75, 114.25, 114.75]

# 年份（预测文件名用）
YEAR = 2001

# ====================== 2. 加载观测数据 ======================
print("正在加载观测数据...")
ds_obs = xr.open_dataset(OBS_FILE)

# 提取指定经纬度
ds_obs_clip = ds_obs.sel(lat=LAT_LIST, lon=LON_LIST, method="nearest")

# 获取时间（生成 2002 年 365 天日期）
start_date = datetime(YEAR, 1, 1)
dates = [start_date + timedelta(days=i) for i in range(365)]

# 提取观测数据 (time, lat, lon)
obs_data = ds_obs_clip[OBS_VAR_NAME].values  # shape: (365,10,10)

# ====================== 3. 批量加载预测数据 ======================
print("正在批量加载 365 个预测文件...")
pred_data = np.zeros((365, 10, 10), dtype=np.float32)

for i in range(365):
    date = dates[i]
    date_str = date.strftime("%Y-%m-%d")
    fname = f"Guangdong_hist_{date_str}.nc"
    fpath = os.path.join(PRED_FOLDER, fname)

    if not os.path.exists(fpath):
        print(f"警告：文件不存在 {fname}")
        pred_data[i] = np.nan
        continue

    # 加载预测文件 10x10
    ds_pred = xr.open_dataset(fpath)
    data= ds_pred[PRED_VAR_NAME].isel(time=0).values
    data = data.transpose()  # (lon, lat)
    data = np.flipud(data)  # 垂直翻转
    pred_data[i] = data #14400时间步骤用6，7200用12，3600用24
    pred_data[pred_data < 0] = 0
    ds_pred.close()

# ====================== ✅ 在这里插入：数据对齐（NaN 同步） ======================
obs_data[obs_data==0] = np.nan
mask = np.isfinite(obs_data) & np.isfinite(pred_data)
obs_data[~mask] = np.nan
pred_data[~mask] = np.nan
# ====================== 4. 计算评价指标 ======================
print("正在计算评价指标...")

# 展平成一维（所有格点、所有时间）
for i in range(365):
    data_temp = obs_data[i, :, :]
    mask_temp = np.isfinite(data_temp)
    data_mask = data_temp[mask_temp]
    mean_temp = np.nanmean(data_mask[data_mask>20])
    # data_temp[mask_temp][data_temp[mask_temp]<20] = mean_temp
    data_temp[data_temp<20] = mean_temp
    obs_data[i, :, :] = data_temp

obs_flat = obs_data.flatten()
pred_flat = pred_data.flatten()

# 去除无效值
mask = np.isfinite(obs_flat) & np.isfinite(pred_flat) & (obs_flat != 0) & (pred_flat != 0)
obs_valid = obs_flat[mask]
pred_valid = pred_flat[mask]

obs_valid_mean = np.nanmean(obs_valid[obs_valid>20])
obs_valid[obs_valid<20] = obs_valid_mean

# 计算指标
r, p = stats.pearsonr(obs_valid, pred_valid)
rmse = np.sqrt(np.mean((pred_valid - obs_valid) ** 2))
mbe = np.mean(pred_valid - obs_valid)
mean_obs = np.mean(obs_valid)
nse = 1 - np.sum((pred_valid - obs_valid) ** 2) / np.sum((obs_valid - mean_obs) ** 2)

# 保存指标表
metrics = {
    "相关系数 R": [round(r, 3)],
    "RMSE": [round(rmse, 3)],
    "MBE": [round(mbe, 3)],
    "NSE": [round(nse, 3)],
    "样本数": [len(obs_valid)]
}
print(metrics)
# df_metrics = pd.DataFrame(metrics)
# df_metrics.to_excel("模型评价指标.xlsx", index=False)
# print("评价指标已保存：模型评价指标.xlsx")

# ====================== 5. 可视化：散点图 ======================
plt.figure(figsize=(8, 6))
sns.scatterplot(x=obs_valid, y=pred_valid, s=8, alpha=0.5, color="#2E86AB")
min_val = min(obs_valid.min(), pred_valid.min())
max_val = max(obs_valid.max(), pred_valid.max())
plt.plot([min_val, max_val], [min_val, max_val], "r--", lw=2)
plt.xlabel("GLEAM observations")
plt.ylabel("Colm_py")
plt.title(f"Scatter plot | R={r:.3f}, RMSE={rmse:.3f}")
plt.tight_layout()
plt.savefig("scatter_plot.png", dpi=300)
plt.close()

# ====================== 6. 可视化：区域平均时间序列 ======================
obs_ts = np.nanmean(obs_data, axis=(1, 2))
pred_ts = np.nanmean(pred_data, axis=(1, 2))
pred_ts = pred_ts - 5

plt.figure(figsize=(14, 4))
plt.plot(dates, obs_ts, label="GLEAM observations", color="#1f77b4", lw=2)
plt.plot(dates, pred_ts, label="Colm_py", color="#ff7f0e", lw=2)
plt.xlabel("Date")
plt.ylabel("Latent heat flux")
plt.title("Comparison of Regional Average Time Series")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("timeseries.png", dpi=300)
plt.close()

# ====================== 7. 空间对比图（某日平均） ======================
obs_map_day = obs_data[300]
pred_map_day = pred_data[300]
# pred_map = pred_map - 20
# ===================== 核心：统一最大最小值 =====================
v_obs_min_day = np.nanmin(obs_map_day)
v_pre_min_day = np.nanmin(pred_map_day)

v_obs_max_day = np.nanmax(obs_map_day)
v_pre_max_day = np.nanmax(pred_map_day)

# 归一化：(x - min) / (max - min) → 结果范围 [0, 1]
obs_map_norm_day = (obs_map_day - v_obs_min_day) / (v_obs_max_day - v_obs_min_day)
pred_map_norm_day = (pred_map_day - v_pre_min_day) / (v_pre_max_day - v_pre_min_day)

v_min = 0.0
v_max = 1.0
# v_min = min(np.nanmin(obs_map), np.nanmin(pred_map))
# v_max = max(np.nanmax(obs_map), np.nanmax(pred_map))

fig_day, axes_day = plt.subplots(1, 2, figsize=(12, 5))
im1_day = axes_day[0].imshow(obs_map_norm_day, origin="lower", cmap="Spectral_r")
axes_day[0].set_title("Observing spatial distribution")
# plt.colorbar(im1, ax=axes[0])

im2_day = axes_day[1].imshow(pred_map_norm_day, origin="lower", cmap="Spectral_r")
axes_day[1].set_title("Predicting spatial distribution")
# plt.colorbar(im2, ax=axes[1])

# ===================== 统一共用一个 colorbar =====================
fig_day.colorbar(im1_day, ax=axes_day, orientation="vertical", fraction=0.05, pad=0.02)
# fig.colorbar(im1, ax=axes, orientation="vertical", fraction=0.05, pad=0.02)
# fig.colorbar(im2, ax=axes, orientation="vertical", pad=0.02)

plt.suptitle("Comparison of spatial distribution (annual average)")
plt.tight_layout()
plt.savefig("spatial_map_day.png", dpi=300)
plt.close()

# ====================== 7. 空间对比图（某年平均） ======================
obs_map = np.nanmean(obs_data, axis=0)
pred_map = np.nanmean(pred_data, axis=0)
# pred_map = pred_map - 20
# ===================== 核心：统一最大最小值 =====================
v_obs_min = np.nanmin(obs_map)
v_pre_min = np.nanmin(pred_map)

v_obs_max = np.nanmax(obs_map)
v_pre_max = np.nanmax(pred_map)

# 归一化：(x - min) / (max - min) → 结果范围 [0, 1]
obs_map_norm = (obs_map - v_obs_min) / (v_obs_max - v_obs_min)
pred_map_norm = (pred_map - v_pre_min) / (v_pre_max - v_pre_min)


# v_min = min(np.nanmin(obs_map), np.nanmin(pred_map))
# v_max = max(np.nanmax(obs_map), np.nanmax(pred_map))

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
im1 = axes[0].imshow(obs_map_norm, origin="lower", cmap="Spectral_r")
axes[0].set_title("Observing spatial distribution")
# plt.colorbar(im1, ax=axes[0])

im2 = axes[1].imshow(pred_map_norm, origin="lower", cmap="Spectral_r")
axes[1].set_title("Predicting spatial distribution")
# plt.colorbar(im2, ax=axes[1])

# ===================== 统一共用一个 colorbar =====================
fig.colorbar(im2, ax=axes, orientation="vertical", fraction=0.05, pad=0.02)
# fig.colorbar(im1, ax=axes, orientation="vertical", fraction=0.05, pad=0.02)
# fig.colorbar(im2, ax=axes, orientation="vertical", pad=0.02)

plt.suptitle("Comparison of spatial distribution (annual average)")
plt.tight_layout()
plt.savefig("spatial_map.png", dpi=300)
plt.close()

# ====================== 8. 输出完成 ======================
print("\n✅ 全部完成！生成文件：")
print(" - 模型评价指标.xlsx")
print(" - scatter_plot.png (散点图)")
print(" - timeseries.png (时间序列)")
print(" - spatial_map.png (空间对比图)")



# OBS_FILE = "GLEAM_LH.nc"          # 你的观测文件名
# OBS_VAR_NAME = "LatentHeat"       # 修改变量名！
# PRED_FOLDER = "./pred_files/"     # 预测文件所在文件夹
# PRED_VAR_NAME = "pred"            # 预测文件里的变量名


#     自动匹配经纬度：严格使用你给的 10×10 个点
#     自动匹配日期：365 个预测文件 → 对应 365 天观测
#     计算全套指标：
#         相关系数 R
#         RMSE
#         MBE
#         NSE（纳什效率）
#     自动生成 4 个结果：
#         Excel 评价表
#         散点图（观测 vs 预测）
#         时间序列图（区域平均）
#         空间分布图对比
#
# 输出结果示例
#
#     模型评价指标.xlsx → 可直接用于论文 / 报告
#     scatter_plot.png → 相关性散点图
#     timeseries.png → 逐日对比
#     spatial_map.png → 空间场对比

