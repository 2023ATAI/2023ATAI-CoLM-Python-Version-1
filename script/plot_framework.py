# -*- coding: utf-8 -*-
"""绘制 CoLM-AI 深度学习框架图（对应论文 Methods 2.2-2.4 章节）。

框架图要素：数据加载、模型动态加载机制、训练、损失函数、模型保存。
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams["mathtext.fontset"] = "cm"

C = dict(dat='#DDEBF7', mdl='#FBE5D6', phy='#E2EFDA', trn='#FFF2CC', cfg='#EDEDED',
         ext='#FFFFFF')
EC = dict(dat='#2E75B6', mdl='#C55A11', phy='#548235', trn='#BF9000', cfg='#595959')


def box(ax, x, y, w, h, text, fc='#F7F7F7', ec='#404040', fs=10, lw=1.3,
        weight='normal', ls='-'):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.06,rounding_size=0.12',
                                fc=fc, ec=ec, lw=lw, linestyle=ls, zorder=3))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, fontweight=weight, zorder=4)


def arrow(ax, p1, p2, color='#2F2F2F', lw=1.4, ls='-', ms=15):
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle='-|>', mutation_scale=ms,
                                 color=color, lw=lw, linestyle=ls, zorder=2))


def region(ax, x, y, w, h, title, fc, ec):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.02,rounding_size=0.15',
                                fc=fc, ec=ec, lw=1.5, alpha=0.55, zorder=1))
    ax.text(x + 0.25, y + h - 0.3, title, fontsize=12.5, fontweight='bold',
            color=ec, zorder=5, va='top')


fig, ax = plt.subplots(figsize=(17.2, 13.8))
ax.set_xlim(0, 17.2)
ax.set_ylim(0, 13.8)
ax.axis('off')

# ======================= 区域背景 =======================
region(ax, 0.4, 11.35, 16.7, 1.75, 'Configuration and Dynamic Component Assembly',
       C['cfg'], EC['cfg'])
region(ax, 0.4, 8.75, 16.7, 2.35, 'Data Loading', C['dat'], EC['dat'])
region(ax, 0.4, 6.55, 16.7, 2.0, 'Neural Parameterization', C['mdl'], EC['mdl'])
region(ax, 0.4, 4.35, 16.7, 1.95, 'Differentiable Physical Pathway', C['phy'], EC['phy'])
region(ax, 0.4, 0.32, 16.7, 3.85, 'Online Training, Loss and Saving', C['trn'], EC['trn'])

ax.text(8.6, 13.42, 'CoLM-AI Framework: Online Training of a Differentiable Soil Surface '
                   'Resistance Parameterization',
        ha='center', va='center', fontsize=14.5, fontweight='bold', color='#1F1F1F')

# ======================= 配置区 =======================
box(ax, 0.8, 11.6, 3.7, 1.15, 'YAML configuration files\nmodel / dataset / sampler / loss',
    C['cfg'], EC['cfg'], fs=10)
box(ax, 5.1, 11.6, 3.7, 1.15, 'LandBuilder and factory\ncomponent registry\nlazy construction',
    C['cfg'], EC['cfg'], fs=10)
box(ax, 9.4, 11.6, 5.3, 1.15,
    'Dynamically assembled components\nmodel_  |  optimizer  |  loss_function\nsampler  |  dataset',
    C['cfg'], EC['cfg'], fs=10)
arrow(ax, (4.5, 12.175), (5.1, 12.175))
arrow(ax, (8.8, 12.175), (9.4, 12.175))
# 动态装配虚线（组件 -> 下游）
for x0, label in [(10.2, 'dataset, sampler'), (12.0, 'model_, optimizer'),
                  (13.8, 'loss_function')]:
    arrow(ax, (x0, 11.6), (x0, 11.02), color=EC['cfg'], ls=':', lw=1.3)
    ax.text(x0, 11.24, label, ha='center', va='center', fontsize=8.5, color=EC['cfg'],
            rotation=0)

# ======================= 数据加载区 =======================
box(ax, 0.9, 9.55, 4.0, 1.15,
    'GSWP3 meteorological forcing\n12 variables', C['dat'], EC['dat'], fs=10.5)
box(ax, 5.2, 9.55, 4.0, 1.15,
    'Soil descriptors\n17 variables', C['dat'], EC['dat'], fs=10.5)
box(ax, 2.35, 8.85, 5.5, 0.58,
    'SamplerRss: FIFO queue, sliding window of $T=7$ steps', C['dat'], EC['dat'], fs=10)
arrow(ax, (2.9, 9.55), (3.4, 9.43))
arrow(ax, (7.2, 9.55), (6.4, 9.43))
arrow(ax, (5.1, 8.85), (2.9, 8.08))
ax.text(4.15, 8.42, 'input tensor $X \\in \\mathbb{R}^{T \\times D}$,  $D=29$',
        ha='center', va='center', fontsize=9.5, color='#2E75B6')

# GLEAM 观测（用于损失监督）
box(ax, 10.6, 9.45, 3.2, 1.15, 'GLEAM v4.1a\nET observations', C['ext'], '#808080',
    fs=10.5)

# ======================= 模型区 =======================
box(ax, 0.9, 6.75, 4.0, 1.35,
    'Sequence encoder\n$h_t = \\Phi(h_{t-1}, x_t; \\theta)$', C['mdl'], EC['mdl'], fs=10.5)
box(ax, 5.2, 6.75, 4.0, 1.35,
    'Regression head\n$\\hat{r}_{ss} = g_{\\phi}(z)$\n$\\hat{r}_{ss} \\leftarrow \\max(0, \\hat{r}_{ss})$',
    C['mdl'], EC['mdl'], fs=10.5)
arrow(ax, (4.9, 7.4), (5.2, 7.4))

# ======================= 物理通路区 =======================
box(ax, 0.9, 4.55, 4.0, 1.2,
    'Ground flux module\n$r_{ss}$ enters flux solver', C['phy'], EC['phy'], fs=10.5)
box(ax, 5.2, 4.55, 4.0, 1.2,
    'Leaf temperature module\ndew branch handled by STE', C['phy'], EC['phy'], fs=10.5)
box(ax, 14.4, 4.6, 2.45, 1.15,
    'All flux calculations\ndifferentiable, retained\nin the graph', C['phy'], EC['phy'], fs=9.5)
arrow(ax, (2.9, 6.75), (2.9, 5.75))
arrow(ax, (7.2, 6.75), (7.2, 5.75))
arrow(ax, (2.9, 4.55), (3.4, 4.15))
arrow(ax, (7.2, 4.55), (5.8, 4.15))

# 物理基线旁路（Huber 参考）
box(ax, 9.8, 5.55, 3.4, 1.1,
    'Physics baseline\nSL14 / SZ09 / TR13 / LP92 / S92', C['phy'], EC['phy'], fs=9.5)
box(ax, 9.8, 4.5, 3.4, 0.9, '$\\overline{\\lambda E}^{\\mathrm{ph}}$\n(daily mean)',
    C['phy'], EC['phy'], fs=10)
arrow(ax, (11.5, 5.55), (11.5, 5.4))
arrow(ax, (11.5, 4.5), (11.5, 5.05), color=EC['trn'], ls=':', lw=1.4)

# ======================= 训练与保存区 =======================
box(ax, 2.85, 3.35, 4.0, 0.72, 'Latent heat flux $\\lambda E$ per step',
    C['trn'], EC['trn'], fs=10.5)
box(ax, 0.9, 2.45, 4.0, 0.82,
    'Daily accumulation\n$\\overline{\\lambda E} = \\frac{1}{M}\\sum_{m=1}^{M} \\lambda E_m$',
    C['trn'], EC['trn'], fs=10)
box(ax, 0.9, 1.5, 4.0, 0.85,
    'Total loss\n$\\mathcal{L} = \\mathcal{L}_{\\mathrm{obs}} + 0.1\\, \\mathcal{L}_{\\mathrm{phys}}$',
    C['trn'], EC['trn'], fs=10.5)
box(ax, 0.9, 0.68, 4.0, 0.72,
    'Backward pass\nGradients flow through physics', C['trn'], EC['trn'], fs=10)
arrow(ax, (4.85, 3.35), (2.9, 3.27))
arrow(ax, (2.9, 2.45), (2.9, 2.35))
arrow(ax, (2.9, 1.5), (2.9, 1.4))

# 损失细节框
box(ax, 10.2, 3.55, 6.9, 1.5,
    '$\\mathcal{L}_{\\mathrm{obs}} = \\mathrm{RMSE}(\\overline{\\lambda E},\\, \\mathrm{GLEAM})$\n'
    '$\\mathcal{L}_{\\mathrm{phys}} = \\mathrm{Huber}(\\overline{\\lambda E},\\, '
    '\\overline{\\lambda E}^{\\mathrm{ph}},\\, \\delta = 5.0)$\n'
    '$\\mathcal{L} = \\mathcal{L}_{\\mathrm{obs}} + 0.1\\, \\mathcal{L}_{\\mathrm{phys}}$',
    C['trn'], EC['trn'], fs=10.5)
# GLEAM 虚线到损失细节框
arrow(ax, (13.8, 9.45), (14.2, 9.45), color='#808080', ls=':', lw=1.4)
arrow(ax, (14.2, 9.45), (14.2, 5.05), color='#808080', ls=':', lw=1.4)
arrow(ax, (10.2, 4.3), (4.9, 1.95), color=EC['trn'], ls=':', lw=1.5)

# 优化器与保存
box(ax, 9.9, 0.55, 3.4, 1.0,
    'SGD optimizer\nmomentum 0.9, weight decay $4\\times10^{-5}$\npolynomial decay',
    C['trn'], EC['trn'], fs=9.5)
box(ax, 13.7, 0.55, 3.2, 1.0,
    'Save\nmodel.pth every save_interval\ndaily output nc files', C['trn'], EC['trn'], fs=9.5)
arrow(ax, (4.9, 1.05), (9.9, 1.05))
arrow(ax, (13.3, 1.05), (13.7, 1.05))

# 参数更新循环（沿画布左缘与底边）
arrow(ax, (11.6, 0.55), (11.6, 0.16))
arrow(ax, (11.6, 0.16), (0.35, 0.16))
arrow(ax, (0.35, 0.16), (0.35, 7.45))
arrow(ax, (0.35, 7.45), (0.9, 7.45))
ax.text(0.62, 0.16, 'parameter update loop, one epoch per simulated day',
        ha='left', va='center', fontsize=9, color='#8B5E00', style='italic', rotation=0)

fig.savefig('framework_diagram.png', dpi=300, bbox_inches='tight', facecolor='white')
print('saved: framework_diagram.png')
