# H-RFGS

**面向接入点布设与波束选择的可复用复信道辐射场（Reusable Complex-Channel Radiance Fields for Access Point Placement and Beam Selection）**

[![Dataset on ModelScope](https://img.shields.io/badge/ModelScope-LeafDot37%2FH--RFGS-blue)](https://modelscope.cn/datasets/LeafDot37/H-RFGS)
[![License](https://img.shields.io/badge/License-Apache_2.0-green)](LICENSE)

[English](README.md) | **简体中文**

`H-RFGS` 直接从冻结的光学 3D 高斯重建出发，面向未见过的发射端位置、面板朝向（yaw）与阵列激励权值预测复时延信道响应 $H_n \in \mathbb{C}^{M \times T}$，无需针对每个新发射机重新拟合。模型在有效时延单元上构造零和正交投影（$I - J$），在严格保持归一化常规波束成形（CBF）方向图与发射阵列 Gram 矩阵 $Q = A^{\mathsf{H}}A$（即全部波束功率排序）不变的前提下，协同修正接收协方差以提升 Capon/MVDR 成像质量。

<p align="center">
  <img src="docs/figures/application.png" alt="Moving transmitter task" width="96%"/>
</p>

## 模型架构与数学不变量

<p align="center">
  <img src="docs/figures/architecture.png" alt="H-RFGS pipeline" width="96%"/>
</p>

1. **光学几何支撑（每个场景预计算一次）**：将冻结的光学 3D 高斯体素池化为带朝向信息的表面散射单元与候选反射平面。
2. **发射端条件化射频场**：在任何接收机查询之前，仅根据发射位置预测正值表面单元幅度系数 $a_i(\mathbf{t})$ 与阵列复方向因子 $f_{ni}$。
3. **正交协方差修正**：在 DFT 正交波束与主波束构成的基上求解受约束的 Procrustes 正交投影，使 MVDR 空间谱精度显著提升的同时，精确保持归一化 CBF 与所有发射波束功率排序。

<p align="center">
  <img src="docs/figures/invariants.png" alt="Orthogonal covariance refinement invariants" width="96%"/>
</p>

## 核心实验结果

| 评测协议 | 方法 / 配置 | 目标发射机训练视角数 | 测试链路 / 视角数 | CBF LPIPS ↓ | MVDR LPIPS ↓ | PSNR (CBF / MVDR, dB) ↑ | 波束 / 布设指标 |
|---|---|---|---|---|---|---|---|
| 公开固定发射机视角（Public fixed-TX） | **H-RFGS**（零样本泛化发射机） | 0 | 640 | **0.327** | **0.335** | **15.44** / 15.24 | — |
| 公开固定发射机视角（Public fixed-TX） | RF-3DGS（官方发布版本） | 2,560 | 640 | 0.446 | 0.391 | 14.13 / **16.02** | — |
| 未见发射端与接收端（NIST 大厅） | H-RFGS，单各向同性天线 | 0 | 768 | 0.255 | 0.149 | 17.70 / **21.49** | — |
| 未见发射端与接收端（NIST 大厅） | H-RFGS，4×4 平面阵列 | 0 | 768 | 0.279 | 0.269 | 17.16 / 16.91 | **85.8%**（0 次探测）/ **88.9%**（2 次探测）保持功率 |
| 阵列激励与朝向切换（0° / 60°） | H-RFGS，4 类波束 × 2 朝向 | 0 | 4,096 | 0.289 | 0.266 | 16.99 / 17.17 | — |
| 接入点位置选择（4 候选点） | H-RFGS，10 条保留测试路径 | 0 | 320 | — | — | — | 相比原位平均增益 **1.09 dB**（最近邻规则：0.05 dB） |

<p align="center">
  <img src="docs/figures/spectra.png" alt="Public spectra comparison" width="96%"/>
</p>

<p align="center">
  <img src="docs/figures/decisions.png" alt="Transmit beam selection and placement" width="96%"/>
</p>

## 仓库目录结构

```text
H-RFGS/
├── src/hrfgs/               # 核心信道场模型、多阶段训练、正交投影、谱渲染与命令行工具
├── scripts/
│   ├── download_data.py     # 从魔搭社区下载并校验 SHA-256（LeafDot37/H-RFGS）
│   ├── prepare_gaussians.py # 从冻结 3DGS point_cloud.ply 构建 *.field.npz 光学支撑结构
│   ├── train.py             # 从物理 3D 高斯文件出发的开放多阶段训练管线
│   ├── evaluate_all.py      # 端到端全量评测，输出 {CBF,MVDR}/{gt,renders}、compare/ 配对行图、w/w' 权值与总览图
│   ├── reproduce_figures.py # 复现全部 17 张论文图表
│   └── figures/             # 各图表独立绘制脚本
├── tests/                   # 确定性单元测试（正交不变量、PLY 解析与合成环境端到端测试）
├── examples/
│   ├── rf3dgs_public/       # 全部 640 个 RF-3DGS 公开测试视角结果（{CBF,MVDR}/{gt,renders}、compare/）与位姿
│   ├── iso/                 # 公开 + 全部 68 个未见仿真 TX（frozen 12 + reserve 8 + sealed 4 + blind 4 + mobility 40）与 summary.json
│   └── panel/               # 全部 12 个未见 TX（1200–1211）+ 4 个波束切换 TX（912–915）、weights/（w/w'）与 summary.json
└── docs/figures/            # 上文展示的论文概览图与实验对比图
```

## 快速开始与端到端复现

### 1. 环境安装
```bash
pip install -e .
pip install -r requirements.txt
```

### 2. 无数据单元测试与合成场景端到端冒烟测试
无需下载外部数据，约 10 秒完成验证：
```bash
python -m unittest discover -s tests -v
python -m hrfgs.demo --output runs/demo
```
预期验证项：
- 正交 Procrustes / 均衡投影不变量（$Q$ 相对误差 $< 2\times 10^{-6}$，归一化 CBF 保持不变）
- 标准 3DGS `point_cloud.ply` 解析、合成房间微调、最优权值 `w` 与次选权值 `w'` 选择，并在 `runs/demo/` 下生成 `{CBF,MVDR}/{gt,renders}/` 与逐视角配对 `compare/` 行图（含 `Optical + CBF 参考/预测 + MVDR 参考/预测`）。

### 3. 从魔搭社区下载预训练模型、物理高斯与评测数据（ModelScope）
全部预训练权重（`WT8_point.pt`、`V20_plain_12000.pt`、`V22_energy.pt`、`P19_joint.pt`、`P26_set_2.pt`、`lobby.field.npz`）、原始冻结物理 3D 高斯（`physical_gaussians/point_cloud.ply`）、测试集划分与图表数值输入均托管在魔搭社区：
👉 **[https://modelscope.cn/datasets/LeafDot37/H-RFGS](https://modelscope.cn/datasets/LeafDot37/H-RFGS)**

```bash
# Quick（约 120 MB）：仅预训练模型、索引及图表数值输入
python scripts/download_data.py --subset quick --output data

# Evaluation（约 2.2 GB）：额外包含全部保留测试集（frozen、commands、mobility）
python scripts/download_data.py --subset eval --output data

# Training（约 4.8 GB）：额外包含原始物理 3D 高斯（point_cloud.ply）与训练标签
python scripts/download_data.py --subset train --output data

# Full（约 7.7 GB）：完整归档文件（含 SHA-256 自动校验）
python scripts/download_data.py --subset full --output data
```

### 4. 全量端到端评测（全部 5 个协议）与论文图表复现
```bash
# 运行全部 5 个评测协议（demo、public 640 视角、frozen iso/panel + w/w'、commands、mobility），
# 保存 {CBF,MVDR}/{gt,renders}/、逐视角配对 compare/ 行图、波束权值并生成各任务总览图：
python scripts/evaluate_all.py --data-dir data --split all --output outputs/eval

# 单独重绘全部 17 张论文图表（自动叠加最新本地评测指标）：
python scripts/reproduce_figures.py --data-dir data --eval-dir outputs/eval --output outputs/figures
```
未指定 `--rf3dgs-dir` 时，`public` 协议会自动读取仓库内自带的 `examples/rf3dgs_public/`；如需基于外部 RF-3DGS 数据集路径并计算 VGG LPIPS，可传入 `--rf3dgs-dir /path/to/RF-3DGS_dataset --lpips`。

### 5. 从物理 3D 高斯（`point_cloud.ply`）从头重训
```bash
# 仅执行阶段 0：将原始 3DGS point_cloud.ply 转换为 lobby.field.npz
python scripts/prepare_gaussians.py --geometry data/physical_gaussians/point_cloud.ply --output outputs/retrain/lobby.field.npz

# 完整多阶段训练（support -> base -> iso_filter -> iso_energy -> panel）并验证前向推理
python scripts/train.py --data-dir data --geometry data/physical_gaussians/point_cloud.ply --output outputs/retrain --evaluate-after
```

## 单链路命令行查询示例
```bash
python -m hrfgs query \
  --geometry data/field_v1/models/lobby.field.npz \
  --weights data/field_v1/models/WT8_point.pt \
  --filter data/field_v1/models/P26_set_2.pt \
  --calibration data/field_v1/models/P19_joint.pt \
  --projection balanced \
  --panel 4 4 --pattern tr38901 --tx-yaw 35 \
  --tx 6.9 0.0 0.3 --rx 1.5 -3.0 0.2 --rx-yaw 90 \
  --output runs/link_query
```

## 开源许可
本仓库代码基于 [Apache 2.0 License](LICENSE) 开源；所引用的第三方场景与数据集资产遵循其各自原始许可协议。
