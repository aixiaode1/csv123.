#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
点云聚类：把一帧点云切成"物体"（簇），供背景过滤与目标检测使用。

两种模式（顶部 MODE 或 --mode 切换）：
    polar   极坐标占据栅格（默认，推荐）
    dbscan  原始 DBSCAN（保留作对比，eps 随距离线性自适应）

为什么默认是 polar 而不是 DBSCAN：
    Mid-360L 的点间距 ∝ 距离。实测 0.01 m @1 m → 0.22 m @20 m → 1.01 m @55 m，
    差 100 倍。笛卡尔系里没有任何固定或线性 eps 能同时做到"近场不粘连、
    远场不断链"——DBSCAN 在 6666 上实测 1,509 个簇里 1,506 个是 0.9 m 处的
    传感器自反射，超过 10 m 的真实目标只有 3 个。
    Mid-360L 是旋转扫描、角步长恒定，换到（方位 × 距离）栅格后点间距变成常数。
    本质是把聚类放进正确的度量空间：栅格占据 → 形态学膨胀 → 连通分量。

polar 的四条硬约束（全部实测调出来，写在文件顶部）：
    · 必须先切水面 POLAR_ZMIN：BEV 里水面是横贯全场的薄层，不切会把一切连成一块。
    · 近场不能膨胀 POLAR_K=1：k=3 会把整条岸线串成 4000+ 点的巨簇。
    · 远场必须膨胀 POLAR_KFAR=3：40 m 外点间距 1 m > 栅格 0.5 m，8 邻域连不上。
    · 巨簇按方位切分 POLAR_SPLIT_AZ：岸线本身连续，整条聚成一块无法跟踪。

    实测效果（6666，与 DBSCAN 同帧对比）：簇数 1.0 → 27.2 / 帧，
    成簇点占比 1.9% → 70.6%，10–20 m 簇数 3 → 22,042。

输入：deskew/data/*_radar_deskew.csv（15 列）
      或 raw_data/LIDAR/*_radar.csv（同样 15 列）
输出：<输出目录>/<名>_cluster.csv          15 列不变，instance = 簇号（0 = 噪声）
      <输出目录>/<名>_cluster_windows.csv  逐窗统计（点数/簇数/噪声/最大簇）

主要步骤（convert → cluster_polar 主链路）：
    1. 切窗：按 timestamp 相对首点，以 WINDOW（0.1 s）为一个时间窗（用 round 而非
       floor 计算窗号，避免 6 位小数时间戳的浮点误差把相邻两窗合并）。
    2. 预处理：polar 模式下先按 r ∈ (RMIN, RMAX)、z > ZMIN 裁点，去掉近场传感器
       支架自反射、过远不可靠点，以及贯穿全场的薄水面层。
    3. 栅格量化：方位角 θ 与水平距离 r 分别按 POLAR_DA / POLAR_DR 量化成整数格
       (ri, ai)，行 = 距离、列 = 方位；同一格内的多个点只记一次占据（去重）。
    4. 连通分量：占据栅格先做形态学膨胀（近场 POLAR_K、远场 POLAR_KFAR），再用
       ndimage.label 取 8 邻域连通域，一个连通域即一个候选簇。
    5. 后处理：点数 < MIN_PTS 的连通域判噪声；点数 ≥ POLAR_SPLIT_MIN 的巨簇按
       POLAR_SPLIT_AZ 方位扇区切开；最后把簇号压缩成 0..K-1 写回点索引。
    6. 写盘：instance 列写簇号（0 = 噪声/小块），逐窗 flush 流式写出，并同步输出
       逐窗统计 CSV；最后打印点数/窗数/簇数/耗时。

用法（优先级：命令行 > 文件顶部「输入输出入口」常量 > 默认值）：
    python radar_filter/polar_cluster.py                      # 改 DEFAULT_INPUT 后直接跑
    python radar_filter/polar_cluster.py -i 点云.csv -o radar_filter/data
    python radar_filter/polar_cluster.py --mode polar --polar-da 0.4 --polar-k 1 --polar-kfar 4
    python radar_filter/polar_cluster.py --drop-noise        # 噪声/小块不写进输出
    python radar_filter/polar_cluster.py --selftest          # 合成数据回归测试

被谁用：
    radar_filter/background_filter.py        —— 不直接调用，但分层后走同一个栅格思想
    object_detection/radar_bridge.py  —— `from radar_filter.polar_cluster import cluster_polar`
                                         薄板扫描每层内部、以及 cluster 模式都用它

假设与限制：
    · 只做空间聚类，不用 doppler/power（要筛"正在动的目标"需另加 doppler 门限）
    · 簇号只保证"同一窗内唯一"（跨窗不跟踪：同一物体在不同窗拿到不同簇号）
    · 贴岸的桥用这个聚不开（桥台接堤岸，会连成一块）——那种场景请用
      object_detection/radar_bridge.py 的 --mode slab
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import tempfile
import time

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

# Windows 控制台默认 GBK，末尾打印 ✅ 会抛 UnicodeEncodeError；这里改成 UTF-8 + 替换
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# ================= 输入输出入口（手动改这里） =================
# 处理哪份数据、结果放哪，直接改下面两个常量（留空 "" 走默认规则）。
# 优先级：命令行 -i / -o > 这两个常量 > 默认。
DEFAULT_INPUT = r"E:\pycharm project\pacp——csv\deskew\data\6666_radar_deskew.csv"
DEFAULT_OUTPUT = r"E:\pycharm project\pacp——csv\radar_filter\data"   # 输出：可填完整 CSV 路径，也可只填目录（自动补 <名>_cluster.csv）；
                       # 留空 = 与输入同目录

# ---------------- 聚类参数（Livox Mid-360L · 水面） ----------------
EPS_NEAR = 0.15       # 近处 eps（米），r ≤ R_NEAR 时固定用它；典型 0.15（再大近场目标会粘连）
EPS_FAR  = 0.80       # 远处 eps（米），r ≥ R_FAR 时固定用它；典型 0.80（远场点稀，需放大才不断链）
R_NEAR   = 10.0       # eps 起涨距离（米）：以内用 EPS_NEAR；典型 10
R_FAR    = 70.0       # eps 到顶距离（米）：以外用 EPS_FAR，中间线性过渡；典型 70
MIN_PTS  = 10         # DBSCAN minPts：核心点邻域内（含自身）的最少点数；典型 10
MIN_SIZE = 20         # 簇内点数 < 20 → 判浪花/飞沫，丢弃；典型 20
WINDOW   = 0.1        # Mid-360L 默认 10 Hz 一帧（20 Hz 模式改 0.05）；单位秒
DIMS     = "xyz"      # Livox 的 z 准，用 3D；可选 "xy"（只做 BEV，DBSCAN 模式生效）

# ---- 聚类方式：调参改这里，不用命令行 ----
MODE = "polar"        # "polar" = 极坐标栅格（默认，稀疏数据推荐）；"dbscan" = 原 DBSCAN（对比用）

# ---- 极坐标栅格参数（MODE = "polar" 时生效）----
POLAR_DA   = 0.5      # 方位分辨率（度）：360/0.5 = 720 格；典型 0.5（越小越精细、越慢）
POLAR_DR   = 0.5      # 距离分辨率（米）：60 m / 0.5 = 120 格，留到 70 m = 140 格；典型 0.5
POLAR_K    = 1        # 近场膨胀核边长（奇数）：1 = 只做 8 邻域，不膨胀；典型 1
                      # 实测 3 会把岸线整条串成一个 4000+ 点的巨簇，1 最好
POLAR_RMIN = 1.2      # 近场裁剪（米）：切掉 0.9 m 处的传感器支架自反射；典型 1.2
POLAR_RMAX = 60.0     # 最远距离（米）：再远单帧不足 10 点，不可靠；典型 60
POLAR_ZMIN = 0.15     # 水面剔除高度（米）：去畸变 CSV 里水面在 z≈0，只保留 z > 0.15
                      # 极坐标只做 BEV，不先切水面会把全场连成一块
POLAR_RFAR = 40.0     # 远场分界（米）：超过它的栅格行改用更大的膨胀核 POLAR_KFAR；典型 40
POLAR_KFAR = 3        # 远场膨胀核边长（奇数）：40 m 外点间距 ~1 m，8 邻域连不上，需 3×3
POLAR_SPLIT_AZ  = 30.0  # 巨簇按方位切分（度），0 = 不切；典型 30（把整条岸线切成可跟踪扇区）
POLAR_SPLIT_MIN = 500   # 只有点数 >= 它的簇才切（小目标跨扇区不拆）；典型 500
SELF_MASK = ""        # 船体静态掩膜 npy 路径（radar_filter/self_mask/build_self_mask.py 生成）
                      # 留空 = 不剔除。命中掩膜的格子直接判噪声，不参与聚类；典型 "" 或 npy 路径

# ---------------- 派生路径（一般不用动） ----------------
_HERE = os.path.dirname(os.path.abspath(__file__))   # 本文件所在目录（radar_filter/）
PROJECT_ROOT = os.path.dirname(_HERE)                # 项目根目录（pacp——csv/）
OUTPUT_DIR = os.path.join(_HERE, "data")   # 本模块的 data\

# 逐窗统计 CSV 的列定义（顺序即写出顺序，勿随意改动）
STAT_FIELDS = ["window", "t_start", "points", "clusters", "dropped_small",
               "noise_pts", "clustered_pts", "largest"]


def eps_of(r, eps_near=EPS_NEAR, eps_far=EPS_FAR, r_near=R_NEAR, r_far=R_FAR):
    """按距离线性插值出每个点的 DBSCAN eps（仅 dbscan 模式使用）。

    参数:
        r: 点到雷达的水平距离，标量或 ndarray（米）。
        eps_near / eps_far: r_near 以内 / r_far 以外使用的 eps（米）。
        r_near / r_far: eps 起涨 / 到顶的距离（米）。

    返回:
        np.ndarray: 与 r 同形状的 eps；r ≤ r_near 取 eps_near，r ≥ r_far 取 eps_far，
        中间按线性过渡，最后用 np.clip 兜底防止插值越界。

    关键点:
        polar 模式不需要它——栅格化后点间距已被归一化；这里只服务于 dbscan 对比模式，
        span 用 max(..., 1e-9) 防止 r_near == r_far 时除零。
    """
    r = np.asarray(r, dtype=np.float64)
    span = max(r_far - r_near, 1e-9)
    out = eps_near + (eps_far - eps_near) * (r - r_near) / span
    return np.clip(out, eps_near, eps_far)


def _edges(pts, eps, dims="xyz"):
    """KD-Tree 半径查询建图：返回对称化后的 (ii, jj, 度数) 边列表。

    参数:
        pts: (N,3) 或 (N,2) 点坐标（米）。
        eps: 标量或长度 N 的数组，每个点各自的邻域半径（米），可来自 eps_of。
        dims: "xyz" 用 3D；"xy" 只取前两列，退化为 BEV 聚类。

    返回:
        ii, jj: 保留下来的有向边端点（已按 d(i,j) ≤ min(eps_i, eps_j) 过滤）。
        deg: 每个点的度数（含自身，d=0 必然保留），用于判定核心点。

    关键点:
        对称化：j ∈ N(i) 要求 d(i,j) ≤ min(eps_i, eps_j)——DBSCAN 的密度可达
        关系因此是对称的，聚类结果与遍历顺序无关。全部向量化（便于百万点级）。
    """
    use = pts if dims == "xyz" else pts[:, :2]      # xy 模式只取前两列（BEV）
    n = len(use)
    tree = cKDTree(use)                             # 建 KD-Tree，半径查询 O(N log N)
    raw = tree.query_ball_point(use, eps)          # 每点用各自的 eps（cKDTree 支持数组半径）
    counts = np.fromiter((len(r) for r in raw), dtype=np.int64, count=n)
    jj = np.fromiter((j for r in raw for j in r), dtype=np.int64, count=int(counts.sum()))
    ii = np.repeat(np.arange(n, dtype=np.int64), counts)   # 展开成「中心点 → 邻居」的边
    diff = use[ii] - use[jj]
    d2 = np.einsum("ij,ij->i", diff, diff)          # 用平方距离比较，省一次开方
    keep = d2 <= (eps[jj] ** 2)                     # 对称化：只保留 d ≤ min(eps_i, eps_j)
    ii, jj = ii[keep], jj[keep]
    deg = np.bincount(ii, minlength=n)             # 含自身（d=0 必然保留）
    return ii, jj, deg


def dbscan(pts, eps, min_pts, dims="xyz"):
    """DBSCAN（图连通分量实现）。返回 (labels, 簇数)。

    参数:
        pts: (N,3) 或 (N,2) 点坐标（米）。
        eps: 标量或每点数组的邻域半径（米），dbscan 模式一般传 eps_of(...)。
        min_pts: 核心点邻域内（含自身）的最少点数。
        dims: "xyz" 用 3D；"xy" 只做 BEV。

    返回:
        labels: (N,) int64，-1 = 噪声，0..K-1 = 簇号（已压缩为连续编号）。
        n_clusters: 簇数 K。

    关键点:
        核心点之间的边构成无向图 → scipy connected_components（C 内核，等价于
        经典 DBSCAN 的密度可达传播）；边界点附着到相邻核心点所在分量；最后用
        searchsorted 把稀疏分量号压缩成 0..K-1。
    """
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=np.int64), 0
    ii, jj, deg = _edges(pts, eps, dims)
    core = deg >= min_pts                             # 核心点：邻域内（含自身）至少 min_pts 个点
    if not core.any():
        return np.full(n, -1, dtype=np.int64), 0

    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = core[ii] & core[jj]                           # 只保留「核心点—核心点」的边
    g = coo_matrix((np.ones(int(m.sum()), dtype=np.int8), (ii[m], jj[m])), shape=(n, n))
    _, comp = connected_components(g, directed=False)   # 全节点编号，孤立点自成一号

    labels = np.full(n, -1, dtype=np.int64)
    labels[core] = comp[core]                         # 核心点先拿分量号，噪声点暂为 -1
    border = (~core[ii]) & core[jj]                     # 边界点（对称关系下另一侧必是核心）
    if border.any():
        b_i, b_c = ii[border], comp[jj[border]]
        uniq, first = np.unique(b_i, return_index=True)  # 每个边界点取第一个相邻核心点的分量
        labels[uniq] = b_c[first]

    ids = np.unique(labels[labels >= 0])              # 收集实际用到的分量号（可能不连续）
    out = np.full(n, -1, dtype=np.int64)      # 输出标签：噪声保持 -1
    pos = labels >= 0
    out[pos] = np.searchsorted(ids, labels[pos])         # 簇号压缩成 0..K-1
    return out, len(ids)


def drop_small(labels, n_clusters, min_size):
    """剔除小簇（浪花/飞沫）。返回 (labels, 保留簇数, 剔除簇数)。

    参数:
        labels: (N,) 聚类标签，-1 = 噪声，0..K-1 = 簇号。
        n_clusters: 输入簇数（标签上界，用于 bincount 定长）。
        min_size: 点数阈值，簇内点数 < 它即整簇剔除。

    返回:
        labels: 标签数组；被剔除簇的点改为 -1（有剔除时返回拷贝，不改原数组）。
        n_kept: 保留的簇数；n_small: 被剔除的簇数。

    关键点:
        只按簇内点数判断，与空间形状无关；典型 min_size=20 正好滤掉浪花小碎块，
        同时保住远处的稀疏真实目标（其点数通常仍 ≥ 20）。
    """
    if n_clusters == 0:
        return labels, 0, 0
    kept = labels >= 0
    if not kept.any():
        return labels, 0, 0
    counts = np.bincount(labels[kept], minlength=n_clusters)   # 每个簇的点数
    small = np.flatnonzero(counts < min_size)                  # 点数不足的簇号
    if len(small):
        labels = labels.copy()
        labels[np.isin(labels, small)] = -1                    # 整簇改判噪声
    n_kept = n_clusters - len(small)
    return labels, n_kept, len(small)


def cluster_polar(pts, r_min=POLAR_RMIN, r_max=POLAR_RMAX, da=POLAR_DA, dr=POLAR_DR,
                  k=POLAR_K, min_pts=MIN_PTS, z_min=POLAR_ZMIN,
                  r_far=POLAR_RFAR, k_far=POLAR_KFAR,
                  split_az=POLAR_SPLIT_AZ, split_min=POLAR_SPLIT_MIN,
                  self_mask=None):
    """极坐标占据栅格聚类。返回 (labels, 簇数)，-1=噪声/剔除，0..K-1=簇。

    参数:
        pts: (N,3) 点坐标（x, y, z，单位米）。
        r_min / r_max: 近场 / 远场裁剪半径（米），只保留 r_min < r < r_max 的点。
        da / dr: 方位分辨率（度）/ 距离分辨率（米），决定栅格的行列数。
        k / k_far: 近场 / 远场形态学膨胀核边长（奇数，1 = 不膨胀）。
        min_pts: 一个连通域至少多少点（占据格数）才算簇。
        z_min: 水面切除高度（米），只保留 z > z_min 的点。
        r_far: 远场分界（米），距离格超过它的行改用 k_far 膨胀核。
        split_az / split_min: 巨簇按方位切分的扇区宽度（度）与触发点数。
        self_mask: (nrr, naz) 的 bool 掩膜，True 的格子直接判噪声、不参与聚类。

    返回:
        labels: (N,) int64，-1 = 噪声/被裁掉/小块，0..K-1 = 簇号（仅同一窗内唯一）。
        n_clusters: 簇数 K。

    主要步骤:
        距离/水面门 → 方位角量化 → 占据栅格去重 → 环形补列 → 形态学膨胀（近场 k、
        远场 k_far）→ 8 邻域连通分量 → 小簇判噪 → 巨簇方位切分 → 簇号压缩写回。

    为什么不用 DBSCAN：点间距 ∝ 距离（实测 0.01 m @1 m → 1.01 m @55 m，差 100 倍），
    笛卡尔系里没有任何固定或线性 eps 能同时兼顾"近场不粘连"和"远场不断链"。
    Mid-360L 是旋转扫描、角步长恒定，换到（方位 × 距离）极坐标后点间距变成常数。
    本质是把 DBSCAN 放进正确的度量空间。

    四条实测调出来的约束（关键实现点）：
    · 必须先切水面（z_min）：BEV 里水面是横贯全场的薄层，不切会把一切连成一块。
    · 近场不能膨胀（k=1）：k=3 会把整条岸线串成 4000+ 点的巨簇。
    · 远场必须膨胀（k_far=3）：40 m 外点间距 1 m > 栅格 0.5 m，8 邻域连不上。
    · 巨簇按方位切分：岸线本身连续，整条聚成一块无法跟踪，按扇区切开。
    """
    n = len(pts)
    labels = np.full(n, -1, dtype=np.int64)   # 先全部当噪声，后面只回填被保留的点
    if n == 0:
        return labels, 0

    r = np.hypot(pts[:, 0], pts[:, 1])        # 水平距离（BEV 半径）
    # 距离门 + 水面门：切掉近场支架自反射、过远不可靠点，以及 z ≤ z_min 的水面
    idx = np.nonzero((r > r_min) & (r < r_max) & (pts[:, 2] > z_min))[0]
    if len(idx) < min_pts:
        return labels, 0

    # 栅格尺寸：行 = 距离格（nrr），列 = 方位格（naz，360° 一圈）
    naz = max(1, int(round(360.0 / da)))
    nrr = max(1, int(np.ceil(r_max / dr)))
    az = np.degrees(np.arctan2(pts[idx, 1], pts[idx, 0])) % 360.0   # 方位角归一到 [0, 360)
    # 栅格量化：连续极坐标 → 整数格索引，clip 兜住 360° / r_max 的边界越界
    ai = np.clip((az / da).astype(np.int64), 0, naz - 1)
    ri = np.clip((r[idx] / dr).astype(np.int64), 0, nrr - 1)

    # 自遮挡掩膜：命中船体静态格的点直接丢弃，既不聚类也不占格
    if self_mask is not None and self_mask.shape == (nrr, naz):
        hit = self_mask[ri, ai]
        if hit.any():                    # 船体自身：直接判噪声，也不参与连通
            keep = ~hit
            idx, az, ai, ri = idx[keep], az[keep], ai[keep], ri[keep]
            if len(idx) < min_pts:
                return labels, 0

    # 占据栅格去重：同一格里落多个点只记一次，连通域按「格」而不是按「点」计算
    occ = np.zeros((nrr, naz), bool)
    occ[ri, ai] = True

    # 方位是环形：左右各补一列，标完再裁掉，避免 0° 处被劈开
    pad = np.concatenate([occ[:, -1:], occ, occ[:, :1]], axis=1)
    # 形态学膨胀：近场用 k×k（k=1 时等价于只做 8 邻域连接）
    dil = pad if k <= 1 else ndimage.binary_dilation(pad, structure=np.ones((k, k), bool))
    if k_far > k:                                  # 远场单独放大膨胀核
        far = ndimage.binary_dilation(pad, structure=np.ones((k_far, k_far), bool))
        cut = max(1, int(np.ceil(r_far / dr)))     # 行 = 距离格
        dil = dil.copy()
        dil[cut:] = far[cut:]                      # 只替换远场行，近场仍用小核
    # 连通分量：ndimage.label 做 8 邻域标记，每个连通域 = 一个候选簇
    lab, _ = ndimage.label(dil)
    lab = lab[:, 1:-1]                             # 裁掉补出来的环形列

    # 簇标签映射回点；按点数过滤：0 号是背景，点数 < min_pts 的连通域判噪声
    cid = lab[ri, ai]
    cnt = np.bincount(cid)
    small = cnt < min_pts
    small[0] = True                                # 0 号 = 未占据背景，永远不算簇
    cid[small[cid]] = 0

    # 巨簇按方位扇区切开（岸线整条连成一块，无法跟踪）
    if split_az > 0 and cid.max() > 0:
        nsec = max(1, int(round(360.0 / split_az)))          # 扇区总数
        sec = np.minimum((az / split_az).astype(np.int64), nsec - 1)   # 每个点的扇区号
        pos = cid > 0
        if pos.any():
            # 用 100 进制编码 (簇号, 扇区) 去重，统计每个簇横跨了几个扇区
            nsec_of = np.zeros(int(cid.max()) + 1, np.int64)
            np.add.at(nsec_of, np.unique(cid[pos] * 100 + sec[pos]) // 100, 1)
            # 只切「点数 ≥ split_min 且横跨 ≥ 2 个扇区」的巨簇，小目标不拆
            big = np.bincount(cid[pos], minlength=len(nsec_of)) >= split_min
            cut_pts = pos & (nsec_of >= 2)[cid] & big[cid]
            if cut_pts.any():
                cid = cid.copy()
                # 重新编号：簇号*100 + 扇区 + 1000000，与原簇号错开避免冲突
                cid[cut_pts] = cid[cut_pts] * 100 + sec[cut_pts] + 1000000

    # 收集非零簇号，压缩成 0..K-1 后写回原始点索引
    uniq = np.unique(cid[cid > 0])
    if len(uniq) == 0:
        return labels, 0
    remap = np.zeros(int(cid.max()) + 1, dtype=np.int64)
    remap[uniq] = np.arange(len(uniq), dtype=np.int64)
    labels[idx] = remap[cid]
    return labels, len(uniq)


def convert(in_csv, out_csv, stats_csv=None, eps_near=EPS_NEAR, eps_far=EPS_FAR,
            r_near=R_NEAR, r_far=R_FAR, min_pts=MIN_PTS, min_size=MIN_SIZE,
            window=WINDOW, dims=DIMS, drop_noise=False, max_points=0, verbose=True,
            mode=MODE, self_mask=SELF_MASK, polar_kw=None):
    """逐窗读 CSV → 聚类 → 写盘，返回统计 dict。

    参数:
        in_csv / out_csv: 输入 15 列点云 CSV / 输出带 instance 的 CSV。
        stats_csv: 逐窗统计 CSV 路径；None 时自动用 <out>_windows.csv。
        eps_near / eps_far / r_near / r_far: DBSCAN 模式的自适应 eps 参数。
        min_pts: 核心点邻居数（两种模式共用）。
        min_size: 小簇剔除阈值（簇内点数）。
        window: 时间窗长度（秒），按 timestamp 相对首点切窗。
        dims: "xyz"/"xy"，仅 DBSCAN 模式使用。
        drop_noise: True 时噪声/小块点不写入输出。
        max_points: > 0 时最多处理这么多点（试跑用）。
        verbose: 是否打印掩膜、进度与汇总。
        mode: "polar" 极坐标栅格 / "dbscan" 原始 DBSCAN。
        self_mask: 船体掩膜 npy 路径（空 = 不使用）。
        polar_kw: 透传给 cluster_polar 的参数字典（仅 polar 模式）。

    返回:
        dict: points / windows / clusters / noise / dropped_small / largest 六项统计。

    关键点:
        边读边切窗，flush() 每窗聚类一次并立即写盘（流式，内存只占一个窗）；
        窗号用 round 而非 floor，避免 6 位小数时间戳的浮点误差把相邻窗合并。
    """
    t_begin = time.time()      # 计时起点（最后打印总耗时）
    smask = None
    # 船体静态掩膜：npy 里是 (nrr, naz) 的 bool 格，文件不存在时打警告并忽略
    if self_mask and os.path.isfile(self_mask):
        smask = np.load(self_mask)
        if verbose:
            print("  船体掩膜: %s  shape=%s  命中格 %d"
                  % (os.path.basename(self_mask), smask.shape, int(smask.sum())))
    elif self_mask and verbose:
        print("  船体掩膜: %s 不存在，忽略" % self_mask, file=sys.stderr)
    # 全局累计统计：总点数/窗数/簇数/噪声点/剔除小块数/已写行数
    n_pts = n_win = n_clusters = n_noise = n_dropped = n_rows = 0
    largest = 0
    rows = []            # 当前窗的原始行（字符串）
    buf_x = []; buf_y = []; buf_z = []; buf_r = []   # 当前窗数值缓冲，聚类时免重复解析

    def flush():
        """把当前窗缓冲的点聚类并写出，然后清空缓冲。

        关键点: 流式处理核心——每窗只保留 rows 与 x/y/z/r 五个缓冲；
        簇号映射 gmap 保证同一窗内簇号从 1 连续递增，噪声/小块写 0。
        """
        nonlocal n_pts, n_win, n_clusters, n_noise, n_dropped, n_rows, largest
        nonlocal rows, buf_x, buf_y, buf_z, buf_r
        if not rows:
            return
        pts = np.column_stack((buf_x, buf_y, buf_z))    # 当前窗点坐标 (N, 3)
        if mode == "polar":
            # polar：极坐标占据栅格聚类（默认，稀疏数据推荐）
            labels, n_c = cluster_polar(pts, min_pts=min_pts, self_mask=smask,
                                        **(polar_kw or {}))
        else:
            # dbscan：按每点距离取自适应 eps，再走经典 DBSCAN
            eps = eps_of(buf_r, eps_near, eps_far, r_near, r_far)
            labels, n_c = dbscan(pts, eps, min_pts, dims)
        # 小块剔除：簇内点数 < min_size 的整簇改判噪声
        labels, n_kept, n_small = drop_small(labels, n_c, min_size)
        # 簇号 → 全局 id（1..K），噪声/小块 → 0
        gmap = {}
        noise_pts = 0
        win_largest = 0
        # 逐点写 instance：簇号映射成窗内从 1 起递增的 id，噪声/小块保持 0
        for k, row in enumerate(rows):
            lab = labels[k]
            if lab < 0:
                inst = 0
                noise_pts += 1
            else:
                gid = gmap.get(lab)
                if gid is None:
                    n_clusters += 1
                    gid = gmap[lab] = n_clusters
                inst = gid
            row[inst_idx] = str(inst)          # 原地改写 instance 列（0 = 噪声/小块）
            if inst or not drop_noise:         # 默认保留噪声行；--drop-noise 时只写有簇号的点
                w.writerow(row)
                n_rows += 1
        sizes = {}                             # 本窗各簇点数（统计用）
        for lab in labels:
            if lab >= 0:
                sizes[lab] = sizes.get(lab, 0) + 1
        win_largest = max(sizes.values()) if sizes else 0
        largest = max(largest, win_largest)
        n_pts += len(rows)
        n_win += 1
        n_noise += noise_pts
        n_dropped += n_small
        if stats_csv:
            # 逐窗统计：窗号 / 该窗末时间 / 点数 / 保留簇 / 剔除小块 / 噪声 / 成簇点 / 最大簇
            sw.writerow([n_win - 1, "%.6f" % t_cur, len(rows), n_kept, n_small,
                         noise_pts, len(rows) - noise_pts, win_largest])
        if verbose and (n_win % 100 == 0):
            # 每 100 窗打印一次进度，便于长序列观察
            el = time.time() - t_begin
            print("  窗 %d：%d 点，累计簇 %d，噪声 %d 点，已用 %.0f s"
                  % (n_win, len(rows), n_clusters, n_noise, el))
        rows = []; buf_x = []; buf_y = []; buf_z = []; buf_r = []   # 清空，准备下一窗

    # 输入用 utf-8-sig：兼容带 BOM 的 CSV
    with open(in_csv, encoding="utf-8-sig", newline="") as fh_in:
        rd = csv.reader(fh_in)
        header = next(rd)
        try:
            # 优先按列名定位各列（15 列标准格式）
            i_t = header.index("timestamp")
            i_r = header.index("range")
            i_x = header.index("x")
            i_y = header.index("y")
            i_z = header.index("z")
            inst_idx = header.index("instance")
        except ValueError:
            # 列名缺失时回退到固定下标（old 15 列布局）
            i_t, i_r, i_x, i_y, i_z, inst_idx = 0, 1, 6, 7, 8, 14
        need = max(i_t, i_r, i_x, i_y, i_z, inst_idx)

        os.makedirs(os.path.dirname(os.path.abspath(out_csv)) or ".", exist_ok=True)
        win = os.path.splitext(out_csv)[0] + "_windows.csv"   # 默认统计文件：<输出名>_windows.csv
        stats_csv = stats_csv or win
        fh_out = open(out_csv, "w", encoding="utf-8-sig", newline="")   # 带 BOM，Excel 打开不乱码
        w = csv.writer(fh_out)
        w.writerow(header)                     # 表头原样透传，15 列结构不变
        fh_stat = open(stats_csv, "w", encoding="utf-8-sig", newline="")
        sw = csv.writer(fh_stat)
        sw.writerow(STAT_FIELDS)

        t0 = None                              # 首点时间戳 = 窗起点
        t_cur = 0.0                            # 当前窗内最后一个时间戳（写统计用）
        cur = None                             # 当前窗号
        bad = 0                                # 坏行计数（列数不足 / 数值解析失败）
        try:
            for line_no, row in enumerate(rd):
                if len(row) <= need:           # 列数不足，坏行直接跳过
                    bad += 1
                    continue
                try:
                    # 逐列转 float：时间戳 / 坐标 / 距离
                    t = float(row[i_t])
                    x = float(row[i_x]); y = float(row[i_y]); z = float(row[i_z])
                    r = float(row[i_r])
                except ValueError:
                    bad += 1
                    continue
                if t0 is None:
                    t0 = t
                # round 而不是 floor：去畸变时间戳只有 6 位小数，
                # floor((t-t0)/w) 会把 m*0.1 的微小误差判成上一窗（相邻窗被合并）
                wid = int(round((t - t0) / window))   # 窗号 = 相对首点时间 / 窗长，四舍五入
                if cur is None:
                    cur = wid
                elif wid != cur:
                    # 跨窗：先把上一窗聚完写出，再切到新窗
                    flush()
                    cur = wid
                t_cur = t
                rows.append(row)               # 缓冲原始行，最后只改 instance 列
                buf_x.append(x); buf_y.append(y); buf_z.append(z); buf_r.append(r)   # 缓冲数值
                if max_points and n_rows + len(rows) >= max_points:
                    # 试跑：达到点数上限提前收尾
                    flush()
                    break
            flush()                            # 收尾：写出最后一窗
        finally:
            fh_out.close()                     # 异常也保证关闭输出文件
            fh_stat.close()
    if verbose:
        el = time.time() - t_begin
        print("聚类完成：%d 个点 / %d 个时间窗（%d 簇，噪声/剔除 %d 点），耗时 %.1f 秒"
              % (n_pts, n_win, n_clusters, n_noise, el))
        print("  最大簇 %d 点，小块剔除 %d 个，坏行 %d" % (largest, n_dropped, bad))
        print("  输出: %s (%.1f MB)" % (out_csv, os.path.getsize(out_csv) / 1024 / 1024))
        print("        %s" % stats_csv)
    return {"points": n_pts, "windows": n_win, "clusters": n_clusters,
            "noise": n_noise, "dropped_small": n_dropped, "largest": largest}


# ================= 合成数据回归测试 =================


def selftest():
    """合成数据回归测试：验证自适应 eps、固定 eps 失效、端到端 CSV 输出。

    返回:
        bool: 全部断言通过为 True，任一失败为 False。

    关键点:
        ① 自适应 eps 应聚出 3 簇并剔除 12 点小块；
        ② 固定 eps=0.2 应把远处稀疏簇打散（反证自适应 eps 的必要性）；
        ③ 合成 CSV 走 convert(mode="dbscan") 后 instance 应为 {0} + 3 个簇号。
        不依赖真实数据，改动聚类逻辑后先跑 --selftest 回归。
    """
    ok = True
    rng = np.random.default_rng(7)          # 固定随机种子，保证结果可复现

    def blob(cx, cy, cz, n, sigma):
        """生成以 (cx, cy, cz) 为中心、水平标准差 sigma 的高斯点团（z 压扁到 0.3σ）。"""
        return np.column_stack([rng.normal(cx, sigma, n), rng.normal(cy, sigma, n),
                                rng.normal(cz, sigma * 0.3, n)])

    near = blob(8.0, 0.0, 0.5, 60, 0.06)      # 近处（~8 m）紧凑
    mid = blob(-20.0, 15.0, 0.6, 80, 0.12)    # 中部（~25 m）
    far = blob(0.0, 45.0, 1.0, 120, 0.60)     # 远处（~45 m）稀疏：固定 0.2 会打散
    small = blob(20.0, 5.0, 0.4, 12, 0.03)    # 小块（12 点：≥minPts 10 但 <min_size 20，应判浪花）
    noise = np.column_stack([rng.uniform(-40, 40, 60), rng.uniform(-10, 55, 60),
                             rng.uniform(-1, 2, 60)])
    pts = np.vstack([near, mid, far, small, noise])   # 4 个合成目标 + 均匀噪声，拼成一"帧"
    n_near, n_mid, n_far, n_small = len(near), len(mid), len(far), len(small)

    # ① 自适应 eps 下：3 个簇 + 小块被剔
    r = np.linalg.norm(pts, axis=1)
    eps = eps_of(r)
    labels, n_c = dbscan(pts, eps, MIN_PTS)
    labels, n_kept, n_small_dropped = drop_small(labels, n_c, MIN_SIZE)
    sizes = sorted(np.bincount(labels[labels >= 0]).tolist(), reverse=True)
    print("  [合成] 自适应 eps：%d 簇（剔除小块 %d 个），簇大小 %s（期望 ~[120,80,60]）"
          % (n_kept, n_small_dropped, sizes))
    if n_kept != 3 or n_small_dropped != 1:
        print("    ✗ 簇数不对"); ok = False
    if sizes and (sizes[0] < 0.85 * n_far or sizes[-1] < 0.85 * n_near):
        print("    ✗ 簇大小明显偏小"); ok = False

    # ② 固定 eps=0.2：远处稀疏簇应被打散（说明自适应是必要的）
    labels2, n_c2 = dbscan(pts, np.full(len(pts), EPS_NEAR), MIN_PTS)
    labels2, n_kept2, _ = drop_small(labels2, n_c2, MIN_SIZE)
    print("  [合成] 固定 eps=0.2：%d 簇（期望 < 3：远簇已散）" % n_kept2)
    if n_kept2 >= n_kept:
        print("    ✗ 固定 eps 没打散远簇，测试无效"); ok = False

    # ③ 端到端：合成 CSV → convert → 读回检查 instance（全部点在同一个窗外）
    tmp = tempfile.mkdtemp(prefix="cluster_st")
    try:
        cin = os.path.join(tmp, "syn_radar.csv")
        ts0 = 1794292807.0
        with open(cin, "w", encoding="utf-8-sig", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["timestamp", "range", "doppler", "azimuth", "elevation",
                         "power", "x", "y", "z", "comp_height", "comp_velocity",
                         "u", "v", "label", "instance"])
            for p in pts:
                wr.writerow(["%.6f" % ts0, "%.4f" % float(np.linalg.norm(p)),
                             "", "0", "0", "100",
                             "%.4f" % p[0], "%.4f" % p[1], "%.4f" % p[2],
                             "", "", "", "", "-1", "0"])
        cout = os.path.join(tmp, "syn_radar_cluster.csv")
        st = convert(cin, cout, verbose=False, mode="dbscan")
        with open(cout, encoding="utf-8-sig", newline="") as fh:
            rr = csv.reader(fh)
            hd = next(rr)
            ids = [int(row[hd.index("instance")]) for row in rr]
        uniq = sorted(set(ids))
        print("  [端到端] 输出 %d 行，窗数 %d，instance 取值 %s"
              % (len(ids), st["windows"], uniq[:8]))
        if st["windows"] != 1:
            print("    ✗ 窗数应为 1（所有点同一时间戳）"); ok = False
        if 0 not in uniq or len([u for u in uniq if u > 0]) != 3:
            print("    ✗ instance 不符合预期（应有 0 和 3 类簇）"); ok = False
    finally:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)

    print("自检%s" % ("全部通过 ✅" if ok else "未通过 ❌"))
    return ok


def _resolve_out(path, in_csv):
    """把 -o / DEFAULT_OUTPUT 解析成最终输出 CSV 路径。

    参数:
        path: 用户给的输出路径，可为 CSV 文件、目录（含以 / 或 \\ 结尾的目录）、空串。
        in_csv: 输入 CSV 路径，用于推导 <名>_cluster.csv。

    返回:
        str: 最终输出 CSV 路径；path 为空时与输入同目录。
    """
    stem = os.path.splitext(os.path.basename(in_csv))[0]
    if not path:
        return os.path.join(os.path.dirname(os.path.abspath(in_csv)), stem + "_cluster.csv")
    if os.path.isdir(path) or path.endswith(("\\", "/")):
        return os.path.join(path, stem + "_cluster.csv")
    return path


def main(argv=None):
    """命令行入口：解析参数 → 校验输入 → 调用 convert → 返回退出码。

    参数:
        argv: 参数列表；None 时由 argparse 取 sys.argv[1:]（便于测试注入）。

    返回:
        int: 0 成功；1 聚类异常或自检失败；2 输入缺失 / 文件不存在。

    关键点:
        参数优先级：命令行 > 文件顶部 DEFAULT_INPUT / DEFAULT_OUTPUT > 默认值；
        polar 模式把 --polar-* 收进 polar_kw 透传给 cluster_polar。
    """
    ap = argparse.ArgumentParser(description="点云 DBSCAN 聚类（KD-Tree + eps 随距离自适应）")   # 默认值取自文件顶部常量
    ap.add_argument("--selftest", action="store_true", help="跑合成数据回归测试后退出")
    ap.add_argument("-i", "--input", default=None, help="输入点云 CSV（15 列）")
    ap.add_argument("-o", "--output", default=None, help="输出 CSV 或目录")
    ap.add_argument("--eps-near", type=float, default=EPS_NEAR, help="近处 eps，默认 %.2f m" % EPS_NEAR)
    ap.add_argument("--eps-far", type=float, default=EPS_FAR, help="远处 eps，默认 %.2f m" % EPS_FAR)
    ap.add_argument("--r-near", type=float, default=R_NEAR, help="eps 起涨距离，默认 %.0f m" % R_NEAR)
    ap.add_argument("--r-far", type=float, default=R_FAR, help="eps 到顶距离，默认 %.0f m" % R_FAR)
    ap.add_argument("--min-pts", type=int, default=MIN_PTS, help="DBSCAN minPts，默认 %d" % MIN_PTS)
    ap.add_argument("--min-size", type=int, default=MIN_SIZE,
                    help="簇内点数 < 它判为浪花剔除，默认 %d" % MIN_SIZE)
    ap.add_argument("--window", type=float, default=WINDOW, help="时间窗，默认 %.1f s" % WINDOW)
    ap.add_argument("--dims", choices=("xyz", "xy"), default=DIMS, help="聚类维度，默认 %s" % DIMS)
    ap.add_argument("--drop-noise", action="store_true",
                    help="噪声/小块点不写入输出（默认保留并置 instance=0）")
    ap.add_argument("--mode", choices=("polar", "dbscan"), default=MODE,
                    help="聚类方式，默认 %s" % MODE)
    ap.add_argument("--polar-da", type=float, default=POLAR_DA, help="方位分辨率(度)，默认 %.1f" % POLAR_DA)
    ap.add_argument("--polar-dr", type=float, default=POLAR_DR, help="距离分辨率(m)，默认 %.1f" % POLAR_DR)
    ap.add_argument("--polar-k", type=int, default=POLAR_K, help="膨胀核边长，默认 %d" % POLAR_K)
    ap.add_argument("--polar-rmin", type=float, default=POLAR_RMIN, help="近端半径，默认 %.1f m" % POLAR_RMIN)
    ap.add_argument("--polar-rmax", type=float, default=POLAR_RMAX, help="远端半径，默认 %.1f m" % POLAR_RMAX)
    ap.add_argument("--polar-zmin", type=float, default=POLAR_ZMIN, help="水面切除高度，默认 %.2f m" % POLAR_ZMIN)
    ap.add_argument("--polar-rfar", type=float, default=POLAR_RFAR, help="远场起点，默认 %.0f m" % POLAR_RFAR)
    ap.add_argument("--polar-kfar", type=int, default=POLAR_KFAR, help="远场膨胀核，默认 %d" % POLAR_KFAR)
    ap.add_argument("--polar-split-az", type=float, default=POLAR_SPLIT_AZ,
                    help="巨簇方位切分角度，默认 %.0f°" % POLAR_SPLIT_AZ)
    ap.add_argument("--polar-split-min", type=int, default=POLAR_SPLIT_MIN,
                    help="超过该点数的簇才切分，默认 %d" % POLAR_SPLIT_MIN)
    ap.add_argument("--self-mask", default=SELF_MASK,
                    help="船体静态掩膜 npy（默认 %s）" % (SELF_MASK or "不使用"))
    ap.add_argument("--max-points", type=int, default=0, help="最多处理多少点（试跑用）")
    args = ap.parse_args(argv)                 # 解析命令行（--help 由 argparse 处理）

    if args.selftest:                          # --selftest：只跑回归测试后退出
        return 0 if selftest() else 1

    in_csv = args.input or DEFAULT_INPUT       # 输入优先级：命令行 -i > DEFAULT_INPUT
    if not in_csv:
        print("没有输入：请在 -i 或文件顶部 DEFAULT_INPUT 指定点云 CSV", file=sys.stderr)
        return 2
    if not os.path.isfile(in_csv):
        print("找不到输入: %s" % in_csv, file=sys.stderr)
        return 2
    out_csv = _resolve_out(args.output or DEFAULT_OUTPUT, in_csv)   # 输出：-o > DEFAULT_OUTPUT

    print("输入雷达:", in_csv)
    if args.mode == "polar":
        print("参数    : 极坐标栅格 %.1f°×%.1f m，r∈[%.1f,%.1f]，膨胀 %d×%d，minPts=%d，小块<%d 剔除，"
              "z>%.2f m，远场>%.0f m 用 %d×%d，巨簇>%.0f°切分，窗=%.2f s"
              % (args.polar_da, args.polar_dr, args.polar_rmin, args.polar_rmax,
                 args.polar_k, args.polar_k, args.min_pts, args.min_size,
                 args.polar_zmin, args.polar_rfar, args.polar_kfar, args.polar_kfar,
                 args.polar_split_az, args.window))
        # polar 参数打包成 dict，透传给 cluster_polar（避免一长串关键字）
        polar_kw = dict(r_min=args.polar_rmin, r_max=args.polar_rmax,
                        da=args.polar_da, dr=args.polar_dr, k=args.polar_k,
                        z_min=args.polar_zmin, r_far=args.polar_rfar,
                        k_far=args.polar_kfar, split_az=args.polar_split_az,
                        split_min=args.polar_split_min)
    else:
        polar_kw = None
        print("参数    : DBSCAN eps=%.2f→%.2f m（%.0f→%.0f m），minPts=%d，小块<%d 剔除，"
              "窗=%.2f s，%s"
              % (args.eps_near, args.eps_far, args.r_near, args.r_far,
                 args.min_pts, args.min_size, args.window, args.dims))
    try:
        # 统一异常出口：失败只打印原因并返回 1，不把栈抛给调用方
        convert(in_csv, out_csv, eps_near=args.eps_near, eps_far=args.eps_far,
                r_near=args.r_near, r_far=args.r_far, min_pts=args.min_pts,
                min_size=args.min_size, window=args.window, dims=args.dims,
                drop_noise=args.drop_noise, max_points=args.max_points,
                mode=args.mode, self_mask=args.self_mask, polar_kw=polar_kw)
    except Exception as exc:
        print("聚类失败: %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())