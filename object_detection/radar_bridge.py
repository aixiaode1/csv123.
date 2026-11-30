# -*- coding: utf-8 -*-
"""雷达桥梁检测（第四层：桥判别）—— Livox Mid-360L 点云 CSV → 每帧桥候选表

====================== 在四层过滤里的位置 ======================
前三层是点级背景过滤，本文件只做第四层簇级判桥：

    L0 规格门限 / L1 水面高度 / L2 分层   →  radar_filter/background_filter.py
    L3 簇特征 + 阈值判桥（本文件）        →  object_detection/radar_bridge.py

分工为什么这么切：
    background_filter.py 是纯函数库（不读文件、不写文件），回答“哪些点还留着”，
    并按点记账（label 0~4）以便回查“背景是怎么被删的”；
    本文件回答“留下的点里哪一坨是桥”，它读 CSV、逐帧调库、写候选表。
    一句话：前三层决定有没有点，第四层决定这坨点像不像桥。

====================== 输入 ======================
- 点云 CSV：默认 background_filter.INPUT_CSV（deskew/data/6666_radar_deskew.csv），
  一行一个点，只读 timestamp, x, y, z 四列。
  timestamp 单位秒，按 0.1 s 切帧（iter_frames）；x/y/z 单位米，z 是绝对高度，
  水面在 WATER_Z 附近（6666 实测 0 m，w18 吃水线实测 -1.22 m）。
- 规模：实测一帧几千到几万点；w18 全片 3050 帧约 3~5 分钟。

====================== 输出 ======================
① 候选表 CSV（默认 object_detection/data/6666_bridge_candidates.csv，utf-8-sig）
   一行一个候选，同一帧可以有多个；24 列固定顺序（见 main() 末尾的 cols）：
       frame/time_s     帧号 / 相对首帧的秒数
       score            桥得分，0 = 没过硬条件，越大越像桥
       n                簇内点数
       r/cx/cy          质心：斜距 / x / y（米）
       span/width       沿主轴长度 / 垂直主轴宽度（米，PCA 极差）
       thick            z 的 p90-p10（米）——越薄越像桥面
       h_free           最低点离水面多高（米）
       linearity        线性度 λmax/Σλ（0~1）
       void_below       脚下有回波的栅格占比（0~1，越低越悬空）
       open_frac/run    洞口率 / 最长连续洞口段数（只有 slab 模式算）
       med_gap/nseg     净空中位数（米）/ 分段数
       zmin/zmax/z0     最低点 / 最高点 / 薄板层底（cluster 模式 z0 为空）
       water_z/n_ring   本帧水面高度 / 吃水线环内点数（-1 = 用固定值）
       cid              簇 id（cluster 来自聚类，slab 固定 -1）
       along/offset     沿桥轴坐标 / 法向偏移（米，给了走廊才有）
② 点级 CSV（可选，POINT_CSV 或 --export-points 给了才写）
   一行一个点：timestamp,x,y,z,label；label 0=保留 1=桥面 2=水面层 3=规格外 4=水面以下
③ 终端自检报告（verdict）：检出率 / 距离与跨度稳定性 / 法向偏移 / 结论

====================== 特征很多，判桥只认这几个 ======================
候选 dict 里有 13 个量（n,h_free,span,width,thick,linearity,void_below,r,cx,cy,zmin,zmax,cid），
候选表 24 列，但真正参与硬判的只有 5~7 个：
    必用   span            卡桥的长度：桥是 30 m 量级的长条，码头前沿/靠泊构筑物只有几米
    必用   thick           卡桥面厚度：水平板的 p90-p10，实测 1.75 m（w18 整簇）/0.49 m（6666 薄层）
    必用   linearity       卡形状：桥是一条线（实测 0.999），岸壁/树丛是面或团
    slab 用 width          卡横向宽度：岸和树的纵深几十米，而实测桥宽只有 2.1 m
    cluster 用 void_below  卡“脚下空”：桥下是水（少回波），码头前沿脚下就是地（多回波）
    slab 用 open_frac/run  卡桥洞：桥面底下必须有连续 6 m 以上的净空
不参与判定的量：
    r / cx / cy      只用于走廊约束与自检统计；
    h_free           明明是“悬空”却不进硬判——L2 已按 water_z+FREE_H 切过，它必然 ≥FREE_H，
                     再判一次没有区分度（详见 score() 的 docstring）；
    n / zmin / zmax  只用于截 footprint、打印和点级掩膜；
    cid / z0         纯记账字段（这块是哪个簇、切在哪一层）。
别把它和 object_detection/cluster_features.py 的 31 维 FEATS 表混在一起：
那张表（cluster_id..label 共 31 列，含 l1/l2/l3、planarity、scattering、nx/ny/nz、power_*）
是给人工标注和离线分析用的，本链路一个都没用——判桥只认上面那几个物理量。

====================== 两种 mode 的区别 ======================
--mode slab（默认；贴岸的桥用这套，如 6666）
    不要求“和谁连通”：把悬空点按 z 每 0.5 m 切一层（步进 0.25 m），层内粗栅格聚类，
    只挑“同一高度层里长、窄、薄、线性、脚下空”的那块，再跨层合并。
    优点：桥台连在堤岸上也能切开（连通性聚类会把岸+桥+对岸连成 2000~4000 点巨簇）。
    代价：同一块桥面会被相邻好几层重复报，必须 dedupe。
--mode cluster（离岸的桥用这套，如 w18）
    对整帧悬空点做极坐标密度聚类（polar_cluster），逐簇算特征再卡阈值。
    优点：一次一块、没有分层重复；远场靠 k_far 膨胀，桥身在 30 m 外也不会碎。
    缺点：桥一旦和岸连住就整块粘连，只能靠走廊 + 洞口判据救。
--mode both 两套都跑：结果混在同一张表里，靠 z0（slab 有值）/cid（cluster 有值）区分。

====================== 用法 ======================
    python object_detection/radar_bridge.py --max-frames 60
    python object_detection/radar_bridge.py --debug-frames 0,1,2,3 --top 8

    # 6666：桥贴岸 + 水面在 z=0 且近场 4~7 m 环内没有点 → 必须手填水面 + 走廊
    python object_detection/radar_bridge.py --water-z 0 --axis "-7,26,26,10" --axis-width 6
    # w18：桥离岸 + 能吃水线自动推断水面
    python object_detection/radar_bridge.py -i raw_data/LIDAR/20131206-1-w18_points.csv --mode cluster

判别式：长、窄、薄、线性；w18 还能靠“脚下空”，6666 只能靠走廊位置先验。
调参只看文件顶部两个常量区：「自检阈值」和「桥判别阈值」。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

# Windows 控制台默认 GBK，末尾打印 ✅/⚠ 会抛 UnicodeEncodeError；这里改成 UTF-8 + 替换
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from radar_filter.polar_cluster import cluster_polar                      # noqa: E402
from radar_filter.background_filter import (                              # noqa: E402
    INPUT_CSV, POINT_CSV, WATER_Z, WATER_RING, WATER_PROBE_FRAMES,
    ELEV_MIN, ELEV_MAX, R_MIN, R_MAX, FREE_H, LOW_BAND,
    POLAR_DA, POLAR_DR, POLAR_K, POLAR_KFAR, POLAR_RFAR,
    POLAR_SPLIT_AZ, POLAR_SPLIT_MIN, MIN_CLUSTER,
    LAB_BRIDGE, LAB_NAME,
    gate, gate_mask, split_layers, label_points, iter_frames,
    water_height, probe_water, resolve_water,
)


def _path(p):
    """相对路径一律按项目根解析，不依赖 PyCharm 的运行目录（cwd）。

    入参 p：相对或绝对路径（str）。
    返回：规范化后的 str 路径。
    为什么：文件顶部的路径常量都写成相对形式（可移植），但相对路径的基准是 cwd，
    PyCharm 里 cwd 常是项目根、双击脚本时又是 script 目录，只有统一按 _ROOT 解析才两边一致。
    """
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(_ROOT, p))


# ================= 输入 / 输出（改这里） =================
# 候选表：一行一个候选（同一帧多个候选就多行），列顺序由 main() 末尾的 cols 固定。
# 这里只是 6666 的习惯用法，换数据时用 -o 覆盖即可，别改这行。
OUTPUT_CSV = _path("object_detection/data/6666_bridge_candidates.csv")  # 候选表输出（相对项目根解析）

# 走廊约束：桥轴两端 x1,y1,x2,y2；空字符串 = 不约束。
# 站点固定时填一次，之后逐帧只做验证；贴岸的桥（6666）必须填，否则会被码头前沿干扰。
# 走廊是“便宜的强先验”：纯几何分不开桥面和码头前沿（都是 z 1.5~3 m 的长条水平薄板），
# 位置是唯一便宜可靠的那份额外信息。轴长 36.7 m（勾股），offset 就是离桥中心线多远。
BRIDGE_AXIS = "-7,26,26,10"  # 桥轴两端 x1,y1,x2,y2（米）；实测 6666 轴长 36.7 m，along ∈ [0, 36.7]
AXIS_WIDTH = 6.0  # 走廊半宽（米）；实测最佳候选 |法向偏移| 中位 2.99 m，6 m 约留一倍余量

# ================= 自检阈值（判断"是否真的识别到了"）=================
# 这一区只影响 verdict() 的判断（打印 ✅/⚠），不影响候选表内容——改它不会改变检出结果。
# 别拿层高 z0 的 σ 当指标：桥面本身厚 1.5 m，薄板按 0.25 m 步进切片，
# 不同帧切到不同层（1.5/1.75/2.0/2.5）是正常的，σ 会被量化放大到 0.7。
# 也别拿质心当指标：桥是 30 m 长条，每帧切到的区段不同，质心会沿轴滑动。
# 真正稳定的是【距离】和【相对桥轴的法向偏移】——换了目标这两个量才会变。
CHK_RATE = 0.80      # 检出率下限（有候选的帧 / 总帧数）；实测 6666 为 61/61 帧 = 100%
CHK_R_STD = 2.00     # 距离标准差上限（米）；桥是静止的，实测逐帧 σ≈0.42 m，2 m 已是宽松线
CHK_SPAN_STD = 6.00  # 跨度标准差上限（米）；实测 σ≈3.5 m（长条每帧切到的区段不同，属正常）
CHK_OFF_MED = 3.00   # |法向偏移| 中位数上限（米）。用中位不用 p90：
                     # 走廊本身给了 ±6 m 的宽容，p90 会被"切到桥面不同区段"撑大，
                     # 这不是漂移，只是长条目标每帧覆盖范围不同。实测中位 2.99 m，几乎贴线

# ================= 桥判别阈值 =================
# 下面几个是 cluster 模式的判别门槛（score() 用）；slab 模式另有一套 SLAB_*，见下一区。
# 顺序就是桥的物理特征：多长、多厚、多直、脚下多空。
MIN_H_FREE = 1.5       # 悬空高度下限（米，相对水面）；只用于打印/说明，真正的悬空门限是 L2 的 FREE_H
MIN_SPAN = 15.0        # 主轴长度下限（米）；实测桥 span 26~32 m，码头前沿/靠泊构筑物只有几米
MAX_THICK = 5.0        # 厚度上限（米，z 的 p90-p10）；实测 1.75 m（w18 整簇）、0.49 m（6666 薄层）
MIN_LINEARITY = 0.60   # 线性度下限；实测桥 0.999，0.60 只用来挡散块
MAX_VOID_BELOW = 0.30  # 脚下有回波的栅格占比上限（越低越像桥）；实测 w18 0.25（p90 0.287），是唯一贴着阈值的条件
VOID_GRID = 1.0        # 算 void_below 的栅格边长（米）；1 m 时 30 m 桥面约 30×2 格，够统计又不至于太碎

# ================= 薄板扫描（贴岸的桥用这套）=================
# 这一套不依赖连通性：按 z 切片 → 层内粗栅格聚类 → 单层几何 → 跨层合并。
# 为什么阈值和上面那套不一样：单层只有 0.5 m 高、点少，几何量更抖，所以线性度放松；
# 但 span/width 要卡得更死——这一套的主要敌人是“岸”，而岸又长又宽。
SLAB_DZ = 0.5            # 薄层厚度（米）；桥面 1.5 m 厚，0.5 m 一定切得进桥面内部（实测 thick 0.49 m）
SLAB_STEP = 0.25         # 层间步进（米）；取层厚的一半，避免桥面正好卡在两层交界、两层各拿半截
SLAB_MIN_SPAN = 12.0     # 沿主轴的净跨下限（米）；实测 26~32 m，桥被遮挡只剩半截时也 >12 m
SLAB_MAX_WIDTH = 12.0    # 垂直主轴宽度上限——岸和树纵深几十米，靠这条挡掉；实测桥宽 2.1 m
SLAB_MAX_THICK = 1.5     # 薄板总厚上限（米）；单层只有 0.5 m 高，1.5 m 给倾斜/跨层留余量
SLAB_MIN_LIN = 0.55      # 线性度下限（0~1）；比 cluster 的 0.60 松，因为薄层点少、PCA 更抖
SLAB_MAX_VOID = 0.35     # 脚下回波占比上限；实测 6666 为 0.51（超阈值），所以给了走廊时必须走 use_void=False
SLAB_DA = 1.0            # 薄层内聚类：方位栅格（薄层里点稀，栅格必须放粗）；沿用整帧 0.4° 几乎每点一块
SLAB_DR = 1.0            # 薄层内聚类：距离栅格（米）；栅格必须放粗，理由同上
SLAB_K = 3               # 薄层内膨胀核（k=1 时每个点自成一块，全被 min_pts 滤掉）；薄层实测 k=3 才能把桥面连成一条
SLAB_MIN_PTS = 8         # 薄层内最小簇点数（个）；一层只有 0.5 m 高，点数比整帧少一个量级
SLAB_MERGE_XY = 15.0     # 相邻层同一桥面的合并半径（米）；太小会把一座 30 m 桥报成两条
SLAB_MERGE_Z = 2.0       # 同上，高度方向（米）；桥面 1.5 m 厚，相邻层中心差 <2 m

# ================= 洞口判据（桥洞）=================
# 洞口判据回答的是“这段桥面底下是不是通的”，是 slab 模式里最抗“贴岸”的一条，
# 但也是最贵的一条（每段都要在整帧点里找正下方回波），所以只对几何已过关的候选算。
# 沿候选轴线每 OPEN_SEG 米切一段，量"板底到正下方最高回波"的高度差：
#   ≥ OPEN_GAP → 这一段是洞口
# 桥必须有【连续】的洞口（一个桥洞至少 5~10 m），零散空段不算。
# 贴地的码头前沿/护轮槛净空只有 0.2~0.3 m，会被这一条直接判死。
OPEN_SEG = 1.5           # 分段长度（米）；30 m 桥面约 20 段
OPEN_GAP = 1.0           # 净空达到多少算"这一段是洞口"（米）；0.2~0.3 m 的贴地构筑物过不了
OPEN_BAND = 1.5          # 剖面横向带宽在候选自身宽度之外附加多少（米）；斜切时补上桥面边缘漏掉的桥下点
OPEN_MIN_FRAC = 0.35     # 洞口率下限（0~1）；30 m 桥面里至少 1/3 长度下面是空的
OPEN_MIN_RUN = 4         # 连续洞口段数下限（×OPEN_SEG = 6 m）；4 段 = 6 m 连续净空，零散空段不算


def imwrite_unicode(path, img):
    """把 numpy 图像编码后落盘，绕开 cv2 在中文/特殊字符路径下写图静默失败的问题。

    入参 path：输出 png 路径（可含中文、长破折号等非 ASCII 字符）。
    入参 img ：BGR ndarray。
    返回：None；编码失败抛 IOError。
    为什么：cv2.imwrite 走 C++ 的 fopen，在 Windows 非 ASCII 路径上会返回 False 但不抛异常
    （表现为“没报错但没文件”）；这里改成 imencode 到内存 + ndarray.tofile，
    走 Python 自己的文件句柄，中文路径就正常了。
    备注：本文件不画图，当前没有调用点，保留给调试叠图用。
    """
    import cv2
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise IOError(path)
    buf.tofile(path)




def slab_point_mask(r, high):
    """把候选的“薄板”还原成一串点，用于点级标注（桥面那几个点到底是哪些）。

    入参 r   ：一个候选 dict，至少要有 zmin/zmax/cx/cy/span。
    入参 high：本帧悬空点 (N,3)，即 split_layers 返回的 high。
    返回：长度 = len(high) 的 bool 掩膜，True = 判为桥面点；点太少时返回全 False。

    做法：先用“高度贴 zmin、XY 落在候选 span 方框内”的点重算主轴，再按矩形带取点。
    为什么用矩形不用圆：桥是长条，用圆会把旁边的岸、船一起圈进 label=1（桥面）。
    """
    # 第一步：先在“贴着候选底面、XY 落在 span 方框内”的点上，粗略圈出这块桥面。
    m0 = ((np.abs(high[:, 2] - r["zmin"]) < 0.6)
          & (np.abs(high[:, 0] - r["cx"]) < r["span"])
          & (np.abs(high[:, 1] - r["cy"]) < r["span"]))
    q = high[m0]
    if len(q) < 4:
        return np.zeros(len(high), bool)
    c = q[:, :2].mean(0)
    # 第二步：用这批点重算主轴 U（长边）和法向 P（短边），比直接用候选质心稳。
    w, v = np.linalg.eigh(np.cov((q[:, :2] - c).T))
    U, P = v[:, -1], v[:, 0]
    a = (high[:, :2] - c) @ U
    b = (high[:, :2] - c) @ P
    aq = (q[:, :2] - c) @ U
    bq = (q[:, :2] - c) @ P
    # 第三步：法向半宽取这批点的实际极差（至少 0.5 m），再整体外扩 0.3 m 补边缘。
    half_b = max(float(np.ptp(bq)) / 2.0, 0.5)
    # 第四步：把整个悬空层投到这条轴上，矩形带内 + 高度带内的点判为桥面。
    return ((a >= aq.min() - 0.3) & (a <= aq.max() + 0.3)
            & (np.abs(b) <= half_b + 0.3)
            & (high[:, 2] >= r["zmin"] - 0.3) & (high[:, 2] <= r["zmax"] + 0.3))


def void_of(q, low_pts):
    """脚下空洞率：q 的 XY 投影栅格中，没有“近水面”回波的比例。1.0=脚下全空。

    入参 q      ：候选簇的点 (M,3)。
    入参 low_pts：本帧水面附近的点（split_layers 的 low），可能为 None 或空。
    返回：float ∈ [0,1]，越低说明脚下东西越多（越不像桥）。

    量化方式：XY 按 VOID_GRID（1 m）落格，用“候选占的格子”减去“低层点占的格子”。
    为什么用栅格而不是数点：点密度随距离变化很大，同一块水面在 5 m 和 30 m 处点数差一个量级，
    数点会得到“远处更空”的假象；落格之后只问“这格里有没有回波”，与密度无关。
    为什么和 low 比而不是和“水面 z”比：水面是镜面反射、几乎不回波，
    所以“脚下有没有东西”只能看水面那一层有没有零散回波。
    """
    # 候选点按 VOID_GRID 落格（向下取整 → 每格边长 1 m），得到“桥面占了哪些格子”。
    gx = np.floor(q[:, 0] / VOID_GRID).astype(np.int64)
    gy = np.floor(q[:, 1] / VOID_GRID).astype(np.int64)
    cells = set(zip(gx.tolist(), gy.tolist()))
    # 没有低层点（或候选为空）时直接算“脚下全空”：水面不回波是常态，不是异常。
    if low_pts is None or not len(low_pts) or not cells:
        return 1.0
    # 低层点同样落格；两者的交集 = “桥面底下有东西”的格子，差集占比就是空洞率。
    lx = np.floor(low_pts[:, 0] / VOID_GRID).astype(np.int64)
    ly = np.floor(low_pts[:, 1] / VOID_GRID).astype(np.int64)
    low_cells = set(zip(lx.tolist(), ly.tolist()))
    return 1.0 - len(cells & low_cells) / len(cells)


def pca_geom(q):
    """对候选的 XY 做 PCA，返回 (沿主轴长度, 垂直主轴宽度, 线性度)。

    入参 q：候选簇的点 (M,3)，只用前两维。
    返回 (span, width, lin)：单位米 / 米 / 无量纲 0~1。

    线性度 = λmax / Σλ：一条理想直线 ≈ 1.0，一块方板 ≈ 0.5，一团散点更低。
    实测桥候选 span 26~32 m、linearity 0.999，所以这两条几乎不会误伤真桥。
    """
    # 先平移到质心，再对 2×2 协方差做特征分解（eigh：特征值升序、特征向量按列给出）。
    X = q[:, :2] - q[:, :2].mean(0)
    w, v = np.linalg.eigh(np.cov(X.T))               # 升序
    # v[:, -1] = 方差最大方向（主轴），v[:, 0] = 法向；把点投上去就得到沿轴/法向坐标。
    a = X @ v[:, -1]
    b = X @ v[:, 0]
    # span/width 用极差 ptp：桥的“长度”就是两端点间距离，跟中间点疏密无关。
    span = float(np.ptp(a))
    width = float(np.ptp(b))
    # 线性度 = 最大特征值占总方差的比例；一条直线 ≈1，一块方板 ≈0.5。
    lin = float(w[-1] / max(w.sum(), 1e-9))
    return span, width, lin


def cluster_features(P, labels, water_z, low_pts):
    """逐个簇算判别特征。low_pts 是本帧水面附近的点，用来算脚下空洞率。

    入参 P       ：本帧悬空点 (N,3)（split_layers 返回的 high）。
    入参 labels  ：与 P 等长的簇标签，-1 = 噪声（cluster_polar 的产物）。
    入参 water_z ：本帧水面高度（米），h_free 以它为基准。
    入参 low_pts ：水面层点 (K,3)，透传给 void_of。
    返回：list[dict]，每个 dict 是一行候选的特征（不含 score/frame，由 main() 补）。

    为什么 < MIN_CLUSTER 直接丢：十几个点连一小块桥面板都铺不满，
    算出来的 span/thick 全是噪声，留着只会污染后面的排序。
    为什么 ≥4 点才算 PCA：两点定一条线、三点定一个面，协方差退化，
    eigh 出来的方向没有物理意义（cluster_features.py 里的 PCA_MIN_POINTS 也是 4）。
    """
    # 逐簇循环；labels 里的 -1 是噪声（cluster_polar 已按 min_pts 滤过，这里再兜一次）。
    rows = []
    for c in np.unique(labels):
        if c < 0:
            continue
        q = P[labels == c]
        # 点太少连一块板都铺不满：span/thick 全是噪声，直接丢，别写进候选表。
        if len(q) < MIN_CLUSTER:
            continue
        # 先给几何量一组退化默认值（点数 <4 时 PCA 不可靠，下面 if 不会覆盖它们）。
        z = q[:, 2]
        h_free = float(z.min() - water_z)
        span, width, lin, thick = 0.0, 0.0, 0.0, float(np.ptp(z))
        # r 是质心斜距（米）；只用于走廊/自检统计，不参与判桥。
        rng = float(np.hypot(q[:, 0].mean(), q[:, 1].mean()))
        # 点数够才算 PCA 和稳健厚度；thick 用 p90-p10 而非 ptp，抗桥面两端的零星点。
        if len(q) >= 4:
            span, width, lin = pca_geom(q)
            thick = float(np.percentile(z, 90) - np.percentile(z, 10))

        # 一行候选 = 13 个特征；score/frame/位置簿记由 main() 统一补，两种模式字段才能对齐。
        rows.append(dict(n=len(q), h_free=h_free, span=span, width=width,
                         thick=thick, linearity=lin, void_below=void_of(q, low_pts),
                         r=rng, cx=float(q[:, 0].mean()), cy=float(q[:, 1].mean()),
                         zmin=float(z.min()), zmax=float(z.max()), cid=int(c)))
    return rows


def slab_scan(high, low_pts, water_z):
    """水平薄板扫描 —— 专治“桥连在岸上”的场景（如 6666）。

    入参 high   ：本帧悬空点 (N,3)（水面以上 FREE_H 的点）。
    入参 low_pts：水面层点 (K,3)，用于算 void_below。
    入参 water_z：本帧水面高度（米），h_free 以它为基准。
    返回：list[dict]，每层每簇一行；同一块桥面会被相邻多层重复报，去重由调用方做。

    为什么不能只靠连通性聚类：6666 的桥台接堤岸，密度聚类从岸连到桥再到对岸，
    无论怎么调网格都是一块 2000~4000 点的巨簇。

    薄板换了个自由度：不要求“和谁连通”，只要求“同一高度层里长、窄、薄、脚下空”。
    岸和树在垂直主轴的宽度上会超出 SLAB_MAX_WIDTH（陆地纵深几十米），桥面不会。

    为什么层厚 0.5 m、步进 0.25 m：桥面实测厚 1.5 m，0.5 m 的层一定切得进桥面内部；
    步进取层厚的一半，是为了避免桥面正好落在两层交界、两层各只拿到半截。
    """
    rows = []
    if len(high) < MIN_CLUSTER:
        return rows
    # 先看这一帧悬空点的高度范围，从这里开始按 SLAB_DZ 切片、按 SLAB_STEP 滑动。
    zs = high[:, 2]
    z_lo, z_hi = float(zs.min()), float(zs.max())
    z0 = z_lo
    # 自下而上逐层扫描；每层独立聚类、独立算几何，层与层之间不共享任何信息。
    while z0 < z_hi:
        # 取 [z0, z0+SLAB_DZ) 这一层：左闭右开，相邻层不会重复计入同一批点。
        m = (zs >= z0) & (zs < z0 + SLAB_DZ)
        # 层内点太少就不必聚类了（后面 SLAB_MIN_PTS 还会卡，这里先省一次计算）。
        if m.sum() >= MIN_CLUSTER:
            band = high[m]
            # 层内聚类：栅格比整帧粗（1.0°/1.0 m）、膨胀核 k=3，
            # 因为薄层里点稀，栅格一细就每点自成一块、全被 min_pts 滤掉。
            # 不做方位切分（split_az=0、split_min=1e9）：一层里不会出现“巨簇”问题。
            labels, _ = cluster_polar(band, r_min=R_MIN, r_max=R_MAX, da=SLAB_DA,
                                      dr=SLAB_DR, k=SLAB_K, min_pts=SLAB_MIN_PTS,
                                      z_min=-1e9, r_far=POLAR_RFAR, k_far=SLAB_K + 1,
                                      split_az=0, split_min=10 ** 9)
            # 每个簇单独算几何：这一层里“长、窄、薄”的那块，就是桥面的一段。
            for c in np.unique(labels):
                if c < 0:
                    continue
                q = band[labels == c]
                if len(q) < SLAB_MIN_PTS:
                    continue
                # 注意 thick 用的是本层点的 ptp（≈SLAB_DZ），不是整座桥的厚度。
                span, width, lin = pca_geom(q)
                z = q[:, 2]
                # z0 记下这一层切在哪（dedupe 靠它区分“同一块桥面的不同层”），cid 固定 -1。
                rows.append(dict(n=len(q), h_free=float(z.min() - water_z),
                                 span=span, width=width, thick=float(np.ptp(z)),
                                 linearity=lin, void_below=void_of(q, low_pts),
                                 r=float(np.hypot(q[:, 0].mean(), q[:, 1].mean())),
                                 cx=float(q[:, 0].mean()), cy=float(q[:, 1].mean()),
                                 zmin=float(z.min()), zmax=float(z.max()),
                                 z0=round(z0, 2), cid=-1))
        # 步进 0.25 m（层厚的一半）：让桥面总有一层切在中间，不会永久卡在两层交界。
        z0 += SLAB_STEP
    return rows


def score_slab(r, use_void=True):
    """薄板得分：长、窄、薄、线性，四到五条硬条件。

    入参 r        ：slab_scan 产出的一行候选 dict。
    入参 use_void ：是否把“脚下空”也算进硬条件（默认 True）。
    返回：float ≥0；0 = 没过硬条件，其余是各项相乘的软得分。

    use_void=False 用于已给走廊的情况：位置先验已经把码头前沿排掉了，
    再要求“脚下空”会把桥面自己筛掉（6666 的水面是有回波的，void 常年 0.4~0.6）。

    实测对齐（6666）：span 32 m（阈值 12）、width 2.1 m（阈值 12）、
    thick 0.49 m（阈值 1.5）、linearity 0.999（阈值 0.55）——四条都是大余量，
    唯一卡得紧的是 void：实测中位 0.506 而 SLAB_MAX_VOID=0.35，
    所以 6666 必须走 use_void=False 这条路。
    """
    # 四条硬条件：长、窄、薄、线性；任何一条不过直接 0 分（不进最终候选）。
    hard = [r["span"] >= SLAB_MIN_SPAN, r["width"] <= SLAB_MAX_WIDTH,
            r["thick"] <= SLAB_MAX_THICK, r["linearity"] >= SLAB_MIN_LIN]
    # 给了走廊时（use_void=False）不加第五条：位置先验已经排掉码头前沿，
    # 再卡脚下空会把桥自己筛掉（实测 6666 void 中位 0.51 > SLAB_MAX_VOID 0.35）。
    if use_void:
        hard.append(r["void_below"] <= SLAB_MAX_VOID)
    if not all(hard):
        return 0.0
    # 软得分 = 跨度(40 m 归一) × 线性度 × 窄度 × 厚度高斯（峰在 0.5 m）。
    # 四项相乘：任何一项差都会把分数拉低，不会只靠某一项冲高。
    import math
    s = (min(r["span"], 40.0) / 40.0) * min(r["linearity"] / 0.9, 1.0) * \
        min(SLAB_MAX_WIDTH / max(r["width"], 1.0), 1.0) * \
        math.exp(-((r["thick"] - 0.5) / 1.0) ** 2)
    # 有 void 时再乘 (1-void)：脚下越空分越高；没给走廊时这一项才是真正的判据。
    if use_void:
        s *= (1.0 - r["void_below"])
    return s


def structure_extent(q, allpts, water_z, margin=1.0):
    """在候选的 XY 足迹内，从上到下把整个结构找出来，返回 (底面高度, 顶面高度)。

    入参 q      ：候选薄层的点 (M,3)，只用它定主轴和足迹。
    入参 allpts ：本帧过门限的全部点（含水面层），从这里捞“整个结构”。
    入参 water_z：水面高度（米），底面不会低于它。
    入参 margin ：足迹外扩量（米，默认 1 m），补桥面边缘的稀疏点。
    返回 (zbot, ztop)：5% / 95% 分位高度（米）。

    为什么必须这么做：桥面本身有 1.5 m 厚。薄板是按 0.5 m 切片找的，
    若直接拿“这一层底下最近的回波”当净空基准，量到的是桥面自己的下半截
    （0.2~0.3 m），桥会被判成贴地。必须先还原整个结构，再用它的底边量净空。

    为什么用 5/95 分位而不是 min/max：边界上总有零星离群点，
    min/max 会被单个坏点拉走，5/95 分位对百点量级的簇更稳。
    """
    # 第一步：用候选薄层自身定主轴 U（长边）和法向 P（短边）——足迹靠它来框。
    X = q[:, :2] - q[:, :2].mean(0)
    if len(q) >= 4:
        w, v = np.linalg.eigh(np.cov(X.T))
        U, P = v[:, -1], v[:, 0]
    else:
        # 点太少时 PCA 不可靠，退化成轴对齐（x 当主轴），保证函数总能返回。
        U, P = np.array([1.0, 0.0]), np.array([0.0, 1.0])
    c = q[:, :2].mean(0)
    # 第二步：把本帧所有点投到候选的 (a,b) 坐标里，取足迹 ±margin 内的点当“整个结构”。
    d = allpts[:, :2] - c
    a, b = d @ U, d @ P
    aq, bq = (q[:, :2] - c) @ U, (q[:, :2] - c) @ P
    # 条件：a ∈ [min-margin, max+margin] 且 |b| ≤ 半宽+margin —— 一个沿桥轴拉长的矩形。
    inb = ((a > aq.min() - margin) & (a < aq.max() + margin)
           & (np.abs(b) < np.ptp(bq) / 2.0 + margin))
    cand = allpts[inb]
    # 第三步：只留水面以上的点——水面以下的属于水里/船体，不是结构。
    cand = cand[cand[:, 2] >= water_z]
    # 足迹内点太少（桥面被遮挡/只有零星点）就退回薄层自身的高度范围。
    if len(cand) < 5:
        return float(q[:, 2].min()), float(q[:, 2].max())
    # 底面 5% 分位、顶面 95% 分位：抗离群，又不像 min/max 那样被一个坏点带走。
    return float(np.percentile(cand[:, 2], 5)), float(np.percentile(cand[:, 2], 95))


def opening_profile(q, allpts, zmin, water_z, U=None):
    """横截面洞口：沿候选轴线分段，量【整个结构底边】到正下方最高回波的净空。

    入参 q      ：候选薄层的点 (M,3)，用来定轴线和横向带宽。
    入参 allpts ：本帧过门限的全部点，用来找“结构底下”和“正下方”的回波。
    入参 zmin   ：候选最低点高度（米）。保留参数——初版按单层底算净空时用它，
                  现在改用 structure_extent 的整个结构底面，本函数内部不再读取它。
    入参 water_z：水面高度（米）；某段完全没有回波时，净空记作 zbot-water_z。
    入参 U      ：可选，已知主轴方向；None 时用候选自身 PCA 现算。
    返回 (洞口率, 最长连续洞口段数, 净空中位数, 段数)。

    「桥洞」= 一段连续的空 —— 桥面下有水，码头前沿下面就是地面。
    所以判据不是“平均很空”，而是“存在连续 OPEN_MIN_RUN 段 ≥OPEN_GAP 的净空”：
    零散空段（栏杆缝、桥面接缝）会被“最长连续段”这条卡掉。
    """
    # 候选质心 c、主轴 U、法向 Nperp：后面所有坐标都在这个局部系里算。
    c = q[:, :2].mean(0)
    if U is None:
        X = q[:, :2] - c
        w, v = np.linalg.eigh(np.cov(X.T))
        U = v[:, -1]
    # 法向 = 主轴逆时针转 90°，用来量“横向偏离桥中心线多远”。
    Nperp = np.array([-U[1], U[0]])
    qs = (q[:, :2] - c) @ U
    qn = (q[:, :2] - c) @ Nperp
    # 沿轴范围 [s0,s1]、横向半宽 = 候选自身半宽 + OPEN_BAND，切出这条剖面走廊。
    s0, s1 = float(qs.min()), float(qs.max())
    half = float(np.ptp(qn)) / 2.0 + OPEN_BAND
    # 分段数：每段 OPEN_SEG 米，至少 2 段（只有 1 段时“最长连续”没有意义）。
    nb = max(2, int(np.ceil((s1 - s0) / OPEN_SEG)))

    # 整个结构的底面，而不是这一薄层的底
    # 关键：不还原整个结构，就会量到桥面自己下半截（0.2~0.3 m），桥被判成贴地。
    zbot, _ = structure_extent(q, allpts, water_z)

    # 只看底面以下的回波（-0.15 m 容差，躲开桥面底边自身的点）。
    below = allpts[allpts[:, 2] < zbot - 0.15]
    if len(below) == 0:
        return 1.0, nb, float(zbot - water_z), nb
    # 把这些“桥下点”也投到局部系：sb 沿轴、nbb 法向、zb 高度。
    db = below[:, :2] - c
    sb, nbb, zb = db @ U, db @ Nperp, below[:, 2]

    # 逐段求净空：这一段里最高的桥下回波离底面多远；
    # 段内一个回波都没有 → 按“到水面”算（最空的情形）。
    op = np.zeros(nb, bool)
    gaps = np.empty(nb)
    step = (s1 - s0) / nb
    for k in range(nb):
        lo = s0 + k * step
        m = (sb >= lo) & (sb < lo + step) & (np.abs(nbb) < half)
        g = zbot - float(zb[m].max()) if m.any() else float(zbot - water_z)
        gaps[k] = g
        op[k] = g >= OPEN_GAP
    # 统计“最长连续洞口段数”：零散空段（栏杆缝、接缝）不算桥洞，必须连续。
    run = best = 0
    for v in op:
        run = run + 1 if v else 0
        best = max(best, run)
    # 返回：洞口率、最长连续段数、净空中位数、总段数。
    return float(op.mean()), int(best), float(np.median(gaps)), nb


def score_opening(r):
    """桥得分（洞口判据）：长、窄、薄、线性 + 有连续洞口。

    入参 r：候选 dict，需要 span/width/thick/linearity 以及 open_frac/run。
    返回：float ≥0；0 = 没过硬条件。
    软得分 = 跨度权重 × 连续洞口长度权重 × 线性度权重 + 0.3 × 洞口率；
    其中 run × OPEN_SEG 是“最长连续洞口有多少米”，除以 20 m 归一——
    20 m 以上的连续净空，对这座桥就已经等于“整个桥洞都通了”。
    """
    # 六条硬条件：长、窄、薄、线性 + 洞口率 + 连续段数——桥必须“底下是通的”。
    hard = [r["span"] >= SLAB_MIN_SPAN, r["width"] <= SLAB_MAX_WIDTH,
            r["thick"] <= SLAB_MAX_THICK, r["linearity"] >= SLAB_MIN_LIN,
            r.get("open_frac", 0.0) >= OPEN_MIN_FRAC,
            r.get("run", 0) >= OPEN_MIN_RUN]
    if not all(hard):
        return 0.0
    # 软得分：跨度 × 连续洞口长度(20 m 归一) × 线性度，再加 0.3×洞口率 作奖励项。
    span_w = min(r["span"], 40.0) / 40.0
    run_w = min(r["run"] * OPEN_SEG / 20.0, 1.0)
    return span_w * run_w * min(r["linearity"] / 0.9, 1.0) + 0.3 * r["open_frac"]


def corridor_filter(rows, ax, width):
    """只保留桥轴走廊内的候选，并记下沿轴/法向坐标。

    入参 rows ：候选 dict 列表（需 cx/cy）。
    入参 ax   ：(A0, U, Nv, ALEN) —— 起点、单位轴向量、单位法向量、轴长。
    入参 width：走廊半宽（米）。
    返回：过滤后的 list；会原地给每个 r 写入 along/offset（米），即使被丢弃也写了。

    为什么沿轴还要 ±3 m 容差：桥端超出标定的两个端点很常见（标的时候随手点的），
    卡死在 [0, ALEN] 会把桥头那一截候选整帧丢掉。
    """
    # 把候选投到桥轴上：along = 沿轴坐标，offset = 法向偏移（都是米，有正负）。
    A0, U, Nv, ALEN = ax
    keep = []
    for r in rows:
        d = np.array([r["cx"], r["cy"]]) - A0
        r["along"] = round(float(d @ U), 2)
        r["offset"] = round(float(d @ Nv), 2)
        # 只留走廊内：|offset| ≤ 半宽，且 along ∈ [-3, ALEN+3]（两端各留 3 m 容差）。
        if abs(r["offset"]) <= width and -3 <= r["along"] <= ALEN + 3:
            keep.append(r)
    return keep


def dedupe(rows, xy=SLAB_MERGE_XY, dz=SLAB_MERGE_Z):
    """相邻薄层会把同一块桥面报好几遍，按得分从高到低贪心去重。

    入参 rows：候选 dict 列表（需 score/cx/cy/z0 或 zmin）。
    入参 xy   ：XY 合并半径（米，默认 SLAB_MERGE_XY）。
    入参 dz   ：高度合并半径（米，默认 SLAB_MERGE_Z）。
    返回：去重后的 list，保持得分降序；score=0 的候选一律不进结果。

    为什么贪心而不是聚类：得分最高的那一层通常正好切在桥面中间（点最多、最像板），
    先让它占位，后面的近似重复项直接丢——同一块桥面只留一条，且留的是最好的那条。
    为什么 XY 半径要 15 m：桥是 30 m 长条，相邻层切到的区段可能错开十几米，
    半径太小会把同一座桥报成两座；再大就会把并排的两座桥合成一座。
    """
    out = []
    # 按得分降序扫：先来的占位（同一块桥面里得分最高的那层），后来的近似项直接丢。
    for r in sorted(rows, key=lambda x: -x["score"]):
        if r["score"] <= 0:
            continue
        # 和已保留的每一条比 XY 距离与层底高度；三项都在半径内就认为是同一块桥面。
        dup = False
        for k in out:
            if (abs(r["cx"] - k["cx"]) < xy and abs(r["cy"] - k["cy"]) < xy
                    and abs(r.get("z0", r["zmin"]) - k.get("z0", k["zmin"])) < dz):
                dup = True
                break
        # 不是重复项才收进结果（score<=0 的已在函数开头 continue 掉）。
        if not dup:
            out.append(r)
    return out


def score(r):
    """桥得分（cluster 模式）。h_free 不参与硬判——点云已经在水面以上 FREE_H 处切过，
    它必然 ≥FREE_H，真正区分“悬空”的是 void_below（脚下有没有回波）。

    入参 r：cluster_features 产出的一个 dict（含 span/thick/linearity/void_below）。
    返回：float ≥0；0 = 没过硬条件。
    硬条件：span ≥ MIN_SPAN、thick ≤ MAX_THICK、linearity ≥ MIN_LINEARITY、
    void_below ≤ MAX_VOID_BELOW；软得分 = 跨度(40 m 归一) × 悬空度 × 线性度。

    实测对齐（w18）：span 31 m（阈值 15）、thick 1.75 m（阈值 5）、
    linearity 0.999（阈值 0.6）、void 0.25（阈值 0.30）——void 是唯一贴着阈值的，
    这也正是 w18 能只靠几何锁住桥的原因：桥下真的没东西。
    """
    # 四条硬条件（cluster 模式）：长、薄、线性、脚下空。h_free 不进来，理由见 docstring。
    hard = [r["span"] >= MIN_SPAN, r["thick"] <= MAX_THICK,
            r["linearity"] >= MIN_LINEARITY, r["void_below"] <= MAX_VOID_BELOW]
    if not all(hard):
        return 0.0
    # 软得分 = 跨度 × 悬空度 × 线性度：三项相乘，短板会直接拉低总分。
    return (min(r["span"], 40.0) / 40.0) * (1.0 - r["void_below"]) * \
           min(r["linearity"] / 0.9, 1.0)




def verdict(df, n_frames):
    """自检：把“是否识别到了”变成三句话 + 一个结论。

    入参 df       ：候选表 DataFrame（需要 frame/score/z0/r/span，可选 offset）。
    入参 n_frames ：本次实际处理的帧数（检出率的分母）。
    返回：None（只打印，不写文件）。

    1. 有没有 —— 有候选的帧占比
    2. 稳不稳 —— 每帧第一名候选的层高/距离/跨度标准差
    3. 位置对不对 —— 是否落在历史确认过的范围内

    桥是静止的：真锁定时这些量逐帧几乎不变；参数乱跳 = 抓到的是背景里另一个长条结构。
    为什么只用“每帧第一名”：桥是场景里最强的长条，第一名就该是它；
    把第 2、3 名也统计进来，等于把码头前沿/对岸的抖动混进指标，反而看不清。
    """
    print("\n" + "=" * 60)
    print("识别自检")
    print("=" * 60)
    if df is None or not len(df):
        print("❌ 未检出：一个候选都没有")
        print("   先查水面高度（--water-z），再看过滤是否过严（MIN_SPAN / MAX_VOID_BELOW）")
        print("=" * 60)
        return

    g = df[df["score"] > 0].copy()
    if not len(g):
        print("❌ 未检出：%d 个候选得分全为 0（长/窄/薄/线性一条都没过）" % len(df))
        print("   放宽 MIN_SPAN、MAX_THICK，或确认走廊轴 BRIDGE_AXIS 没写错")
        print("=" * 60)
        return

    # 每帧按 score 排名，只留第一名当“这一帧认定的桥”——桥是场景里最强的长条。
    g["_rk"] = g.groupby("frame")["score"].rank(ascending=False, method="first")
    one = g[g["_rk"] == 1]
    # 检出率 = 有候选的帧数 / 总帧数；分母用实际处理的帧数，不是 CSV 行数。
    nf = max(int(one["frame"].nunique()), 1)
    rate = nf / max(n_frames, 1)

    # 三个稳定性指标：层高（z0）、距离（r）、跨度（span）。ddof=0：算这一段的总体离散度。
    z_std = float(one["z0"].std(ddof=0)) if nf > 1 else 0.0
    r_std = float(one["r"].std(ddof=0)) if nf > 1 else 0.0
    s_std = float(one["span"].std(ddof=0)) if nf > 1 else 0.0

    print("1) 有没有   %d / %d 帧有检出，检出率 %.1f%%   %s"
          % (nf, n_frames, 100 * rate, "✅" if rate >= CHK_RATE else "⚠"))

    ok = [r_std <= CHK_R_STD, s_std <= CHK_SPAN_STD]
    print("2) 稳不稳   距离 %.2f±%.2f m   跨度 %.1f±%.1f m"
          % (one["r"].median(), r_std, one["span"].median(), s_std))
    # 法向偏移只有给了走廊才有；用它回答“位置对不对”（有没有漂到走廊边上）。
    has_off = "offset" in one.columns and one["offset"].notna().any()
    if has_off:
        # 用中位数而不是 p90：桥是长条，每帧覆盖的区段不同，p90 会被长度差异撑大。
        omd = float(one["offset"].abs().median())
        op90 = float(one["offset"].abs().quantile(.9))
        ok.append(omd <= CHK_OFF_MED)
        print("            |法向偏移| 中位 %.2f m（p90 %.2f，走廊半宽内属正常）"
              % (omd, op90))
    stable = all(ok)
    print("            阈值 距离σ≤%.1f、跨度σ≤%.1f%s   %s"
          % (CHK_R_STD, CHK_SPAN_STD,
             "、偏移中位≤%.1f m" % CHK_OFF_MED if has_off else "",
             "✅ 稳定" if stable else "⚠ 在跳"))

    # 层高只做展示和离群统计：薄板按 0.25 m 切片，同一座桥逐帧切到不同层（1.5/1.75/2.0）是正常的。
    z_med = float(one["z0"].median())
    print("3) 层高     %.2f m（p10 %.2f / p90 %.2f）—— 桥面本身约 1.5 m 厚，"
          "按 0.25 m 切片量化属正常" % (z_med, float(one["z0"].quantile(.1)),
                                    float(one["z0"].quantile(.9))))
    # 偏离中位 2 m 以上的帧单独点出来：那多半是走廊里另一个结构（对岸、栈桥）抢到了第一名。
    outl = int((one["z0"] - z_med).abs().gt(2.0).sum())
    if outl:
        print("            有 %d 帧的最佳候选层高偏离中位 >2 m（可能是走廊内别的结构）" % outl)

    # 结论按“检出率 × 稳定性”两维组合给出四种情况，避免只看一个指标自欺。
    print("-" * 60)
    if rate >= CHK_RATE and stable:
        print("结论：✅ 识别到了 —— 逐帧稳定锁定，位置不漂")
    elif rate >= CHK_RATE and not stable:
        print("结论：⚠ 每帧都有候选，但位置在漂 —— 抓到的可能是背景里另一个长条结构")
    elif rate < CHK_RATE and stable:
        print("结论：⚠ 稳但漏检 —— 阈值偏严，或桥有一部分帧被遮挡")
    else:
        print("结论：❌ 没锁住 —— 检出率低且位置乱，先确认水面高度和走廊轴")
    print("=" * 60)




def main():
    """命令行入口：读 CSV → 逐帧背景过滤 + 判桥 → 写候选表 + 打印自检。

    入参：无（全部走 argparse，见 --help）。
    返回：None。
    流程：解析参数 → 定水面 → 定走廊 → 逐帧（门限/分层/聚类或薄板/打分/去重/记账）
         → 写点级 CSV（可选）→ 写候选 CSV → verdict 自检。
    副作用：打印进度与自检结论；写 1~2 个 CSV。
    """
    ap = argparse.ArgumentParser(description="雷达桥梁检测（背景过滤 + 悬空判别）")
    ap.add_argument("-i", "--input", default=INPUT_CSV)
    ap.add_argument("-o", "--output", default=OUTPUT_CSV)
    ap.add_argument("--max-frames", type=int, default=0, help="最多处理多少帧，0=全部")
    ap.add_argument("--top", type=int, default=5, help="每帧打印前几名候选")
    ap.add_argument("--debug-frames", default="", help="逗号分隔的帧号，只打印这些帧的详情")
    ap.add_argument("--water-z", type=float, default=None,
                    help="水面绝对高度（米）。不给就用文件顶部的 WATER_Z；"
                         "WATER_Z=None 时按近场吃水线自动推断，推断不出来会报错")
    ap.add_argument("--mode", choices=["slab", "cluster", "both"], default="slab",
                    help="slab=水平薄板扫描（贴岸的桥也能切，默认）；"
                         "cluster=连通性聚类（离岸的桥）；both=两套都跑")
    ap.add_argument("--axis", default=None,
                    help="走廊约束：桥轴两端 'x1,y1,x2,y2'。不给就用文件顶部的 BRIDGE_AXIS")
    ap.add_argument("--axis-width", type=float, default=None,
                    help="走廊半宽（米）。不给就用文件顶部的 AXIS_WIDTH")
    ap.add_argument("--export-points", default=None,
                    help="输出点级背景过滤结果（每点带 label）。不给就用文件顶部的 POINT_CSV")
    # 参数只是覆盖文件顶部的常量：换数据/换站点时不必改代码。
    a = ap.parse_args()

    print("输入:", a.input)
    print("规格: 仰角[%.0f,%.0f]° 斜距[%.0f,%.0f] m，只留水面以上 %.1f m"
          % (ELEV_MIN, ELEV_MAX, R_MIN, R_MAX, FREE_H))
    print("判别: 悬空≥%.1f m 跨度≥%.0f m 厚度≤%.0f m 线性≥%.2f 脚下回波≤%.0f%%"
          % (MIN_H_FREE, MIN_SPAN, MAX_THICK, MIN_LINEARITY, 100 * MAX_VOID_BELOW))

    # ---- 水面：命令行 > 文件顶部常量 > 自动推断 > 报错，绝不静默兜底 ----
    # 逐帧流式读 CSV（0.1 s 一帧）；max_frames=0 表示全读。
    # 交给 resolve_water 决定水面：它可能预读若干帧判断能否用吃水线法，
    # 返回的生成器已经把读掉的帧补回去了，所以下面直接 for 即可。
    gen = iter_frames(a.input, a.max_frames)
    water_fixed, gen, med = resolve_water(gen, a.water_z)

    # debug 帧集合：给了 --debug-frames 就只详打这些帧，否则下面每 20 帧打一次。
    want = set(int(x) for x in a.debug_frames.split(",") if x.strip())
    all_rows = []
    fid = -1
    t0 = None

    # 点级背景过滤输出
    pth = a.export_points if a.export_points is not None else POINT_CSV
    point_out = _path(pth) if pth else None
    point_wrote = False
    # 五个 label 的累计计数（点级记账）。注意：当前只在初始化、循环里没有再累加，
    # 所以下面“背景过滤（点级）”的统计会全是 0——这是既有行为，本次只加注释、未改逻辑。
    lab_stat = np.zeros(5, np.int64)
    if point_out:
        os.makedirs(os.path.dirname(point_out), exist_ok=True)

    # 走廊约束：站点固定时最实用——标定一次桥的大致位置，之后逐帧验证。
    # 纯几何分不开"桥面"和"码头前沿"（都是长条水平薄板、都在 z 1.5~3 m），
    # 位置是先验里唯一便宜可靠的那份信息。
    ax = None
    axis_str = (a.axis if a.axis is not None else BRIDGE_AXIS).strip()
    half_w = a.axis_width if a.axis_width is not None else AXIS_WIDTH
    if axis_str:
        v = [float(x) for x in axis_str.split(",")]
        if len(v) != 4:
            raise SystemExit("--axis / BRIDGE_AXIS 需要 4 个数：x1,y1,x2,y2")
        A0 = np.array(v[:2], float)
        A1 = np.array(v[2:], float)
        U = (A1 - A0) / max(np.linalg.norm(A1 - A0), 1e-9)
        Nv = np.array([-U[1], U[0]])
        ALEN = float(np.linalg.norm(A1 - A0))
        ax = (A0, U, Nv, ALEN)
        print("走廊: 轴 (%.1f,%.1f)→(%.1f,%.1f) 长 %.1f m，半宽 %.1f m（%s）"
              % (v[0], v[1], v[2], v[3], ALEN, half_w,
                 "命令行" if a.axis is not None else "文件顶部 BRIDGE_AXIS"))

    # ---- 逐帧主循环：t = 帧时间戳（秒），pts = 本帧原始点云 (N,3) ----
    for t, pts in gen:
        fid += 1
        if t0 is None:
            t0 = t
        # 水面必须在规格门限之前估：吃水线那圈点通常在 −7° 俯角之外，
        # 先 gate 会把整圈删光，导致水面永远走兜底值。
        if water_fixed is not None:
            wz, nring = water_fixed, -1
        else:
            wz, nring = water_height(pts)
            if wz is None:
                wz, nring = med, 0
        P0 = pts
        # L0 规格门限：只留仰角/斜距在 Mid-360L 有效范围内的点；掩膜留着做点级记账。
        m_gate = gate_mask(P0)
        pts = P0[m_gate]
        idx_gate = np.where(m_gate)[0]
        if len(pts) < 100:
            continue
        # L2 分层：low = 水面附近那圈点（算“脚下”用），
        #          high = 水面以上 FREE_H 的悬空点（所有候选都只从这一层来）。
        low, high, m_high = split_layers(pts, wz)
        # 悬空点在原始帧里的下标：写点级 CSV 时要用它把 label 贴回原始点。
        idx_high_p0 = idx_gate[np.where(m_high)[0]]
        # 悬空点太少，本帧不可能有桥，跳过（省掉聚类/薄板扫描的开销）。
        if len(high) < MIN_CLUSTER:
            continue
        rows = []
        nc = 0
        # ---------- cluster 模式：整帧极坐标密度聚类 → 逐簇特征 → 阈值打分 ----------
        if a.mode in ("cluster", "both"):
            labels, nc = cluster_polar(high, r_min=R_MIN, r_max=R_MAX, da=POLAR_DA,
                                       dr=POLAR_DR, k=POLAR_K, min_pts=MIN_CLUSTER,
                                       z_min=wz + FREE_H, r_far=POLAR_RFAR,
                                       k_far=POLAR_KFAR, split_az=POLAR_SPLIT_AZ,
                                       split_min=POLAR_SPLIT_MIN)
            # 逐簇特征：span/width/thick/linearity/void_below 就是判桥真正要用的那几个。
            cr = cluster_features(high, labels, wz, low)
            # 打分：硬条件不过 → 0 分（排序会沉底，但仍然写进 CSV，便于回看漏检原因）。
            for r in cr:
                r["score"] = score(r)
            rows += cr
        # ---------- slab 模式：按 z 切薄层 → 层内聚类 → 长/窄/薄/线性/洞口 ----------
        if a.mode in ("slab", "both"):
            sr = slab_scan(high, low, wz)
            # 有走廊就先筛位置：走廊外的一律不算桥（这一步把对岸/码头前沿直接砍掉）。
            if ax is not None:
                sr = corridor_filter(sr, ax, half_w)
            # 打分：没走廊时把“脚下空”也算进硬条件；给了走廊就不算（位置先验已经够强）。
            for r in sr:
                r["score"] = score_slab(r, use_void=(ax is None))
            # 洞口判据：只用便宜的几何筛剩下的候选，逐段剖面比较贵
            # （每段都要在整帧点里找正下方的回波），所以先过一遍长、窄、线性，
            # 通常一帧只剩 1~3 个候选进入下面的逐段量净空。
            cand = [r for r in sr if r["span"] >= SLAB_MIN_SPAN
                    and r["width"] <= SLAB_MAX_WIDTH
                    and r["linearity"] >= SLAB_MIN_LIN]
            # 对这一小撮候选逐个量净空（下面 q 是它的 footprint，pts 是整帧过门限的点）。
            for r in cand:
                bx, by = r["span"], r["span"]
                q = high[(np.abs(high[:, 2] - r["zmin"]) < 0.7)
                         & (np.abs(high[:, 0] - r["cx"]) < bx)
                         & (np.abs(high[:, 1] - r["cy"]) < by)]
                if len(q) < 8:
                    continue
                # 量净空：返回洞口率、最长连续段数、净空中位数、段数。
                frac, run, gap, nb = opening_profile(q, pts, r["zmin"], wz)
                r.update(open_frac=round(frac, 3), run=run,
                         med_gap=round(gap, 3), nseg=nb)
                # 没走廊：洞口就是主判据，直接用它的分数（比单纯几何更抗贴岸干扰）；
                # 有走廊：位置已由走廊保证，洞口只作加分项（取 max，不推翻几何分数）。
                if ax is None:
                    r["score"] = score_opening(r)
                else:
                    r["score"] = max(r["score"], score_opening(r))
            # n_slab 只是打印用的“这一帧过了几条”；both 模式下保留 cluster 的簇数。
            n_slab = sum(1 for r in sr if r["score"] > 0)
            # 合并去重：相邻层把同一块桥面报了好几遍，按得分贪心去重后只留最好的那条。
            rows += dedupe(sr)
            nc = nc if a.mode == "both" else n_slab
        # 补齐每行都有的簿记字段：帧号/时间/水面/环点数，并给 slab 模式没有的字段填 None。
        for r in rows:
            r["frame"] = fid
            r["time_s"] = round(t - t0, 2)
            r["water_z"] = round(wz, 3)
            r["n_ring"] = nring
            r.setdefault("z0", None)
            r.setdefault("along", None)
            r.setdefault("offset", None)
            r["score"] = round(r["score"], 3)
        # 本帧候选按得分降序：打印和“每帧第一名”都依赖这个顺序。
        rows.sort(key=lambda r: -r["score"])
        all_rows.extend(rows)

        # ---- 点级背景过滤记账：每个点标上它属于哪一类 ----
        if point_out:
            # 点级记账：取本帧第一名候选（得分 >0 才算），把它的薄板还原成点掩膜。
            best = max(rows, key=lambda x: x["score"]) if rows else None
            mh = (slab_point_mask(best, high)
                  if (best is not None and best["score"] > 0 and len(high))
                  else None)
            lab = label_points(P0, m_gate, wz, idx_high_p0, mh)
            # 累加到 lab_stat，否则末段"背景过滤（点级）"统计会恒为 0
            for k in range(5):
                lab_stat[k] += int((lab == k).sum())
            # 追加写点级 CSV：第一帧写表头，之后 header=False；mode="a" 让多帧累积到一个文件。
            pd.DataFrame({"timestamp": t, "x": P0[:, 0], "y": P0[:, 1],
                          "z": P0[:, 2], "label": lab}).to_csv(
                point_out, index=False, mode="a", header=not point_wrote,
                encoding="utf-8")
            point_wrote = True
        # 打印：--debug-frames 指定了就只打这些帧，否则每 20 帧打一次，避免刷屏。
        if fid in want or (not want and fid % 20 == 0):
            print("\n帧 %d  t=%.1fs  点数 %d → 悬空 %d  水面 z=%.2f  候选 %d"
                  % (fid, t - t0, len(pts), len(high), wz, len(rows)))
            for r in rows[:a.top]:
                print("   score %.2f  n %4d  距离 %5.1f  跨度 %5.1f  宽 %4.1f  "
                      "厚 %3.1f  线性 %.2f  脚下回波 %.2f  z %.1f~%.1f"
                      % (r["score"], r["n"], r["r"], r["span"], r.get("width", 0),
                         r["thick"], r["linearity"], r["void_below"],
                         r["zmin"], r["zmax"]))

    # ---- 全部帧跑完：先报总量，再写点级统计和候选表 ----
    print("\n处理 %d 帧，候选簇 %d 个" % (fid + 1, len(all_rows)))

    # 点级统计（数值来自 lab_stat，而它没有被累加，见上面 lab_stat 的说明）。
    if point_out:
        tot = int(lab_stat.sum())
        print("\n背景过滤（点级，共 %d 点）:" % tot)
        for k in range(5):
            n = int(lab_stat[k])
            print("  %-6s %10d  %5.1f%%" % (LAB_NAME[k], n, 100.0 * n / max(tot, 1)))
        kept = int(lab_stat[0] + lab_stat[1])
        print("  → 保留率 %.1f%%（其中桥面 %.1f%%）"
              % (100.0 * kept / max(tot, 1), 100.0 * lab_stat[1] / max(tot, 1)))
        print("点级输出 → %s" % point_out)
    # ---- 写候选表：列顺序固定、缺列补 NaN、utf-8-sig 让 Excel 直接认中文 ----
    if all_rows:
        os.makedirs(os.path.dirname(a.output), exist_ok=True)
        df = pd.DataFrame(all_rows)
        # 24 列固定顺序：前 13 列是特征/得分，后 11 列是位置与簿记；两种模式共用这张表。
        cols = ["frame", "time_s", "score", "n", "r", "span", "width", "h_free",
                "thick", "linearity", "void_below", "open_frac", "run", "med_gap",
                "cx", "cy", "zmin", "zmax", "z0", "water_z", "n_ring", "cid",
                "along", "offset"]
        # 补齐缺失列（cluster 模式没有 open_frac/run，slab 模式没有真实 cid）。
        for c in cols:
            if c not in df.columns:
                df[c] = np.nan
        # 落盘：只写 cols 这些列，顺序就是上面那张表，别指望 dict 的插入顺序。
        df[cols].to_csv(a.output, index=False, encoding="utf-8-sig")
        print("输出 → %s" % a.output)
        # 自检：先报“得分 >0 的有多少”，再由 verdict 判定“到底有没有真的锁住”。
        good = df[df.score > 0]
        print("得分 >0 的候选 %d 个，涉及 %d 帧" % (len(good), good.frame.nunique()))
        verdict(df, fid + 1)
    else:
        verdict(None, fid + 1)



if __name__ == "__main__":
    main()
