# -*- coding: utf-8 -*-
"""背景过滤（点级）—— Livox Mid-360L 水面点云

负责四层过滤里的前三层，全部是纯函数，不读文件也不写文件：

    L0  规格门限     仰角 ∈ [ELEV_MIN, ELEV_MAX]，斜距 ∈ [R_MIN, R_MAX]
    L1  水面高度     船体吃水线反推：近场 WATER_RING 那圈点的 z 中位数
    L2  分层          水面层 / 水面以下 / 悬空层

第四层「桥判别」在 object_detection/radar_bridge.py，不在这个文件里。

为什么是"找悬空"而不是"找水面"：
    Mid-360L 打水面是镜面反射，w18 实测 0~5 m 回波占比 0.0%、5~10 m 只有 0.7%。
    水面本身几乎不产生点 —— 空的地方就是水。

    from radar_filter.background_filter import gate_mask, split_layers, label_points
"""
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


def _path(p):
    """相对路径一律按项目根解析，不依赖 PyCharm 的运行目录（cwd）。"""
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(_ROOT, p))


# ================= 输入 / 输出（改这里） =================
# 注意：这里必须用正斜杠。写反斜杠的话 "\data" 里的 \d 只是警告，
# 但 "\6666" 会被 Python 当成八进制转义变成 "ƶ"，路径直接失效。
INPUT_CSV = _path("deskew/data/6666_radar_deskew.csv")

# 6666 的水面在 z=0，且近场 4~7 m 环内没有点，吃水线法用不了 → 必须手填 --water-z
#   python object_detection/radar_bridge.py --water-z 0 --axis "-7,26,26,10" --axis-width 6
# w18（离岸的两座桥，吃水线能自动推断）：
#   python object_detection/radar_bridge.py -i "raw_data/LIDAR/20131206-1-w18_points.csv" --mode cluster
INPUT_CSV_W18 = _path("raw_data/LIDAR/20131206-1-w18_points.csv")
INPUT_CSV_6666 = _path("raw_data/LIDAR/6666_radar.csv")

# 水面绝对高度（米）。None = 用近场吃水线自动推断。
#   6666：水面在 z=0，且近场 4~7 m 环内没有点 → 必须填 0，自动推断会直接报错
#   w18 ：填 None，让它自己按吃水线推（实测 −1.22 m）
WATER_Z = 0.0

# ================= 背景过滤产物（点级）=================
# 上面两个 CSV 是"一行一个候选"，看不到背景是怎么被删的。
# 这里输出点级结果：每一帧每个点都带一个 label，说明它属于哪一类。
#   "" = 不输出；给了路径就写 timestamp,x,y,z,label
POINT_CSV = ""
LAB_KEEP = 0        # 保留：水面以上、规格以内，但不是桥（背景里剩下的东西）
LAB_BRIDGE = 1      # 桥面
LAB_WATER = 2       # 水面层（water_z-0.5 ~ water_z+LOW_BAND）
LAB_SPEC = 3        # 规格外：斜距 <R_MIN 或 >R_MAX，仰角 <ELEV_MIN 或 >ELEV_MAX
LAB_BELOW = 4       # 水面以下
LAB_NAME = {0: "保留", 1: "桥面", 2: "水面层", 3: "规格外", 4: "水面以下"}

# ================= Mid-360L 规格 =================
ELEV_MIN = -7.0        # 仰角下限（度）
ELEV_MAX = 52.0        # 仰角上限（度）
R_MIN = 1.0            # 斜距下限（米）
R_MAX = 70.0           # 斜距上限（米）——70 m 外按你的决定不留

# ================= 水面 =================
WATER_RING = (4.0, 7.0)   # 用这个距离环内的点反推水面
WATER_MIN_PTS = 5         # 环内少于该点数就不用本帧估计
WATER_PROBE_FRAMES = 60   # 开跑前先探多少帧，用来决定自动兜底值
WATER_PROBE_RATIO = 0.5   # 探测帧里有环的比例低于此值就拒绝自动推断（改用手填 --water-z）

# ================= 分层与聚类 =================
FREE_H = 1.5           # 只保留水面以上这么高的点（桥是悬空的，岸根/树干出局）
POLAR_DA = 0.4         # 方位栅格（度）
POLAR_DR = 0.4         # 距离栅格（米）
POLAR_K = 1            # 近场膨胀核
POLAR_KFAR = 4         # 远场膨胀核（70 m 处点距 1.2 m，必须膨胀）
POLAR_RFAR = 30.0      # 远场起点
POLAR_SPLIT_AZ = 25.0  # 巨簇方位切分
POLAR_SPLIT_MIN = 800  # 超过该点数才切
MIN_CLUSTER = 15       # 少于该点数的簇丢弃
LOW_BAND = 1.0         # "脚下"的高度带：水面以下 0.5 m 到以上 LOW_BAND（分层/记账都要用）


def water_height(pts):
    """船体吃水线反推水面：近场那圈点在吃水线上，z 中位即水面。
    环内点数不足时返回 (None, 0) —— 绝不返回一个猜测值。"""
    r = np.hypot(pts[:, 0], pts[:, 1])
    m = (r > WATER_RING[0]) & (r < WATER_RING[1])
    if m.sum() < WATER_MIN_PTS:
        return None, int(m.sum())
    return float(np.median(pts[m, 2])), int(m.sum())


def probe_water(frames):
    """先探若干帧，判断这份数据能不能用吃水线反推水面。

    为什么必须探：6666 那套数据 4~7 m 环内一个点都没有（回波从 7 m 才开始），
    环法直接失效。早期版本兜底成常数 -1.22（那是 w18 的水面），导致 6666 上
    水面被估低 1.22 m、切水面的那一刀切在 z>0.28、每帧簇数从 12 涨到 46。
    现在改成：环法用不了就报错，让用户显式给 --water-z，不再静默兜底。
    """
    vals = []
    for P in frames:
        wz, _ = water_height(P)          # 用门限前的原始点：吃水线常在俯角之外
        if wz is not None:
            vals.append(wz)
    if not vals:
        return None, 0.0, "环内一个点都没有"
    ratio = len(vals) / max(len(frames), 1)
    med = float(np.median(vals))
    if ratio < WATER_PROBE_RATIO:
        return med, ratio, "只有 %.0f%% 的帧有吃水线点" % (100 * ratio)
    return med, ratio, None


def resolve_water(gen, water_arg=None, verbose=True):
    """决定水面高度：命令行 > WATER_Z > 自动推断 > 报错。绝不静默兜底。

    返回 (固定值或 None, 可继续迭代的生成器, 自动推断值)。
    返回的生成器已经把探测时消费掉的帧补回去了，调用方直接 for 循环即可。
    """
    import itertools
    want = water_arg if water_arg is not None else WATER_Z
    if want is not None:
        if verbose:
            print("水面: 手填 z = %.2f m（%s，所有帧统一）"
                  % (float(want), "命令行 --water-z" if water_arg is not None
                     else "文件顶部 WATER_Z"))
        return float(want), gen, None

    probe = []
    for _ in range(WATER_PROBE_FRAMES):
        try:
            probe.append(next(gen))
        except StopIteration:
            break
    med, ratio, why = probe_water([p for _, p in probe])
    if why:
        raise SystemExit(
            "\n[水面推断失败] %s（探测 %d 帧）。\n"
            "这份数据的近场 %.0f~%.0f m 环内没有点，吃水线法用不了。\n"
            "请显式指定水面高度重跑，例如：  --water-z 0\n"
            % (why, len(probe), WATER_RING[0], WATER_RING[1]))
    if verbose:
        print("水面: 吃水线自动推断，探测 %d 帧（%.0f%% 有环），基准 z = %.2f m"
              % (len(probe), 100 * ratio, med))
    return None, itertools.chain(probe, gen), med




def gate_mask(pts):
    """L0 的布尔掩膜：True = 通过 Mid-360L 规格门限。

    单独拆出来是为了背景过滤能按点记账 —— 要知道每个点是被哪一层删掉的。
    """
    if len(pts) == 0:
        return np.zeros(0, bool)
    r = np.sqrt((pts ** 2).sum(axis=1))
    xy = np.hypot(pts[:, 0], pts[:, 1])
    el = np.degrees(np.arctan2(pts[:, 2], xy))
    return (r >= R_MIN) & (r <= R_MAX) & (el >= ELEV_MIN) & (el <= ELEV_MAX)


def gate(pts):
    """L0：Mid-360L 规格门限 + 粗离群剔除。"""
    if len(pts) == 0:
        return pts
    return pts[gate_mask(pts)]




def iter_frames(path, max_frames=0):
    """按 0.1 s 帧流式读取，yield (帧时间戳, 点云 (N,3))。"""
    cur_t, buf = None, []
    n = 0
    for ch in pd.read_csv(path, usecols=["timestamp", "x", "y", "z"],
                          chunksize=4_000_000):
        t = ch.timestamp.values
        P = ch[["x", "y", "z"]].values.astype(np.float64)
        tt = np.round(t, 1)
        if cur_t is None:
            cur_t = tt[0]
        for tv in np.unique(tt):
            if tv != cur_t:
                yield cur_t, (np.vstack(buf) if buf else np.empty((0, 3)))
                n += 1
                buf, cur_t = [], tv
                if max_frames and n >= max_frames:
                    return
            buf.append(P[tt == tv])
    if buf:
        yield cur_t, np.vstack(buf)



def split_layers(pts, water_z):
    """把一帧点云切成 (水面层, 悬空层, 悬空掩膜)。

    水面层用来算"脚下空洞率"；悬空层才是桥的候选来源 ——
    桥是悬空的，岸根和树干长在水面上，靠 FREE_H 这一刀出局。
    """
    low = pts[(pts[:, 2] > water_z - 0.5) & (pts[:, 2] < water_z + LOW_BAND)]
    m_high = pts[:, 2] > water_z + FREE_H
    return low, pts[m_high], m_high


def label_points(P0, m_gate, water_z, idx_high, bridge_mask=None):
    """给一帧的每个点标上它属于哪一类，返回 int8 数组（长度 = len(P0)）。

    idx_high  悬空点在 P0 里的下标
    bridge_mask 对悬空层的布尔掩膜，True = 桥面；None 表示本帧没检出桥
    """
    lab = np.full(len(P0), LAB_KEEP, np.int8)
    lab[~m_gate] = LAB_SPEC
    lab[(lab == LAB_KEEP) & (P0[:, 2] < water_z - 0.5)] = LAB_BELOW
    lab[(lab == LAB_KEEP) & (P0[:, 2] <= water_z + LOW_BAND)] = LAB_WATER
    if bridge_mask is not None and bridge_mask.any():
        lab[idx_high[bridge_mask]] = LAB_BRIDGE
    return lab
