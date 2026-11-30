# -*- coding: utf-8 -*-
"""雷达桥 ↔ 视频桥 一一对应（不依赖相机外参）。

    python object_detection/bridge_match.py
    python object_detection/bridge_match.py --offset 7.0

原理（三步，全部只用"顺序"和"时序形状"，不需要内参/外参）：
    1. 时间对齐   vframe = round((OFFSET_S + t) * FPS)
    2. 单帧顺序   雷达 az 排序 ↔ 视频框中心 u 排序，单调关系在任意相机朝向下都成立
    3. 跨帧形状   船在动，az(t) 与 u(t) 同向变化；用 Spearman 做全局最优分配，
                   并要求所有配对的 rho 同号（同一台相机不会只对一座桥镜像）

输入 / 输出、阈值、轨迹关联参数全部在下面两段常量里。

------------------------------- 输入 -------------------------------------
三样输入全部由前面的脚本产出，本脚本只读，不改它们：

    1. RADAR_CSV  object_detection/data/w18_bridge_full.csv
       雷达桥候选表，radar_bridge.py --mode cluster 的产物。
       一行 = 某一帧里的一个候选簇；本脚本只取 time_s / cx / cy / span / score 五列。
       cx、cy 是簇中心在雷达笛卡尔系里的坐标（m，x 朝前 y 朝左），
       本脚本用 atan2(cy, cx) 换成 azimuth（°）、用 hypot 换成 range（m）。
    2. VIDEO_CSV  object_detection/video/pred/video_boxes.csv
       视频检测框表，video_detect/video_infer.py 的产物。
       一行 = 一个框；只用 frame / x1 / y1 / x2 / y2 / conf 六列（像素，左上 + 右下）。
       这份表只有框、没有 track_id，所以轨迹要在本脚本内部自己关联出来。
    3. INPUT_VIDEO  原始 mp4（1920×1080 / 15 fps / 4,642 帧），
       只用于最后抽帧画叠图，不参与任何判据。

------------------------------- 输出 -------------------------------------
全部写到 OUTPUT_DIR（默认 object_detection/video/match/）：

    correspondence.csv  一行一条雷达轨迹 ↔ 视频轨迹的对应：
                        radar_id, video_id, rho_size, rho_az, n_pairs,
                        az_deg, range_m, median_w_px
    per_frame.csv       逐帧共视明细：video_frame, t_radar_s, radar_id,
                        az_deg, video_id, u_px, w_px, r_m
    overlay/f%06d.jpg   抽 N_OVERLAY 帧的叠图：红框 = 匹配上的桥、灰框 = 其余框，
                        左上角绿字写 R{id} <-> V{id} 和当时的 az / r / w
    report.txt          上面的结论 + 5 条自检，同时打印到控制台

------------------------------ 在流水线里的位置 ------------------------------
按 object_detection/视频桥检测_使用说明.md 的顺序：

    ① radar_bridge.py   雷达点云 → data/w18_bridge_full.csv   （桥候选）
    ②B video_infer.py   YOLO 逐帧推理 → video/pred/video_boxes.csv（只有框，无 track_id）
    ③ 对应这一步有三条实现，本文件是 a：
        a) bridge_match.py        自动对应：内部自己关联轨迹 + Spearman 打分（本文件）
        b) bridge_match_track.py  自动对应：改用 ByteTrack 的 track_id，复用本文件的
                                  load_radar / radar_tracks / spearman
        c) finalize_match.py      按 STRUCTS 里人工写死的映射出对应（最终采用）
    ④ video_frames / video_labels / video_train   补标重训（可选，目前没走）

本脚本不产出下游数据，属于参考实现 / 换数据时的备用工具：
它证明了不用内外参、只靠顺序和时序形状也能配，但在本段数据上做不到。

------------------------------ 已知局限 ------------------------------
在 w18 这段数据上，本脚本的三条判据全部退化，这才是最终改成手工对应的原因：

    1. 三条判据都以目标相对传感器在动为前提，而 w18 整段传感器基本静止：
       同一座桥的 range 在 30 s 内标准差 < 1 m，azimuth 也几乎不动
       （实测 桥 az ≈ -43.6° / 35.8 m，高架 az ≈ -27.8° / 52.5 m）。
       于是 az(t)、r(t) 近似常数序列，spearman() 的分母方差 ≈ 0，
       rho_az / rho_size 都退化成噪声、符号随机 ——
       左右同向（rho_az）和近大远小（rho_size）两个约束同时失去区分力。
    2. 单帧左右顺序在这段数据上也没有区分力：场景里就 2 个结构、
       雷达侧稳定轨迹也只有 2 条，k = 2 时两种排列都单调，
       permutations 枚举出来的候选互相打平，最后靠噪声分高下。
    3. 两座桥的 azimuth 只差约 16°，而同帧同方位抑制门限
       SAME_AZ_SUPPRESS_DEG = 2°，方位一抖就可能把另一个结构的候选吞掉，
       轨迹因此断续，共视帧数凑不够 MIN_PAIRS。
    4. 视频侧模型对同一座钢桁架桥常输出上弦 / 下弦两个大框，
       DEDUPE_IOU = 0.5 的 IoU 去重并不总能合并（两框 IoU 可能 < 0.5），
       一条真实桥被拆成两条视频轨迹，与一一对应的前提冲突。
    5. OFFSET_S 是实测硬编码（w18 = 6.05 s = 第 91 帧）。换视频段必须重标，
       否则 pair_table() 取不到共视帧，只能走 match() 的兜底分支硬跑，结果不可信。

结论：本文件保留为参考实现（换段 / 换模型时可直接复用其中的轨迹关联与打分框架），
正式产物由 finalize_match.py 按人工确认的对应关系生成。
"""
import argparse
import csv
import itertools
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 工程根目录（本文件在 object_detection/ 下一层，所以要 dirname 两次）
_VIDEO = os.path.join(_ROOT, "object_detection", "video")  # 视频侧产物根目录，检测框 / 轨迹 / 叠图都在它下面

# ================= 输入 / 输出（改这里） =================
RADAR_CSV = os.path.join(_ROOT, "object_detection", "data", "w18_bridge_full.csv")  # 雷达桥候选表；radar_bridge.py --mode cluster 的产物；本段 3,050 帧 / 46,350 行
VIDEO_CSV = os.path.join(_VIDEO, "pred", "video_boxes.csv")  # 视频检测框表；video_detect/video_infer.py 的产物；本段 3,727 帧有检出 / 5,243 个框
INPUT_VIDEO = os.path.join(
    _ROOT, "raw_data", "videoi",
    "K21407651_1_20231206T160543Z_20231206T161052Z.mp4")  # 原始视频 1920×1080 / 15 fps / 4,642 帧 ≈ 309 s；只用来画叠图
OUTPUT_DIR = os.path.join(_VIDEO, "match")      # correspondence / per_frame / report / overlay；默认落在 object_detection/video/match/

# ================= 可调参数（改这里） =================
FPS = 15.0              # 视频帧率；单位 fps；典型值 15.0（本段 4,642 帧 ≈ 309 s）
OFFSET_S = 6.05         # 雷达 time_s=0 对应的视频秒数（w18 实测：帧 91）；单位 s；典型值 6.05（= 第 91 帧 / 15 fps）

MIN_SCORE = 0.25        # 雷达候选得分下限；无量纲 0~1；典型值 0.25（两座桥实测得分中位 0.63 / 0.34）
MIN_SPAN = 12.0         # 桥的最小跨度（米）；单位 m；典型值 12.0（实测跨度 34.2 m / 17.8 m）

RADAR_GATE_DEG = 4.0    # 相邻帧同一个桥的方位关联门限；单位 °；典型值 4.0（方位抖动实测 < 1°）
RADAR_MAX_GAP = 20      # 断多少帧（0.1 s/帧）以内还接同一条轨迹；单位 帧；典型值 20（= 2.0 s）
RADAR_MIN_FRAMES = 10   # 少于该帧数的轨迹丢掉；单位 帧；典型值 10
RADAR_MERGE_DEG = 5.0   # 方位差小于它、且距离差小于下一项 → 合并碎轨迹；单位 °；典型值 5.0
RADAR_MERGE_R_M = 12.0  # 合并碎轨迹的距离门限（配合上一行一起判）；单位 m；典型值 12.0（两座桥相距 ≈17 m，留余量）
SAME_AZ_SUPPRESS_DEG = 2.0   # 同一帧内方位更近的候选只留一个得分最高的；单位 °；典型值 2.0（两座桥方位差 16°，不要调到 8° 以上）

VIDEO_GATE_PX = 200.0   # 相邻帧同一个桥的像素关联门限；单位 px；典型值 200.0（1080p 下框宽 ≈1,300 px）
VIDEO_MAX_GAP = 30      # 断多少帧以内还接同一条轨迹；单位 帧；典型值 30（= 2.0 s @ 15 fps）
VIDEO_MIN_FRAMES = 10   # 视频轨迹的最短帧数；单位 帧；典型值 10
VIDEO_MERGE_PX = 60.0   # 视频碎轨迹合并的 u 差门限；单位 px；典型值 60.0
VIDEO_TOP_K = 2         # 每帧最多取几个框（两座桥）；单位 个；典型值 2（本段场景 2 个结构）
VIDEO_SIZE_WEIGHT = 200.0   # 关联时"框宽变化"折算成像素的权重（w 差 1 倍 ≈ 139 px）；无量纲权重（越大越依赖框宽，越小越依赖 u 位移）；典型值 200.0

SAME_FRAME_TOL = 1      # 时间对齐容差（帧）；单位 帧；典型值 1
DEDUPE_IOU = 0.5        # 同帧内重叠超过它的框只留得分高的（模型常对同一座桥出多个框）；无量纲 IoU 0~1；典型值 0.5
MIN_PAIRS = 20          # 参与打分的共视帧下限；单位 帧；典型值 20
MIN_ABS_RHO = 0.3       # 低于它的配对不采纳；无量纲 |rho| 0~1；典型值 0.3
OVERLAP_MIN = 0.3       # 雷达轨迹与视频帧集合的最小重合率（滤掉岸线/船体）；无量纲比例 0~1；典型值 0.3

N_OVERLAY = 12          # 输出几张叠图；单位 张；典型值 12
JPEG_QUALITY = 90       # 叠图 JPEG 质量；单位 1~100；典型值 90


# ----------------------------- 读入 -----------------------------
def load_radar(path, min_score, min_span):
    """读雷达桥候选表，折成 (t, az, r) 三条时间序列。

    参数：
        path       CSV 路径（带 BOM，所以下面用 utf-8-sig 打开）。
        min_score  得分下限（MIN_SCORE），低于它的候选直接丢。
        min_span   跨度下限（MIN_SPAN，单位 m），低于它的候选直接丢。

    返回：
        list[dict]，每个 dict 是
        dict(t=秒, az=方位角°, r=斜距 m, score=得分, span=跨度 m)。

    判定逻辑要点：
        - 只做读表 + 单位换算 + 门限，不平滑、不修正；
        - 缺列或数值解析失败的坏行直接 continue 跳过，不打断整表；
        - azimuth 用雷达自己的笛卡尔系算 atan2(cy, cx)，与相机无关 ——
          这是整套方法不需要外参的前提；右为正、左为负，范围 -180°~180°。
    """
    rows = []
    with open(path, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            try:
                score = float(r.get("score") or 0)
                span = float(r.get("span") or 0)
                cx = float(r["cx"])
                cy = float(r["cy"])
                t = float(r["time_s"])
            except (KeyError, ValueError):
                continue
            if score < min_score or span < min_span:
                continue
            az = np.degrees(np.arctan2(cy, cx))
            rows.append(dict(t=t, az=az, r=float(np.hypot(cx, cy)), score=score, span=span))
    return rows


def _iou(a, b):
    """两个像素框的交并比 IoU。

    参数：
        a、b  都是 4 元组 (x1, y1, x2, y2)，左上角 + 右下角，单位 px。

    返回：
        float，0.0~1.0；并集面积为 0 时返回 0.0（防除零）。

    判定逻辑要点：
        - 纯几何：先求交集矩形（宽高各 max(0, ...) 截断），再除以并集面积；
        - 不归一化坐标、不检查 x1 < x2，由调用方保证框合法；
        - 只被 load_video() 用来做同帧去重。
    """
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)
    return inter / ua if ua > 0 else 0.0


def load_video(path):
    """读视频检测框表，按帧去重后返回 {frame: [框 dict, ...]}。

    参数：
        path  CSV 路径（frame / x1 / y1 / x2 / y2 / conf，UTF-8 with BOM）。

    返回：
        dict，key = 帧号 int，value = 该帧保留的框列表；
        每个框是 dict(u=框中心 u 像素, box=(x1, y1, x2, y2), conf=置信度)。
        没有检出的帧不会出现在 dict 里（后续统一用 .get() 取，不会 KeyError）。

    判定逻辑要点：
        1. 同帧内按 conf 从高到低遍历，与已保留框 IoU >= DEDUPE_IOU 就丢掉；
           模型对同一座桥常输出几个大框，这是唯一的去重手段。
        2. 顺序敏感：先放高分框，低分重叠框才被吃掉；改成原序遍历会留下低分框。
    """
    raw = defaultdict(list)
    with open(path, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            frame = int(r["frame"])
            x1, x2 = float(r["x1"]), float(r["x2"])
            y1, y2 = float(r["y1"]), float(r["y2"])
            raw[frame].append(dict(u=(x1 + x2) / 2, box=(x1, y1, x2, y2),
                                   conf=float(r.get("conf") or 0)))

    # 同帧去重：模型对同一座桥常输出几个大框，重叠的只留得分最高的
    per_frame = {}
    for frame, boxes in raw.items():
        kept = []
        for b in sorted(boxes, key=lambda x: -x["conf"]):
            if all(_iou(b["box"], k["box"]) < DEDUPE_IOU for k in kept):
                kept.append(b)
        per_frame[frame] = kept
    return per_frame


# --------------------------- 轨迹关联 ---------------------------
def build_tracks(items, gate, max_gap, metric=None):
    """items: [(frame, t, value, payload)]，按 frame 升序；最近邻关联。

    metric 缺省用 |Δvalue|；视频侧要同时看框宽，所以传入自定义距离。

    参数：
        items    [(frame, t, value, payload)]，必须按 frame 升序（调用方排好）。
                 value 是要关联的一维量（雷达侧 = az，视频侧 = 框中心 u）；
                 payload 是原始记录，整条塞进轨迹里备用。
        gate     关联门限：距离必须严格小于它才算同一目标
                 （雷达侧单位 °，视频侧单位 px，量纲由 metric 决定）。
        max_gap  允许断多少帧；frame - last_frame > max_gap 的轨迹不参与竞争。
        metric   自定义距离 metric(prev_payload, payload) -> float；
                 None 时用 |Δvalue|。

    返回：
        tracks 列表，每条是 dict(
            last_frame / last_value / last_payload  最近一次命中的状态（下一帧靠它比），
            dets=[(frame, t, value, payload), ...]  该轨迹全部观测，按时间升序)。

    判定逻辑要点：
        - 纯在线贪心：逐帧、逐轨迹算距离，取小于 gate 的最小者；
          没有一条轨迹在门限内就新建一条。没有全局最优，也不回填。
        - 门限判断是 d < best_d（best_d 初值 = gate），恰好等于 gate 的不算命中。
        - 轨迹 id 不在这里分配，由 radar_tracks() / video_tracks() 排序后统一编。
    """
    tracks = []
    for frame, t, val, payload in items:
        best, best_d = None, gate
        for tr in tracks:
            if frame - tr["last_frame"] > max_gap:
                continue
            d = (metric(tr["last_payload"], payload) if metric
                 else abs(val - tr["last_value"]))
            if d < best_d:
                best, best_d = tr, d
        if best is None:
            tracks.append(dict(last_frame=frame, last_value=val, last_payload=payload,
                               dets=[(frame, t, val, payload)]))
        else:
            best["last_frame"] = frame
            best["last_value"] = val
            best["last_payload"] = payload
            best["dets"].append((frame, t, val, payload))
    return tracks


def merge_tracks(tracks, tol, r_tol=None):
    """把均值相近的碎轨迹并成一条（关联断了会分裂成多条）。

    r_tol 给定时还要求两条轨迹的中位距离接近，避免把方位相近的两座桥并掉。

    参数：
        tracks  build_tracks() 的返回，每条轨迹要有 dets。
        tol     合并门限：两条轨迹 value 均值之差小于它才考虑合并
                （雷达侧单位 °，视频侧单位 px）。
        r_tol   可选第二道门限：两条轨迹 r 中位数之差（单位 m）必须小于它；
                雷达侧传 RADAR_MERGE_R_M，视频侧不传。

    返回：
        合并后的轨迹列表，每条仍保留原 dict 结构（dets 已按 frame 重排）。

    判定逻辑要点：
        - 先按 value 均值排序，再顺序扫描；只和已合并结果里的代表比，
          所以是单趟贪心，不迭代到收敛。
        - 命中第一条可合并的轨迹就 break（for/else 结构），不会一条并到多条。
        - 合并后 id 会失效，radar_tracks() / video_tracks() 末尾会重排并重编 id。
    """
    tracks = sorted(tracks, key=lambda tr: np.mean([d[2] for d in tr["dets"]]))
    merged = []
    for tr in tracks:
        v = np.mean([d[2] for d in tr["dets"]])
        rv = np.median([d[3].get("r", 0.0) for d in tr["dets"]])
        for m in merged:
            if abs(v - np.mean([d[2] for d in m["dets"]])) > tol:
                continue
            if r_tol is not None:
                rm = np.median([d[3].get("r", 0.0) for d in m["dets"]])
                if abs(rv - rm) > r_tol:
                    continue
            m["dets"].extend(tr["dets"])
            m["dets"].sort(key=lambda d: d[0])
            break
        else:
            merged.append(tr)
    return merged


def radar_tracks(rows, gate_deg=RADAR_GATE_DEG, max_gap=RADAR_MAX_GAP,
                 min_frames=RADAR_MIN_FRAMES):
    """把逐帧雷达候选关联成轨迹，并按方位排序编号。

    参数：
        rows       load_radar() 的返回（dict 列表，含 t / az / r / score）。
        gate_deg   相邻帧的方位关联门限（°），默认 RADAR_GATE_DEG。
        max_gap    允许断帧数，默认 RADAR_MAX_GAP（雷达 10 Hz，1 帧 = 0.1 s）。
        min_frames 轨迹最短帧数，默认 RADAR_MIN_FRAMES。

    返回：
        trs 列表，每条是 dict(
            dets  观测列表 [(frame, t, az, row_dict), ...] 升序，
            id    1..N（按 az 升序编号），
            az    轨迹方位均值（°），
            r     range 中位数（m））。
        列表按 az 升序（对应画面从左到右）。

    判定逻辑要点：
        1. 先按 time_s 分组（同一帧可能报多个候选）。
        2. 同帧内按 score 降序，方位与已保留候选相差 < SAME_AZ_SUPPRESS_DEG 的直接丢，
           否则一座桥会分裂成几条并行碎轨迹。
        3. 帧号用 round(t * 10) 折出来，只用于 max_gap 比较，不参与打分。
        4. 关联 → 合并 → 按帧数过滤，顺序不能换：先合并再过滤才留得住长轨迹。
    """
    by_t = defaultdict(list)
    for r in rows:
        by_t[r["t"]].append(r)
    items = []
    for t in sorted(by_t):
        kept = []
        for r in sorted(by_t[t], key=lambda x: -x["score"]):
            # 同一帧里方位相近的候选只留得分最高的一个，避免并行碎轨迹
            if any(abs(r["az"] - k) < SAME_AZ_SUPPRESS_DEG for k in kept):
                continue
            kept.append(r["az"])
            items.append((int(round(t * 10)), t, r["az"], r))
    trs = build_tracks(items, gate_deg, max_gap)
    trs = merge_tracks(trs, RADAR_MERGE_DEG, RADAR_MERGE_R_M)
    trs = [t for t in trs if len(t["dets"]) >= min_frames]
    trs.sort(key=lambda t: np.mean([d[2] for d in t["dets"]]))
    for i, tr in enumerate(trs):
        tr["id"] = i + 1
        tr["az"] = np.mean([d[2] for d in tr["dets"]])
        tr["r"] = np.median([d[3]["r"] for d in tr["dets"]])
    return trs


def video_tracks(per_frame, gate_px=VIDEO_GATE_PX, max_gap=VIDEO_MAX_GAP,
                 min_frames=VIDEO_MIN_FRAMES):
    """把逐帧视频框关联成轨迹，并按 u 排序编号。

    参数：
        per_frame   load_video() 的返回（{frame: [框 dict, ...]}）。
        gate_px     相邻帧关联门限（px），默认 VIDEO_GATE_PX。
        max_gap     允许断帧数，默认 VIDEO_MAX_GAP。
        min_frames  轨迹最短帧数，默认 VIDEO_MIN_FRAMES。

    返回：
        trs 列表，每条是 dict(
            dets  观测列表 [(frame, t, u, box_dict), ...] 升序，
            id    1..N（按 u 升序编号），
            u     框中心 u 均值（px），
            w     框宽中位数（px））。
        列表按 u 升序（对应画面从左到右）。

    判定逻辑要点：
        1. 每帧只取 conf 最高的 VIDEO_TOP_K 个框（本段场景 2 个结构）。
        2. 距离不是纯 u 差，见内层 metric()：u 差 + 权重 × |ln(w2/w1)|，
           用对数比让框宽翻倍和缩到一半的代价相同。
        3. t 直接取 frame / FPS（视频时间轴从 0 开始），与雷达时间轴差一个 offset。
        4. 只和上一条观测比，框宽突变只惩罚一次，不会累积。
    """
    def metric(a, b):
        """视频侧的关联距离：u 差 + 框宽对数比 × 权重。

        参数：a 是轨迹上一条观测的 payload（框 dict），b 是待关联的框 dict。
        返回：float，量纲折算成 px；越小越像同一个结构。

        判定逻辑要点：
            - |ln(wb / wa)| 让宽变 2 倍和宽变 1/2 的代价对称；
            - 宽取 max(1.0, ...) 兜底，防 log(0)；
            - 权重 VIDEO_SIZE_WEIGHT = 200 ⇒ 框宽差 1 倍约等于 139 px 的 u 偏移。
        """
        wa = max(1.0, a["box"][2] - a["box"][0])
        wb = max(1.0, b["box"][2] - b["box"][0])
        return abs(b["u"] - a["u"]) + VIDEO_SIZE_WEIGHT * abs(np.log(wb / wa))

    items = []
    for f in sorted(per_frame):
        for b in sorted(per_frame[f], key=lambda x: -x["conf"])[:VIDEO_TOP_K]:
            items.append((f, f / FPS, b["u"], b))
    trs = build_tracks(items, gate_px, max_gap, metric=metric)
    trs = merge_tracks(trs, VIDEO_MERGE_PX)
    trs = [t for t in trs if len(t["dets"]) >= min_frames]
    trs.sort(key=lambda t: np.mean([d[2] for d in t["dets"]]))
    for i, tr in enumerate(trs):
        tr["id"] = i + 1
        tr["u"] = np.mean([d[2] for d in tr["dets"]])
        tr["w"] = np.median([d[3]["box"][2] - d[3]["box"][0] for d in tr["dets"]])
    return trs


# ----------------------------- 匹配 -----------------------------
def spearman(x, y):
    """Spearman 秩相关系数（最小实现，不依赖 scipy）。

    参数：
        x、y  两个等长序列（这里分别放 az/r 与 u/w 的时间序列）。

    返回：
        float，-1.0~1.0；样本不足 5 个时直接返回 0.0。

    判定逻辑要点：
        - 两次 argsort 求秩（argsort 的 argsort 即 rank），不专门处理并列值；
        - 长度 < 5 返回 0.0 而不是 nan，好让上层 abs(rho) < MIN_ABS_RHO 这类
          判断不必额外处理 nan；
        - 符号即方向：rho_size 应为负（近大远小），rho_az 的正负取决于相机朝向。
    """
    if len(x) < 5:
        return 0.0
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def pair_table(rt, vt, offset, fps, tol=SAME_FRAME_TOL):
    """返回 [(t, az, u, frame)]，只保留两边同时出现的帧。

    注意：用视频轨迹自己的检测做索引，而不是逐帧全部框——
    否则某帧只有一座桥时，两条雷达轨迹会同时配到同一个框。

    参数：
        rt / vt  一条雷达轨迹 / 一条视频轨迹（都要有 dets）。
        offset   雷达 t=0 对应的视频秒数（OFFSET_S）。
        fps      视频帧率（FPS）。
        tol      时间对齐容差（帧），默认 SAME_FRAME_TOL。

    返回：
        out 列表，每项其实是 6 元组
        (t 雷达秒, az 雷达方位°, u 视频框中心 px, 对齐到的视频帧号,
         r 雷达距离 m, w 视频框宽 px)。
        上面首行的四元组是历史写法，实际返回 6 项，match() 按下标取。

    判定逻辑要点：
        - 对齐公式 target = round((offset + t) * fps)，再按 d = 0, -tol, +tol
          的顺序试，命中第一个就 break —— 容差是固定顺序，不取最近邻。
        - 只在 vt 自己的 dets 里查（vmap），所以不会跨轨迹抢同一个框。
        - 对不上的雷达帧直接跳过，不插值、不补点。
    """
    vmap = {f: (u, b["box"][2] - b["box"][0]) for f, _, u, b in vt["dets"]}
    out = []
    for f, t, az, m in rt["dets"]:
        target = int(round((offset + t) * fps))
        for d in (0, -tol, tol):
            if target + d in vmap:
                u, w = vmap[target + d]
                out.append((t, az, u, target + d, m.get("r", 0.0), w))
                break
    return out


def match(radar, video, offset, fps):
    """在雷达轨迹和视频轨迹之间做一对一分配，返回选中的配对列表。

    参数：
        radar   radar_tracks() 的返回（overlap 字段由本函数写入）。
        video   video_tracks() 的返回。
        offset  雷达 t=0 对应的视频秒数。
        fps     视频帧率。

    返回：
        mapping 列表，每项是 dict(
            radar_id / video_id,
            rho_az   az(t) 与 u(t) 的 Spearman（同向 / 镜像），
            rho_size r(t) 与 w(t) 的 Spearman（近大远小应为负），
            n        共视帧数，
            tab      pair_table() 的明细，
            vt       对应的视频轨迹 dict)。

    判定逻辑要点（三级，逐级放宽）：
        0. 先按 OVERLAP_MIN 筛掉视频里基本没出现的雷达轨迹（岸线 / 船体 / 别的构筑物），
           全被筛掉时（多半是 offset 错了）退回全部轨迹；再按重合率取前 6 条控组合数。
        1. 第一级（首选）：枚举雷达子集 × 视频排列，要求每个配对
           -rho_size >= MIN_ABS_RHO，且所有配对的 rho_size 同号
           （同一台相机不可能对一座桥近大远小、对另一座反过来）；
           得分 = Σ(-rho_size) + 0.3 × Σ overlap。
        2. 第二级（退化）：第一级无解时改用 |rho_az|，仍要求同号与下限。
        3. 第三级（再退化）：还无解就用 scipy 的 linear_sum_assignment（匈牙利）
           在代价矩阵上求最小代价匹配，代价取 -max(-rho_size, |rho_az| × 0.5)。
        轨迹数 ≤ 6，最坏 720 种排列，所以直接枚举即可。
    """
    # 先筛掉"视频里根本没出现"的雷达轨迹（岸线、船体、别的构筑物）
    vframes = set()
    for vt in video:
        vframes.update(f for f, _, _, _ in vt["dets"])

    # 只保留与视频帧集合重合率 >= OVERLAP_MIN 的轨迹；全被筛掉说明 offset 错了
    used = []
    for rt in radar:
        hit = sum(1 for _, t, _, _ in rt["dets"]
                  if int(round((offset + t) * fps)) in vframes)
        ratio = hit / max(1, len(rt["dets"]))
        rt["overlap"] = ratio
        if ratio >= OVERLAP_MIN:
            used.append(rt)
    if not used:                      # 时间偏移可能不对；退回全部轨迹
        used = radar
    used.sort(key=lambda r: -r["overlap"])
    if len(used) > 6:                 # 控制组合数
        used = used[:6]
    print("参与匹配的雷达轨迹:", [(r["id"], round(r["az"], 1), round(r["overlap"], 2)) for r in used])

    # 1) 逐对（雷达轨迹 × 视频轨迹）算共视表 + 两个 Spearman；帧数不够的直接跳过
    pairs = {}
    for rt in used:
        for vt in video:
            tab = pair_table(rt, vt, offset, fps)
            if len(tab) < MIN_PAIRS:
                continue
            rho_az = spearman([p[1] for p in tab], [p[2] for p in tab])
            # 距离越近框越大 → rho(r, w) 应为负；-rho 越大越可信
            rho_size = spearman([p[4] for p in tab], [p[5] for p in tab])
            pairs[(rt["id"], vt["id"])] = (rho_az, rho_size, tab)
    if not pairs:
        raise SystemExit("没有任何一对轨迹有足够重叠，检查时间偏移 --offset 或检出率")

    # 2) k = 两侧轨迹数的较小者；下面在 k 对 k 的排列空间里搜全局最优
    rids = sorted({k[0] for k in pairs})
    vids = sorted({k[1] for k in pairs})
    k = min(len(rids), len(vids))

    # 约束一：同一台相机不可能对一座桥"近大远小"、对另一座反过来 → rho_size 必须同号
    # 约束二：全片最优 → 枚举"雷达子集 × 视频排列"（轨迹数 ≤6，最坏 720 种）
    best = None
    for rsub in itertools.permutations(rids, k):
        for vsub in itertools.permutations(vids, k):
            assign = list(zip(rsub, vsub))
            vals = [pairs.get((r, v)) for r, v in assign]
            if any(p is None for p in vals):
                continue
            size = [-p[1] for p in vals]          # 越大越好
            if any(s < MIN_ABS_RHO for s in size):
                continue
            if len({np.sign(round(s, 6)) for s in size}) != 1:
                continue
            ov = sum(next(r for r in used if r["id"] == ri)["overlap"] for ri, _ in assign)
            score = sum(size) + 0.3 * ov
            if best is None or score > best[0]:
                best = (score, assign, size)

    if best is None:                      # 退化时回退到方位-水平相关
        for rsub in itertools.permutations(rids, k):
            for vsub in itertools.permutations(vids, k):
                assign = list(zip(rsub, vsub))
                vals = [pairs.get((r, v)) for r, v in assign]
                if any(p is None for p in vals):
                    continue
                mags = [abs(p[0]) for p in vals]
                if any(m < MIN_ABS_RHO for m in mags):
                    continue
                if len({np.sign(round(p[0], 6)) for p in vals}) != 1:
                    continue
                score = sum(mags)
                if best is None or score > best[0]:
                    best = (score, assign, mags)

    if best is None:                      # 再退化回匈牙利
        cost = np.ones((len(rids), len(vids))) * 2.0
        for (ri, vi), (rho_az, rho_size, _) in pairs.items():
            cost[rids.index(ri), vids.index(vi)] = -max(-rho_size, abs(rho_az) * 0.5)
        from scipy.optimize import linear_sum_assignment
        ri_idx, vi_idx = linear_sum_assignment(cost)
        best = (0.0, [(rids[i], vids[j]) for i, j in zip(ri_idx, vi_idx) if cost[i, j] < 0], None)

    # 3) 把选出的 (radar_id, video_id) 展开成带统计量的 dict，供 main() 写 CSV
    mapping = []
    for ri, vi in best[1]:
        if (ri, vi) not in pairs:
            continue
        rho_az, rho_size, tab = pairs[(ri, vi)]
        vt = next(v for v in video if v["id"] == vi)
        mapping.append(dict(radar_id=ri, video_id=vi, rho_az=rho_az, rho_size=rho_size,
                            n=len(tab), tab=tab, vt=vt))
    return mapping


def main():
    """命令行入口：读表 → 关联 → 匹配 → 写 CSV / 叠图 / 报告。

    参数：
        无（全部来自 argparse，默认值就是文件顶部那两段常量，可用命令行覆盖）。

    返回：
        无。产物写到 --out 指定的目录（默认 OUTPUT_DIR = video/match/）。

    判定逻辑要点：
        - 顺序固定：load_radar → load_video → radar_tracks → video_tracks → match，
          前一步的产物（轨迹条数、编号）会直接影响后一步。
        - 叠图用 imencode + tofile 而不是 imwrite：路径含中文 / 长破折号时
          imwrite 会静默失败（见使用说明 §6），别改回去。
        - 报告末尾的 5 条自检只给人看，不参与程序判断。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--radar-csv", default=RADAR_CSV)
    ap.add_argument("--video-csv", default=VIDEO_CSV)
    ap.add_argument("--video", default=INPUT_VIDEO)
    ap.add_argument("--fps", type=float, default=FPS)
    ap.add_argument("--offset", type=float, default=OFFSET_S,
                    help="雷达 t=0 对应的视频秒数（w18 实测 6.05 s）")
    ap.add_argument("--min-score", type=float, default=MIN_SCORE)
    ap.add_argument("--min-span", type=float, default=MIN_SPAN)
    ap.add_argument("--overlay", type=int, default=N_OVERLAY, help="抽几张叠图")
    ap.add_argument("--out", default=OUTPUT_DIR)
    a = ap.parse_args()

    # 1) 读输入：雷达候选 + 视频框（都只读，不动原文件）
    os.makedirs(a.out, exist_ok=True)
    radar_rows = load_radar(a.radar_csv, a.min_score, a.min_span)
    per_frame = load_video(a.video_csv)
    print("雷达候选 %d 个，视频帧 %d 帧" % (len(radar_rows), len(per_frame)))

    # 2) 两侧各自关联轨迹，并把条数 / 方位 / 距离打出来供人核对
    rts = radar_tracks(radar_rows)
    vts = video_tracks(per_frame)
    print("雷达轨迹 %d 条，视频轨迹 %d 条" % (len(rts), len(vts)))
    for tr in rts:
        print("  R%d  az=%7.2f°  r=%5.1f m  %d 帧" % (tr["id"], tr["az"], tr["r"], len(tr["dets"])))
    for tr in vts:
        print("  V%d  u=%7.1f px  %d 帧" % (tr["id"], tr["u"], len(tr["dets"])))

    # 3) 一对一分配（内部三级退化：形状 → 方位 → 匈牙利）
    mapping = match(rts, vts, a.offset, a.fps)

    # 输出映射；一行一条对应，字段顺序见下面的表头
    with open(os.path.join(a.out, "correspondence.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["radar_id", "video_id", "rho_size", "rho_az", "n_pairs",
                     "az_deg", "range_m", "median_w_px"])
        for m in mapping:
            rt = next(r for r in rts if r["id"] == m["radar_id"])
            wr.writerow([m["radar_id"], m["video_id"], round(m["rho_size"], 3),
                         round(m["rho_az"], 3), m["n"], round(rt["az"], 2),
                         round(rt["r"], 1), round(m["vt"]["w"])])

    # 逐帧共视明细：每座桥每个共视帧一行，方便画时间线复核
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["video_frame", "t_radar_s", "radar_id", "az_deg", "video_id",
                     "u_px", "w_px", "r_m"])
        for m in mapping:
            for t, az, u, vf, r, w in m["tab"]:
                wr.writerow([vf, round(t, 2), m["radar_id"], round(az, 2), m["video_id"],
                             round(u, 1), round(w), round(r, 1)])

    # 叠图：把匹配到的那座桥框成红色，其余框灰色，方便肉眼复核；红框 = 该条对应，灰框 = 同帧其它框
    cap = cv2.VideoCapture(a.video)
    overlay_dir = os.path.join(a.out, "overlay")
    os.makedirs(overlay_dir, exist_ok=True)
    n_over = 0
    for m in mapping:
        vmap = {f: b["box"] for f, _, _, b in m["vt"]["dets"]}
        # 均匀抽 a.overlay 张：步长按该桥共视帧数算，避免全落在同一时段
        step = max(1, len(m["tab"]) // max(1, a.overlay))
        for t, az, u, vf, r, w in m["tab"][::step]:
            if n_over >= a.overlay:
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(vf))
            ok, frame = cap.read()
            if not ok:
                continue
            for b in per_frame.get(vf, []):
                x1, y1, x2, y2 = [int(v) for v in b["box"]]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (140, 140, 140), 2)
            if int(vf) in vmap:
                x1, y1, x2, y2 = [int(v) for v in vmap[int(vf)]]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 4)
            cv2.putText(frame, "R%d <-> V%d   az=%.1f  r=%.0fm  w=%.0fpx"
                        % (m["radar_id"], m["video_id"], az, r, w),
                        (30, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
            ok2, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
            if ok2:
                buf.tofile(os.path.join(overlay_dir, "f%06d.jpg" % vf))
            n_over += 1

    # 报告；把结论 + 5 条自检写进 report.txt，同时打印到控制台
    lines = ["雷达桥 <-> 视频桥 对应报告", "=" * 40,
             "雷达: %s" % os.path.basename(a.radar_csv),
             "视频: %s" % os.path.basename(a.video_csv),
             "时间偏移 %.2f s，fps %.1f" % (a.offset, a.fps), ""]
    for m in mapping:
        rt = next(r for r in rts if r["id"] == m["radar_id"])
        lines.append("R%d <-> V%d   rho_size=%+.3f  rho_az=%+.3f  n=%d  az=%.2f°  r=%.1fm  框宽中位 %.0fpx"
                     % (m["radar_id"], m["video_id"], m["rho_size"], m["rho_az"], m["n"],
                        rt["az"], rt["r"], m["vt"]["w"]))
    lines.append("")
    lines.append("自检:")
    lines.append("  1) 映射唯一: %s" % ("是" if len({m['video_id'] for m in mapping}) == len(mapping) else "否"))
    lines.append("  2) rho_size 全部 < -0.3（近大远小成立）: %s"
                 % ("是" if all(m['rho_size'] < -0.3 for m in mapping) else "否"))
    disp = [next(r for r in rts if r["id"] == m["radar_id"])["az"] for m in mapping]
    lines.append("  3) 雷达方位差 > 2°: %s" % ("是" if len(disp) < 2 or abs(disp[0] - disp[1]) > 2 else "否"))
    signs = {np.sign(round(m["rho_size"], 6)) for m in mapping}
    lines.append("  4) rho_size 同号（不会一座近大远小、另一座反过来）: %s" % ("是" if len(signs) <= 1 else "否"))
    lines.append("  5) 叠图 %d 张，看红框是不是同一座桥" % n_over)
    report = "\n".join(lines)
    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)


if __name__ == "__main__":
    main()