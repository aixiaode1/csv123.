# -*- coding: utf-8 -*-
"""全局配置 —— 所有路径和可调参数集中在这里，改这一处就够。

目录约定：
    frames/          抽出来的帧（带 frames_index.csv 记录帧号与时间）
    labels_raw/      X-AnyLabeling 存的 json（文件名必须和图片同名）
    dataset_all/     所有数据集（dataset/ 自动生成、dataset_mix 混合、_dataset_v2 对照）
    runs/            推理、追踪的输出（视频、CSV）

注意：cv2 在中文/特殊字符路径下写图写视频会静默失败，所以
      RUNS_DIR 默认放在纯 ASCII 的 C:\\yolo_runs，跑完自动拷回 runs/。

各脚本（1~5）顶部都有自己的「输入 / 输出路径」区块，默认取这里的值；
要单独给某一步换路径，直接改那个脚本顶部的几行即可。
"""
import os

_ROOT = os.path.dirname(os.path.abspath(__file__))

# ================= 输入 / 输出路径（先改这里） =================
# 输入视频 + 第 0 帧墙钟时间（对雷达用）
VIDEO = r"E:\work\nzy\yolo\video\K21407651_1_20231206T160543Z_20231206T161052Z.mp4"
VIDEO_START = "2023-12-06 16:05:43"
# 目录
FRAMES_DIR = os.path.join(_ROOT, "frames")        # 抽出来的帧
LABEL_DIR = os.path.join(_ROOT, "labels_raw")     # X-AnyLabeling 的 json
DATASET_DIR = os.path.join(_ROOT, "dataset_all", "dataset")   # 自动生成的 YOLO 数据集
RUNS_DIR = os.path.join(_ROOT, "runs")            # 推理/追踪输出
# cv2 写视频必须用 ASCII 路径，先写这里再拷回来
ASCII_RUN_DIR = r"C:\yolo_runs"

# ================= 可调节参数：抽帧 =================
EXTRACT_EVERY = 100       # 每 N 帧抽一张。15 fps 下 10 → 1.5 张/秒，全片约 465 张
EXTRACT_START = 0         # 起始帧号（含）
EXTRACT_END = 0           # 结束帧号（不含），0 = 到片尾
JPEG_QUALITY = 92

# ================= 可调节参数：类别 =================
# 单类。以后要加「桥墩」「桥洞」就在这里加，顺序即 label id
CLASS_NAMES = ["bridge"]

# ================= 可调节参数：训练 =================
MODEL = "yolo11s.pt"     # 4070 12 GB 够用；显存紧张就换 yolo11n.pt
IMGSZ = 640
EPOCHS = 100
BATCH = 16
PATIENCE = 30            # 这么多轮没提升就早停
WORKERS = 8
DEVICE = 0               # 0 = 第一块 GPU；没 GPU 写 "cpu"
VAL_RATIO = 0.2
SEED = 0

# ================= 可调节参数：推理 / 追踪 =================
# 3_train.py 训完会把 best.pt 拷到 runs/，这里优先用它；
# 原来的 C:\yolo_runs\train\weights\best.pt 只作为训练现场的副本保留。
WEIGHTS = os.path.join(RUNS_DIR, "best.pt")
TRACKER = "bytetrack.yaml"   # 也可换 botsort.yaml
CONF = 0.25
IOU = 0.5
TRACK_VIDEO = True           # 是否输出带框的视频
TRACK_CSV = True             # 是否输出逐帧结果表


def ensure_dirs():
    for d in (FRAMES_DIR, LABEL_DIR, DATASET_DIR, RUNS_DIR):
        os.makedirs(d, exist_ok=True)


def ascii_path(p):
    """把任意路径转成纯 ASCII 的短路径；做不到就返回原路径。"""
    try:
        import ctypes
        buf = ctypes.create_unicode_buffer(1024)
        n = ctypes.windll.kernel32.GetShortPathNameW(p, buf, 1024)
        if 0 < n < 1024:
            return buf.value
    except Exception:
        pass
    return p