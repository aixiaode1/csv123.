# -*- coding: utf-8 -*-
"""路线 A：沿用 yolo 项目 4_track.py 的轨道表（含 track_id / wallclock），规范化后落到本目录。

    python object_detection/video_track/track_from_yolo.py

为什么单列一条路：
    4_track.py 已经把两座结构用 ByteTrack 分开了 ID，直接拿来对应最稳；
    缺点是它依赖 yolo 项目里的视频与权重路径。

输入输出见下面两段常量；轨迹表格式统一为：
    frame,time_s,track_id,label,conf,x1,y1,x2,y2
"""
import argparse
import csv
import os
import sys
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # object_detection/video_track
_ROOT = os.path.dirname(os.path.dirname(_HERE))             # 项目根

# ================= 输入 / 输出（改这里） =================
INPUT_TRACK_CSV = os.path.join(_ROOT, "yolo", "yolo", "runs", "track_v2.csv")
OUTPUT_CSV = os.path.join(_HERE, "out", "track.csv")

# ================= 可调参数（改这里） =================
MIN_ROWS_PER_TRACK = 10     # 少于该帧数的 track 丢掉（碎片）
FPS = 15.0

REQUIRED = ["frame", "time_s", "track_id", "label", "conf", "x1", "y1", "x2", "y2"]


def main():
    """读 yolo 的轨道表 → 列校验 → 丢碎片 → 统一格式写出，并打印每条 track 的概况。

    步骤：
      ① 检查必需列是否齐全（缺列直接报错，别让下游拿到半截数据）
      ② 按 track_id 统计行数，少于 --min-rows 的整条丢掉（这些是桥进出画面时的碎片）
      ③ 按 (时间, track_id) 排序后写出，保证下游能直接按顺序取首尾时间
      ④ 打印每条 track 的帧数、时间范围、框宽范围，方便肉眼判断哪条是桥
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("-i", "--input", default=INPUT_TRACK_CSV)      # 源轨道表（yolo 项目产出）
    ap.add_argument("-o", "--out", default=OUTPUT_CSV)             # 本目录 out/track.csv
    ap.add_argument("--min-rows", type=int, default=MIN_ROWS_PER_TRACK)  # 碎片阈值
    a = ap.parse_args()

    if not os.path.exists(a.input):
        raise SystemExit("找不到轨道表: %s\n先跑 yolo\\yolo\\4_track.py" % a.input)

    with open(a.input, "r", encoding="utf-8-sig") as f:            # utf-8-sig：兼容带 BOM 的表
        rd = csv.DictReader(f)
        missing = [c for c in REQUIRED if c not in (rd.fieldnames or [])]
        if missing:
            raise SystemExit("轨道表缺列: %s（实际列: %s）" % (missing, rd.fieldnames))
        rows = list(rd)

    cnt = Counter(r["track_id"] for r in rows)                     # 每条 track 有多少帧
    keep = [r for r in rows if cnt[r["track_id"]] >= a.min_rows]   # 丢碎片 track
    keep.sort(key=lambda r: (float(r["time_s"]), r["track_id"]))   # 时间升序，同帧按 id

    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(REQUIRED)                                      # 表头固定为 REQUIRED 顺序
        for r in keep:
            wr.writerow([r["frame"], r["time_s"], r["track_id"], r["label"], r["conf"],
                         r["x1"], r["y1"], r["x2"], r["y2"]])

    # ——— 下面只是打印统计，方便人工确认哪条 track 是桥 ———
    kept = Counter(r["track_id"] for r in keep)
    ts = [float(r["time_s"]) for r in keep]
    print("输入 %s：%d 行 / %d 条 track" % (os.path.basename(a.input), len(rows), len(cnt)))
    print("保留 %d 行 / %d 条（>= %d 帧），时间 %.1f–%.1f s"
          % (len(keep), len(kept), a.min_rows, min(ts) if ts else 0, max(ts) if ts else 0))
    for tid, n in kept.most_common():
        sub = [r for r in keep if r["track_id"] == tid]
        w = [float(r["x2"]) - float(r["x1"]) for r in sub]
        print("  track %-3s  %4d 帧  %.1f–%.1f s  框宽 %.0f–%.0f px"
              % (tid, n, float(sub[0]["time_s"]), float(sub[-1]["time_s"]), min(w), max(w)))
    print("输出: %s" % a.out)
    print("下一步: python object_detection/finalize_match.py")


if __name__ == "__main__":
    main()