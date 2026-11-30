# -*- coding: utf-8 -*-
"""对应结果的独立体检：不重新算对应，只检查产物之间自洽不自洽。

    python object_detection/match_check.py

检查项（都是"读文件 + 交叉核对"，不依赖任何匹配逻辑）：
    1. per_frame.csv 的行数与帧数、时间是否单调、框坐标是否在画面内
    2. correspondence.csv 里写的 track 链，是否都能在 track.csv 里找到
    3. correspondence 的时间范围，是否与 per_frame 里该结构的首末帧一致
    4. 每个结构的框宽统计（中位/最大），与叠图上看到的是否对得上
    5. track.csv 里有没有"从没被任何结构用到"的 track（可能是漏配）
"""
import csv
import os
import sys
from collections import defaultdict

import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ================= 输入（改这里） =================
TRACK_CSV = os.path.join(_ROOT, "object_detection", "video_track", "out", "track.csv")
MATCH_DIR = os.path.join(_ROOT, "object_detection", "video", "match")

# ================= 可调参数（改这里） =================
FPS = 15.0            # 视频帧率，用于 frame ↔ 秒
FRAME_W = 1920        # 画面宽，检查框是否越界
FRAME_H = 1080        # 画面高
TOL_S = 2.0           # correspondence 与 per_frame 的时间范围允许差多少秒


def read_csv(path):
    """按 utf-8-sig 读 CSV，返回 dict 列表（兼容带 BOM 的表）。"""
    with open(path, "r", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def _group(rows):
    """按 video_struct 分组，保持原顺序。"""
    out = defaultdict(list)
    for r in rows:
        out[r["video_struct"]].append(r)
    return out


def main():
    tracks = read_csv(TRACK_CSV)
    corr = read_csv(os.path.join(MATCH_DIR, "correspondence.csv"))
    rows = read_csv(os.path.join(MATCH_DIR, "per_frame.csv"))
    print("轨道 %d 行 / 对应 %d 条 / 逐帧 %d 行" % (len(tracks), len(corr), len(rows)))

    ok = True

    # ① per_frame：按结构分组后时间单调（整表是按结构分块写的，全局不一定有序）、框不越界
    frames = [int(r["frame"]) for r in rows]
    mono = True
    for st, grp in _group(rows).items():
        g = [float(r["time_s"]) for r in grp]
        if any(b < a for a, b in zip(g, g[1:])):
            mono = False
    oob = sum(1 for r in rows
              if not (-1 <= float(r["x1"]) < float(r["x2"]) <= FRAME_W + 1
                      and -1 <= float(r["y1"]) < float(r["y2"]) <= FRAME_H + 1))
    print("  [1] 帧数 %d（去重后 %d），各结构时间单调 %s，越界框 %d"
          % (len(frames), len(set(frames)), "是" if mono else "否", oob))
    ok &= mono and oob == 0

    # ② correspondence 里的 track 是否都存在于 track.csv
    have = {r["track_id"] for r in tracks}
    missing = []
    for c in corr:
        for tid in c["track_ids"].split(","):
            if tid.strip() and tid.strip() not in have:
                missing.append((c["video_struct"], tid))
    print("  [2] 引用了不存在的 track: %s" % (missing or "无"))
    ok &= not missing

    # ③ correspondence 的时间范围 vs per_frame 的首末帧
    by_struct = defaultdict(list)
    for r in rows:
        by_struct[r["video_struct"]].append(float(r["time_s"]))
    for c in corr:
        ts = by_struct.get(c["video_struct"], [])
        if not ts:
            print("  [3] %s 在 per_frame 里没有记录" % c["video_struct"])
            ok = False
            continue
        d0 = abs(min(ts) - float(c["t_start_s"]))
        d1 = abs(max(ts) - float(c["t_end_s"]))
        flag = "OK" if (d0 <= TOL_S and d1 <= TOL_S) else "不一致"
        print("  [3] %-16s 表里 %.1f–%.1f s，明细 %.1f–%.1f s  %s"
              % (c["video_struct"], float(c["t_start_s"]), float(c["t_end_s"]),
                 min(ts), max(ts), flag))
        ok &= flag == "OK"

    # ④ 每个结构的框宽统计
    for c in corr:
        w = [float(r["x2"]) - float(r["x1"]) for r in rows if r["video_struct"] == c["video_struct"]]
        if w:
            print("  [4] %-16s 框宽 中位 %.0f px，范围 %.0f–%.0f px"
                  % (c["video_struct"], float(np.median(w)), min(w), max(w)))

    # ⑤ 没被任何结构用到的 track
    used = set()
    for c in corr:
        used.update(t.strip() for t in c["track_ids"].split(",") if t.strip())
    unused = sorted(have - used, key=lambda x: int(x) if x.isdigit() else 0)
    print("  [5] 未参与对应的 track: %s" % (",".join(unused) or "无"))

    print("\n结论: %s" % ("全部自洽" if ok else "有不一致项，见上面标出的行"))


if __name__ == "__main__":
    main()