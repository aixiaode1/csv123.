# -*- coding: utf-8 -*-
"""背景过滤命令行：点云 CSV → 每点带 label 的 CSV

    python radar_filter/radar_filter.py                                  # 用文件顶部 INPUT_CSV / OUTPUT_CSV
    python radar_filter/radar_filter.py -i "raw_data/LIDAR/6666_radar.csv" --water-z 0
    python radar_filter/radar_filter.py --max-frames 300 -o "radar_filter/data/6666_bg.csv"

输出列 timestamp,x,y,z,label，label 含义见 background_filter.LAB_NAME：
    0 保留（水面以上、规格以内，但不是桥）
    1 桥面 —— 只有带上 --bridge-csv 时才会出现
    2 水面层
    3 规格外（斜距/仰角超出 Mid-360L）
    4 水面以下

本命令只做前三层（规格门限 / 水面 / 分层）。要判桥请用
object_detection/radar_bridge.py，它会把检出结果一并写进 label。
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

# Windows 控制台默认 GBK，箭头/中文符号打印会崩；这里改成 UTF-8 + 替换
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_HERE)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from radar_filter import background_filter as bf                     # noqa: E402

# ================= 输入 / 输出（改这里） =================
INPUT_CSV = bf.INPUT_CSV
OUTPUT_CSV = bf._path("radar_filter/data/背景过滤.csv")


def main():
    """逐帧做前三层背景过滤，把每点的 label 追加写进 CSV。

    流程：
      ① iter_frames 按时间窗把点云成帧（P0 = N×3 的 xyz）
      ② resolve_water 定水面高度：命令行给 > 文件常量 > 每帧自动推断 > 全局中位
      ③ 每帧：规格门限 → 切水面层 → 标 label（0/2/3/4，判桥的 1 不在这里出）
      ④ 追加模式写 CSV（mode="a"），只在第一帧写表头
      ⑤ 结束时按 label 统计占比，打印保留率
    """
    ap = argparse.ArgumentParser(description="背景过滤（点级 label）")
    ap.add_argument("-i", "--input", default=INPUT_CSV)
    ap.add_argument("-o", "--output", default=OUTPUT_CSV)
    ap.add_argument("--max-frames", type=int, default=0, help="最多处理多少帧，0=全部")
    ap.add_argument("--water-z", type=float, default=None,
                    help="水面绝对高度（米）。不给就用文件顶部 WATER_Z；"
                         "WATER_Z=None 时按近场吃水线自动推断，推断不出来会报错")
    a = ap.parse_args()

    print("输入:", a.input)
    print("规格: 仰角[%.0f,%.0f]° 斜距[%.0f,%.0f] m，只保留水面以上 %.1f m"
          % (bf.ELEV_MIN, bf.ELEV_MAX, bf.R_MIN, bf.R_MAX, bf.FREE_H))

    gen = bf.iter_frames(a.input, a.max_frames)          # 生成器：(时间, N×3 点)
    water_fixed, gen, med = bf.resolve_water(gen, a.water_z)  # 可能要用第一帧估水面，所以返回新的 gen

    os.makedirs(os.path.dirname(a.output), exist_ok=True)
    stat = np.zeros(5, np.int64)      # 各 label 的点数统计
    nframe = 0
    t0 = None
    wrote = False                     # 第一帧才写表头

    for t, P0 in gen:
        nframe += 1
        if t0 is None:
            t0 = t
        # 水位优先级：命令行/常量 > 本帧自动推断 > 全局中位数
        wz = water_fixed if water_fixed is not None else (
            bf.water_height(P0)[0] if bf.water_height(P0)[0] is not None else med)

        m_gate = bf.gate_mask(P0)                        # 规格内的点（bool 掩膜）
        pts = P0[m_gate]
        _, _, m_high = bf.split_layers(pts, wz)          # 规格内再切"水面以上"
        # label_points 需要原始索引，所以把 mask 转回下标再传
        lab = bf.label_points(P0, m_gate, wz, np.where(m_gate)[0][np.where(m_high)[0]])

        for k in range(5):
            stat[k] += int((lab == k).sum())
        # 追加写：大文件不占内存；header 只在第一帧写
        pd.DataFrame({"timestamp": t, "x": P0[:, 0], "y": P0[:, 1],
                      "z": P0[:, 2], "label": lab}).to_csv(
            a.output, index=False, mode="a", header=not wrote, encoding="utf-8")
        wrote = True

        if nframe % 50 == 0:                             # 每 50 帧报一次进度
            print("  第 %d 帧  t=%.1f s  点数 %d" % (nframe, t - t0, len(P0)))

    tot = int(stat.sum())
    print("\n处理 %d 帧，共 %d 点" % (nframe, tot))
    if tot:
        for k in range(5):
            n = int(stat[k])
            print("  %-6s %10d  %5.1f%%" % (bf.LAB_NAME[k], n, 100.0 * n / tot))
        kept = int(stat[bf.LAB_KEEP] + stat[bf.LAB_BRIDGE])   # 保留 = 普通点 + 桥面点
        print("  → 保留率 %.1f%%" % (100.0 * kept / tot))
    print("输出 → %s" % a.output)


if __name__ == "__main__":
    main()