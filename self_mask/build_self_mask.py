# -*- coding: utf-8 -*-
"""标定船体自身结构，输出 self_mask.npy（极坐标占用栅格）

原理
----
船体（桅杆、栏杆、顶棚、支架）相对传感器**静止**，所以每一帧都落在相同的
（方位, 距离）格里；真实场景目标随船运动，会在不同格里出现。
按格子统计"被占用的帧数占比"，占比高的格子就是船体自身。

用法
----
    python "self_mask/build_self_mask.py" -i "deskew/data/6666_radar_deskew.csv" \
           -o radar_filter/data/self_mask.npy --rmax 15 --ratio 0.8

    然后在 radar_filter/polar_cluster.py 顶部把 SELF_MASK 指到这个文件（或命令行 --self-mask）。

注意
----
· 采集时船**必须有运动**（前进或转向）。如果船停着不动，背景也静止，
  会被一起判成船体——脚本会在掩膜占比过高时报警。
· 输出是 (NR, NAZ) 的 bool 数组，与 cluster.py 的极坐标栅格严格对齐
  （NAZ/DA/DR 直接从 cluster.py 的常量读，不写死）。
"""
import argparse
import csv
import os
import sys

import numpy as np

# Windows 控制台默认 GBK，打印 ⚠ 会抛 UnicodeEncodeError；这里改成 UTF-8 + 替换
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "cluster"))
try:
    import cluster as C

    DA, DR = float(C.POLAR_DA), float(C.POLAR_DR)
    RMAX = float(C.POLAR_RMAX)
    ZMIN = float(C.POLAR_ZMIN)
except Exception:                       # cluster.py 不在时退回默认值
    DA, DR, RMAX, ZMIN = 0.5, 0.5, 60.0, 0.15

NAZ = max(1, int(round(360.0 / DA)))
NR = max(1, int(np.ceil(RMAX / DR)))

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _path(p):
    """相对路径一律按项目根解析，不依赖 PyCharm 的运行目录（cwd）。"""
    return p if os.path.isabs(p) else os.path.normpath(os.path.join(_ROOT, p))

# ================= 输入 / 输出（改这里） =================
INPUT_CLOUD = _path("deskew/data/6666_radar_deskew.csv")   # 去畸变点云 CSV
OUTPUT_NPY = _path("radar_filter/data/self_mask.npy")           # 输出掩膜（bool, NR×NAZ）

# ================= 可调节参数 =================
R_MAX = 15.0         # 标定范围上限（米）：船体只可能在这个距离内
R_MIN = 1.2          # 标定范围下限（米）
RATIO = 0.5          # 某格被占用帧数占比 >= 它才算船体
WINDOW = 0.1         # 分帧时长（秒）
MAX_FRAMES = 0       # 最多用多少帧，0 = 全部
MAX_FRAC_PTS = 60.0  # 掩膜覆盖近场点数超过该百分比就报警（多半是船没动）


def build(in_csv=INPUT_CLOUD, out_npy=OUTPUT_NPY, r_max=R_MAX, r_min=R_MIN,
          ratio=RATIO, window=WINDOW, max_frames=MAX_FRAMES,
          force=False, verbose=True):
    """标定船体自身结构，输出 (NR, NAZ) 的 bool 掩膜并保存成 .npy。

    原理：船体相对传感器静止 → 每帧都落在相同（方位, 距离）格；
          场景随船移动 → 同一格只偶尔被占用。
    做法：按 window 秒分帧，统计每格"被占用帧数 / 总帧数"，超过 ratio 判为船体。
    返回：0 成功；2 掩膜覆盖比例过高（多半是船没动），加 --force 可强制保存。
    """
    hits = np.zeros((NR, NAZ), np.int32)     # 每格被占用的帧数
    cell_pts = np.zeros((NR, NAZ), np.int64)  # 每格累计点数（只用于打印占比）
    n_frames = 0
    n_pts = 0
    cur = None      # 当前窗号；换窗时 flush 一次
    ai_buf, ri_buf = [], []   # 本窗内已占用的格子（攒起来一次性打点，比逐点写快）

    def flush():
        """结束当前窗：把本窗占用过的格子 hits +1，然后清空缓冲。"""
        nonlocal n_frames, ai_buf, ri_buf
        if cur is None or not ai_buf:
            ai_buf, ri_buf = [], []
            return
        occ = np.zeros((NR, NAZ), bool)
        occ[np.asarray(ri_buf), np.asarray(ai_buf)] = True   # 同一窗内重复命中只算一次
        hits[occ] += 1
        n_frames += 1
        ai_buf, ri_buf = [], []

    rmax_bin = min(NR - 1, int(np.ceil(r_max / DR)))    # r_max 对应的距离格下标

    with open(in_csv, encoding="utf-8-sig", newline="") as fh:
        rd = csv.reader(fh)
        header = next(rd)
        try:
            i_t = header.index("timestamp")
            i_r = header.index("range")
            i_x = header.index("x")
            i_y = header.index("y")
            i_z = header.index("z")
        except ValueError:
            i_t, i_r, i_x, i_y, i_z = 0, 1, 6, 7, 8
        need = max(i_t, i_r, i_x, i_y, i_z)

        for row in rd:
            if len(row) <= need:
                continue
            try:
                t = float(row[i_t])
                r = float(row[i_r])
            except ValueError:
                continue
            n_pts += 1
            if r < r_min or r > r_max:       # 只看近场，远的与船体无关
                continue
            try:
                x = float(row[i_x]); y = float(row[i_y]); z = float(row[i_z])
            except ValueError:
                continue
            if z <= ZMIN:                    # 水面不是船体
                continue
            wid = int(round(t / window))
            if cur is None:
                cur = wid
            elif wid != cur:
                flush()
                cur = wid
                if max_frames and n_frames >= max_frames:
                    break
            ai = min(NAZ - 1, max(0, int((np.degrees(np.arctan2(y, x)) % 360.0) / DA)))
            ri = min(NR - 1, max(0, int(r / DR)))
            ai_buf.append(ai); ri_buf.append(ri)
            cell_pts[ri, ai] += 1
        flush()

    if n_frames == 0:
        raise SystemExit("没有有效帧：检查输入文件与 r_min/r_max")

    frac = hits.astype(np.float32) / n_frames    # 每格被占用的帧数占比
    near = frac[:rmax_bin + 1]
    nz = near[near > 0]
    if verbose and len(nz):
        print("  命中率分布（近场有命中的格）：p50 %.2f  p90 %.2f  p99 %.2f  max %.2f"
              % (np.percentile(nz, 50), np.percentile(nz, 90),
                 np.percentile(nz, 99), nz.max()))
    mask = (frac >= ratio)                   # 占比够高 → 判为船体
    mask[rmax_bin + 1:] = False              # 只保留近场（远处不可能是船体）

    if verbose:
        print("标定：%d 帧，%d 点（近场 %.1f–%.1f m）" % (n_frames, n_pts, r_min, r_max))
        print("  掩膜格子 %d 个 / 近场总格 %d"
              % (int(mask.sum()), int((rmax_bin + 1) * NAZ)))
        tot = int(cell_pts.sum())
        got = int(cell_pts[mask].sum())
        print("  这些格子里的点：%d（近场点占 %.1f%%）"
              % (got, 100.0 * got / max(tot, 1)))
        for lo, hi in [(1.2, 3), (3, 5), (5, 8), (8, 12), (12, 15)]:
            a = min(NR - 1, int(np.ceil(lo / DR))); b = min(NR, int(np.ceil(hi / DR)))
            if b <= a:
                continue
            print("   r %4.1f-%-4.1f m：%d 格有掩膜"
                  % (lo, hi, int(mask[a:b].sum())))

    frac_pts = 100.0 * float(cell_pts[mask].sum()) / max(float(cell_pts.sum()), 1.0)
    if frac_pts > MAX_FRAC_PTS and not force:
        print("\n⚠ 掩膜覆盖了 %.1f%% 的近场点——过高。\n"
              "  多半是采集时船没动，背景也被判成船体。换一段有航行/转向的数据，\n"
              "  或提高 --ratio。确认无误可加 --force。" % frac_pts, file=sys.stderr)
        return 2

    os.makedirs(os.path.dirname(os.path.abspath(out_npy)) or ".", exist_ok=True)
    np.save(out_npy, mask)
    if verbose:
        print("\n已保存: %s  shape=%s  dtype=%s  (%.1f KB)"
              % (out_npy, mask.shape, mask.dtype, os.path.getsize(out_npy) / 1024))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="标定船体自身结构 → self_mask.npy")
    ap.add_argument("-i", "--input", default=INPUT_CLOUD, help="去畸变点云 CSV（默认 %s）" % INPUT_CLOUD)
    ap.add_argument("-o", "--output", default=OUTPUT_NPY,
                    help="输出 npy 路径（默认 %s）" % OUTPUT_NPY)
    ap.add_argument("--rmax", type=float, default=R_MAX, help="只标定这个距离内，默认 %.1f m" % R_MAX)
    ap.add_argument("--rmin", type=float, default=R_MIN, help="近场下限，默认 %.1f m" % R_MIN)
    ap.add_argument("--ratio", type=float, default=RATIO,
                    help="某格被占用的帧数占比超过它才算船体，默认 %.2f" % RATIO)
    ap.add_argument("--window", type=float, default=WINDOW, help="分帧时长，默认 %.2f s" % WINDOW)
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES, help="最多用多少帧，0 = 全部")
    ap.add_argument("--force", action="store_true", help="掩膜占比过高时仍然保存")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.input):
        print("找不到输入: %s" % args.input, file=sys.stderr)
        return 2
    return build(args.input, args.output, r_max=args.rmax, r_min=args.rmin,
                 ratio=args.ratio, window=args.window,
                 max_frames=args.max_frames, force=args.force)


if __name__ == "__main__":
    raise SystemExit(main())