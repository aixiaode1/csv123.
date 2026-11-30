# -*- coding: utf-8 -*-
"""抓包 → 逐帧点云的最小实现，供 viz/render_png.py 使用。

背景：render_png.py 原本写的是 `from pc_lib import inspect, iter_frames`，
但工程里从来没有 pc_lib.py（重命名之前就缺失），所以那个脚本一直 import 失败、
根本跑不出图。这里把那两个函数补齐，容器层直接复用 export/udp_common.py，
不再抄第二份 pcap / pcapng 解析。

输入：.pcap / .pcapng 抓包（Livox Mid-360L 点云 UDP 流）
输出：
    iter_frames(path, frame_ms=100.0, skip=0.0)
        逐帧产出 (idx, t0, xyz, inten, tag)
            idx   帧号，从 0 开始
            t0    该帧第一个点所在包的抓包时间（epoch 秒）
            xyz   (N, 3) float32，单位 m，传感器坐标系（x 前 y 左 z 上）
            inten (N,) float32，设备 A 是 u8 反射率，设备 B 是 float16 dB
            tag   帧标签字符串，本实现恒为 ""（render_png 只解包不使用）
    inspect(path)   只打印抓包结构（包数、点云包数、时间跨度、每帧点数），返回 0

坐标与单位口径和 export/export_radar.py 完全一致：点结构 14 B，
偏移 0/4/8 是 int32 LE 的 x/y/z（毫米），第 13 字节是强度，
设备 B（源端口 57000）把强度当成 float16 而非 u8。
"""
from __future__ import annotations

import os
import struct
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))          # ...\viz
_ROOT = os.path.dirname(_HERE)                              # 工程根
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from export.udp_common import (                             # noqa: E402
    POINT_HEADER_LEN, POINT_STRIDE, POINT_PREFIX, iter_records, udp_of)

MM = 0.001                    # 点坐标原始单位是毫米，乘它换成米
INTENSITY_PORT = 57000        # 这个源端口的点尾是 float16 强度（设备 B），其余按 u8 反射率
DEFAULT_FRAME_MS = 100.0      # 默认帧长：100 ms = Mid-360L 的 10 Hz 一帧


def points_of(payload, sport, keep_zero=False):
    """一条 UDP 载荷 → (xyz, inten, tag)；不是点云载荷时返回 None。

    四道校验与 export_radar.parse_payload 一致（长度 / 魔数 / 自述长度 / 点数域），
    别处端口也可能发等长载荷，所以不能只看长度。
    """
    n = len(payload)
    if n < POINT_HEADER_LEN + POINT_STRIDE:
        return None
    if payload[:3] != POINT_PREFIX:                  # 魔数 00 64 05
        return None
    if struct.unpack_from("<H", payload, 1)[0] != n:  # 偏移 1 的自述长度
        return None
    npts = struct.unpack_from("<H", payload, 5)[0]    # 偏移 5 的点数
    if npts <= 0 or POINT_HEADER_LEN + npts * POINT_STRIDE > n:
        return None

    f16 = str(sport) == str(INTENSITY_PORT)      # 设备 B：强度是 float16
    xs, ys, zs, ii, tt = [], [], [], [], []
    for i in range(npts):
        off = POINT_HEADER_LEN + i * POINT_STRIDE
        xi, yi, zi = struct.unpack_from("<iii", payload, off)   # 毫米
        if not keep_zero and xi == 0 and yi == 0 and zi == 0:
            continue                                             # 空点约占 74%，默认丢
        xs.append(xi * MM)
        ys.append(yi * MM)
        zs.append(zi * MM)
        if f16:                                                  # 2 B float16
            ii.append(struct.unpack_from("<e", payload, off + 12)[0])
            tt.append(0)                                         # f16 版没有 tag 字节
        else:                                                    # 1 B 反射率 + 1 B tag
            ii.append(payload[off + 12])
            tt.append(payload[off + 13])
    if not xs:
        return None
    xyz = np.column_stack([xs, ys, zs]).astype(np.float32)
    return xyz, np.asarray(ii, np.float32), np.asarray(tt, np.uint8)


def iter_frames(path, frame_ms=DEFAULT_FRAME_MS, skip=0.0):
    """按时间窗把点云包成帧，逐帧产出 (idx, t0, xyz, inten, tag)。

    frame_ms 一帧多长（毫秒），skip 跳过开头多少秒；
    帧号按时间窗序号给，某窗一个点都没有就跳过（不产出空帧）。
    """
    frame_s = max(1e-3, frame_ms / 1000.0)   # 防 0 或负数
    t_first = None       # 全片第一个点云包的时间，作为 0 点
    idx = -1             # 当前窗号
    acc = []             # 本窗已收的点云块
    inten = []
    t_win = None         # 当前窗的起点时间

    def emit(i, t0, blocks, ints):
        """把本窗攒下的块拼成一帧。"""
        xyz = np.concatenate(blocks) if len(blocks) > 1 else blocks[0]
        it = np.concatenate(ints) if len(ints) > 1 else ints[0]
        return i, t0, xyz, it, ""

    for ts, linktype, frame in iter_records(path):
        info = udp_of(frame, linktype)
        if info is None:                     # 非 UDP
            continue
        _src, sport, _dst, _dport, payload = info
        got = points_of(payload, sport)
        if got is None:                      # 不是点云
            continue
        if t_first is None:
            t_first = ts
        rel = ts - t_first
        if rel < skip:                       # 还没到起点
            continue
        win = int(rel // frame_s)
        if t_win is None:
            t_win = win
        elif win != t_win:                   # 换窗：先把上一窗吐出去
            if acc:
                yield emit(idx, t_win, acc, inten)
            acc, inten = [], []
            t_win = win
        idx = win
        acc.append(got[0])
        inten.append(got[1])

    if acc:                                  # 收尾：最后一窗
        yield emit(idx, t_win, acc, inten)


def inspect(path):
    """打印抓包结构：总包数、点云包数、时间跨度、每帧点数分布；返回 0。

    出图前先跑这个，能确认"文件里到底有没有点"，免得 --count 跑完才发现是空的。
    """
    t_first = t_last = None
    n_pkt = n_pts_pkt = n_points = 0
    per_frame = []
    frame_s = DEFAULT_FRAME_MS / 1000.0
    t_win = None
    count = 0

    for ts, linktype, frame in iter_records(path):
        n_pkt += 1
        info = udp_of(frame, linktype)
        if info is None:
            continue
        _src, sport, _dst, _dport, payload = info
        got = points_of(payload, sport)
        if got is None:
            continue
        n_pts_pkt += 1
        n_points += len(got[0])
        if t_first is None:
            t_first = ts
        t_last = ts
        win = int((ts - t_first) // frame_s)
        if t_win is None:
            t_win = win
        elif win != t_win:
            per_frame.append(count)          # 上一窗的点数
            count = 0
            t_win = win
        count += len(got[0])

    if count:
        per_frame.append(count)

    print("抓包: %s" % os.path.basename(path))
    print("  UDP 包 %d 个，其中点云包 %d 个，点 %d 个" % (n_pkt, n_pts_pkt, n_points))
    if t_first is not None:
        print("  时间跨度 %.2f s（%.6f → %.6f）" % (t_last - t_first, t_first, t_last))
    if per_frame:
        a = np.asarray(per_frame)
        print("  帧数 %d，每帧点数 中位 %d / 最小 %d / 最大 %d"
              % (len(a), int(np.median(a)), int(a.min()), int(a.max())))
    if not n_points:
        print("  ⚠ 一个点都没有：确认端口/链路类型，或换 --inspect 之外的抓包", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(inspect(sys.argv[1] if len(sys.argv) > 1 else ""))