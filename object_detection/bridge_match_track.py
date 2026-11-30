# -*- coding: utf-8 -*-
"""雷达桥 ↔ 视频桥 对应（用 yolo 项目 4_track.py 的逐帧轨道表，不再自己跟踪）。

    python object_detection/bridge_match_track.py
    python object_detection/bridge_match_track.py --offset 6.05

为什么另起一个脚本：
    yolo/runs/track_v2.csv 里已经用 ByteTrack 分好了 track_id（含 wallclock），
    直接用它比在检测框上重新关联稳，也不会把"上弦/下弦"拆成两条轨迹。

判据（都不用外参）：
    1. 消失顺序  视频里先消失的结构，雷达里也应先消失（360° 雷达更晚）
    2. 近大远小  r 越小框越大，rho(r, w) 应显著为负
    3. 左右顺序  az 小 ↔ u 小（或统一反过来，不能一座一个方向）

------------------------------- 输入 -------------------------------------
三样输入，全部只读；雷达侧的门限不在这里改，直接复用 bridge_match：

    1. TRACK_CSV  yolo/yolo/runs/track_v2.csv
       yolo 项目 4_track.py 用 ByteTrack 跑出来的逐帧轨道表。
       一行 = 某帧的某个框；只用 track_id / time_s / x1 / y1 / x2 / y2 / conf，
       坐标是 1920×1080 画面上的像素。track_id 由上游给，本脚本不再自己跟踪。
    2. RADAR_CSV  object_detection/data/w18_bridge_full.csv
       雷达桥候选表（radar_bridge.py --mode cluster 的产物）。
       读表 / 关联 / Spearman 全部走 bridge_match 的 bm.load_radar /
       bm.radar_tracks / bm.spearman，所以 MIN_SCORE / MIN_SPAN / RADAR_* 这些
       门限只在 bridge_match.py 顶部那两段常量里改，本文件没有第二份。
    3. 视频本身不读：本脚本不画叠图，叠图看 finalize_match.py 的产物。

------------------------------- 输出 -------------------------------------
全部写到 OUT_DIR（默认 object_detection/video/match/）：

    correspondence.csv  一行一条视频链 ↔ 雷达轨迹：
                        video_chain, track_ids, radar_id, rho_size, rho_az,
                        n_pairs, az_deg, range_m, video_u, video_w
    per_frame.csv       逐帧共视明细：video_frame, time_s, radar_id,
                        video_chain, track_id, u_px, w_px, r_m
    report.txt          上面的结论 + 4 条自检
    注意：文件名和 finalize_match.py / bridge_match.py 完全一样，后跑的覆盖先跑的。

------------------------------ 在流水线里的位置 ------------------------------
    ①  radar_bridge.py                 雷达点云 → data/w18_bridge_full.csv
    ①' yolo 4_track.py                 YOLO + ByteTrack → yolo/runs/track_v2.csv
    ②A video_track/track_from_yolo.py  规范化轨道表 → video_track/out/track.csv
    ③ 对应这一步有三条实现：
        a) bridge_match.py        自己关联轨迹，再用 Spearman 打分分配
        b) bridge_match_track.py  本文件：直接吃 ByteTrack 的 track_id，
                                  先串链（build_chains）再枚举分配
        c) finalize_match.py      按 STRUCTS 人工写死的映射（最终采用）

本脚本是 b 路线：比 a 稳（不用在检测框上重新关联，也不会把同一座桥的
上弦 / 下弦拆成两条轨迹），但判据比 a 更依赖目标在动，见下面的局限。

------------------------------ 已知局限 ------------------------------
    1. 近大远小（判据 2）在这段数据上不成立：w18 全程相机 / 雷达基本不动，
       同一座桥的 range 在 30 s 内标准差 < 1 m，视频框宽也只是 1329 → 1405 px
       的缓慢漂移（+6%），于是 rho(r, w) 的分母方差 ≈ 0，算出来是噪声，
       |rho| 常常够不到 MIN_SIZE_RHO，枚举会直接判无解。
    2. 左右顺序（判据 3）没有区分力：场景里只有 2 个结构，k = 2 时两种排列
       都顺序一致；本脚本只把它当同号前提用（打分里没给它权重）。
    3. 消失顺序（判据 1）也不干净：视频里桥的 track 到 248 s 就结束了，
       而视频总长 309 s、雷达整段都在观测 —— 这多半是桥滑出画面 / 被遮挡，
       不是结构消失；两个 t_end 差几十秒，argsort 比的其实是先出画顺序，
       所以它只当 +0.5 的加分项，不是硬约束。
    4. ByteTrack 会把同一座钢桁架桥的上弦 / 下弦拆成不同 track_id；
       build_chains() 只按时间间隔 + 框宽比串链，两条同时存在的弦不会合并，
       于是出现一条真实桥 ↔ 两条视频链，而分配假设是严格一对一。
    5. 与 bridge_match.py / finalize_match.py 共用 OUT_DIR 和同名文件，
       脚本里没有隔离输出目录，先后跑会互相覆盖。
    6. per_frame.csv 的 track_id 列曾恒为空（load_tracks() 没把上游 track_id 存进点字典）；
       现已在该函数里补上 track_id 键，这一列会正常写出，可用来追某帧属于哪条 ByteTrack 轨道。
    7. OFFSET_S 同为硬编码实测值（6.05 s），换视频段必须重标。

结论：留作参考实现；正式对应关系用 finalize_match.py 的 STRUCTS。
"""
import argparse
import csv
import itertools
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from object_detection import bridge_match as bm

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # 工程根目录（本文件在 object_detection/ 下一层，所以要 dirname 两次）
_VIDEO = os.path.join(_ROOT, "object_detection", "video")  # 视频侧产物根目录

# ================= 输入 / 输出（改这里） =================
TRACK_CSV = os.path.join(_ROOT, "yolo", "yolo", "runs", "track_v2.csv")  # ByteTrack 轨道表；yolo 4_track.py 的产物；列含 track_id / time_s / x1..y2 / conf
RADAR_CSV = os.path.join(_ROOT, "object_detection", "data", "w18_bridge_full.csv")  # 雷达桥候选表；与 bridge_match.py 读的是同一份，别改成两份不同文件
OUT_DIR = os.path.join(_VIDEO, "match")  # 输出目录；与 bridge_match.py / finalize_match.py 相同，会互相覆盖

# ================= 可调参数（改这里） =================
OFFSET_S = 6.05       # 雷达 t=0 对应的视频秒数；单位 s；典型值 6.05（= 第 91 帧 / 15 fps）
FPS = 15.0            # 视频帧率；单位 fps；典型值 15.0（本段 4,642 帧 ≈ 309 s）
CHAIN_GAP_S = 3.0     # 两条 track 间隔小于它、且框宽接近 → 认作同一个结构（ByteTrack 换 ID）；单位 s；典型值 3.0
CHAIN_W_RATIO = 0.85  # 后一条的首宽 / 前一条的末宽 落在 [r, 1/r] 内；无量纲比例；典型值 0.85（允许 ±15%）
MIN_OVERLAP = 40      # 与雷达轨迹至少共视多少帧才评估；单位 帧；典型值 40（视频 15 fps，40 帧 ≈ 2.7 s）
MIN_SIZE_RHO = 0.3    # |rho(r,w)| 下限；无量纲 |rho| 0~1；典型值 0.3


def load_tracks(path):
    """读 ByteTrack 轨道表，按 track_id 分组并按时间排序。

    参数：
        path  track_v2.csv 路径（UTF-8 with BOM）。

    返回：
        dict，key = track_id 字符串（原样保留，如 1 / 52 / 72），
        value = 该 track 的观测列表，每项是
                dict(t=秒, x1/x2/y1/y2=像素, conf=置信度)，按 t 升序。

    判定逻辑要点：
        - track_id 不转 int：后面写 CSV、拼报告都直接用它，保持与上游一致；
        - 这里不做任何过滤（短碎片在 build_chains() 里才按 len >= 10 丢）；
        - 也不做坐标换算，u / w 到用的时候再算（见 build_chains 里的 u、w）。
    """
    per = defaultdict(list)
    with open(path, "r", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            per[r["track_id"]].append(dict(
                track_id=r["track_id"],                       # 逐帧明细要输出这一列，带上省的到用的时候再回查
                t=float(r["time_s"]), x1=float(r["x1"]), x2=float(r["x2"]),
                y1=float(r["y1"]), y2=float(r["y2"]), conf=float(r["conf"])))
    for v in per.values():
        v.sort(key=lambda d: d["t"])
    return per


def build_chains(per, gap_s=CHAIN_GAP_S, ratio=CHAIN_W_RATIO):
    """把 ByteTrack 断开的 ID 串成"同一个结构"的长链。

    参数：
        per    load_tracks() 的返回（{track_id: [点, ...]}）。
        gap_s  两条 track 的时间间隔上限（s），默认 CHAIN_GAP_S。
        ratio  框宽比容差，默认 CHAIN_W_RATIO：后一条首宽 / 前一条末宽
               必须落在 [ratio, 1/ratio] 内。

    返回：
        chains 列表，每条是 dict(
            id     1..N（按 t0 升序编号），
            tracks 该链包含的 [(track_id, 点列表), ...]，
            pts    所有点按 t 合并后的列表（后面的共视统计用这个），
            ids    该链的 track_id 列表（写报告用），
            t0/t1  首末时刻（s），
            w      框宽中位数（px），
            u      框中心 u 中位数（px））。

    判定逻辑要点：
        - 只用时间相邻 + 框宽接近两个条件，不看 u：同一座桥换 ID 时位置会跳
          （桥很长），但宽度是连续的，所以拿宽度当主线索。
        - 只和每条链的最后一条 track 比，所以链是单向生长的，不能回头并。
        - len(v) >= 10 的碎片在这里、并且在串链之前就被丢掉。
        - 两个结构若同时可见（间隔 <= gap_s 恰好成立）也会被错误串到一起，
          这是已知缺陷（上弦 / 下弦就会这样）。
    """
    tracks = [(tid, v) for tid, v in per.items() if len(v) >= 10]
    tracks.sort(key=lambda kv: kv[1][0]["t"])
    chains = []
    for tid, v in tracks:
        w0 = v[0]["x2"] - v[0]["x1"]
        placed = False
        for ch in chains:
            last = ch["tracks"][-1][1][-1]
            wl = last["x2"] - last["x1"]
            if v[0]["t"] - last["t"] <= gap_s and ratio <= w0 / max(1.0, wl) <= 1 / ratio:
                ch["tracks"].append((tid, v))
                placed = True
                break
        if not placed:
            chains.append(dict(tracks=[(tid, v)]))
    for i, ch in enumerate(chains):
        ch["id"] = i + 1
        pts = [p for _, v in ch["tracks"] for p in v]
        pts.sort(key=lambda d: d["t"])
        ch["pts"] = pts
        ch["ids"] = [tid for tid, _ in ch["tracks"]]
        ch["t0"] = pts[0]["t"]
        ch["t1"] = pts[-1]["t"]
        ch["w"] = float(np.median([p["x2"] - p["x1"] for p in pts]))
        ch["u"] = float(np.median([(p["x1"] + p["x2"]) / 2 for p in pts]))
    chains.sort(key=lambda c: c["t0"])
    return chains


def main():
    """命令行入口：读轨道表 → 串链 → 共视矩阵 → 枚举选配 → 写 CSV / 报告。

    参数：
        无（全部来自 argparse，默认值取文件顶部常量）。

    返回：
        无。产物写到 --out（默认 OUT_DIR）。

    判定逻辑要点：
        - 雷达侧完全复用 bridge_match：bm.load_radar + bm.radar_tracks，
          所以轨迹编号、az / r 的定义与 bridge_match.py 完全一致。
        - 共视矩阵先算全量，再在枚举里查表；表里没有的组合直接跳过。
        - 打分 = Σ(-rho_size) + 0.5 ×（消失顺序是否一致），
          顺序一致是加分项而不是硬约束。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", default=TRACK_CSV)
    ap.add_argument("--radar-csv", default=RADAR_CSV)
    ap.add_argument("--offset", type=float, default=OFFSET_S)
    ap.add_argument("--out", default=OUT_DIR)
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    chains = build_chains(load_tracks(a.tracks))
    rts = bm.radar_tracks(bm.load_radar(a.radar_csv, bm.MIN_SCORE, bm.MIN_SPAN))

    print("视频结构链 %d 条：" % len(chains))
    for c in chains:
        print("  C%d  track %s  %.1f–%.1f s  u=%.0f  w=%.0f  %d 帧"
              % (c["id"], ",".join(c["ids"]), c["t0"], c["t1"], c["u"], c["w"], len(c["pts"])))
    print("雷达轨迹 %d 条：" % len(rts))
    for r in rts:
        print("  R%d  az=%.1f°  r=%.1f m  %d 帧" % (r["id"], r["az"], r["r"], len(r["dets"])))

    # 每个 (链, 雷达轨迹) 的共视统计
    table = {}
    for c in chains:
        # 时间对齐：视频帧号 = round(t * FPS)，雷达帧号 = round((t + offset) * FPS)，
        # 只有两边都有的帧才算共视，帧号相同的才配对
        vmap = {int(round(p["t"] * FPS)): p for p in c["pts"]}
        for rt in rts:
            rmap = {int(round((t + a.offset) * FPS)): m for _, t, _, m in rt["dets"]}
            com = [(rmap[f]["r"], p["x2"] - p["x1"], rmap[f]["az"], (p["x1"] + p["x2"]) / 2)
                   for f, p in vmap.items() if f in rmap]
            if len(com) < MIN_OVERLAP:
                continue
            rr = np.array([x[0] for x in com])
            ww = np.array([x[1] for x in com])
            az = np.array([x[2] for x in com])
            uu = np.array([x[3] for x in com])
            table[(c["id"], rt["id"])] = dict(
                n=len(com), rho_size=bm.spearman(rr, ww), rho_az=bm.spearman(az, uu),
                med_r=float(np.median(rr)), med_w=float(np.median(ww)),
                t_v_end=c["t1"], t_r_end=float(max(t for _, t, _, _ in rt["dets"])))

    print("\n共视矩阵：")
    for (ci, ri), s in sorted(table.items()):
        print("  C%d–R%d  n=%4d  rho(r,w)=%+.2f  rho(az,u)=%+.2f  r=%.0f m  w=%.0f px"
              % (ci, ri, s["n"], s["rho_size"], s["rho_az"], s["med_r"], s["med_w"]))

    # 选配：链和雷达轨迹各自按"结束时间"排序，要求顺序一致；再最大化 -rho_size
    cids = [c["id"] for c in chains]
    best = None
    rid_list = [r["id"] for r in rts]
    # 枚举：视频链的顺序固定（cids = 1..N），只排雷达 id；k = min(链数, 轨迹数)
    for rsub in itertools.permutations(rid_list, min(len(cids), len(rid_list))):
        assign = list(zip(cids, rsub))
        if any((c, r) not in table for c, r in assign):
            continue
        size = [-table[(c, r)]["rho_size"] for c, r in assign]
        if any(s < MIN_SIZE_RHO for s in size):
            continue
        # 消失顺序：视频里越晚消失的结构，雷达里也应越晚消失
        ends_v = [table[(c, r)]["t_v_end"] for c, r in assign]
        ends_r = [table[(c, r)]["t_r_end"] for c, r in assign]
        order_ok = (np.argsort(np.argsort(ends_v)) == np.argsort(np.argsort(ends_r))).all()
        score = sum(size) + (0.5 if order_ok else 0.0)
        if best is None or score > best[0]:
            best = (score, assign, bool(order_ok))

    if best is None:
        raise SystemExit("没有满足条件的配对，检查 track CSV / 时间偏移")

    # 输出 1/3：对应表（一行 = 一条视频链 ↔ 一条雷达轨迹）
    with open(os.path.join(a.out, "correspondence.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["video_chain", "track_ids", "radar_id", "rho_size", "rho_az",
                     "n_pairs", "az_deg", "range_m", "video_u", "video_w"])
        for c, r in best[1]:
            s = table[(c, r)]
            ch = next(x for x in chains if x["id"] == c)
            rt = next(x for x in rts if x["id"] == r)
            wr.writerow([c, ",".join(ch["ids"]), r, round(s["rho_size"], 3), round(s["rho_az"], 3),
                         s["n"], round(rt["az"], 2), round(rt["r"], 1), round(ch["u"]), round(ch["w"])])

    # 输出 2/3：逐帧共视明细（track_id 由 load_tracks 带上，见文件头已知局限第 6 条）
    with open(os.path.join(a.out, "per_frame.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["video_frame", "time_s", "radar_id", "video_chain", "track_id",
                     "u_px", "w_px", "r_m"])
        for c, r in best[1]:
            ch = next(x for x in chains if x["id"] == c)
            rt = next(x for x in rts if x["id"] == r)
            rmap = {int(round((t + a.offset) * FPS)): m for _, t, _, m in rt["dets"]}
            for p in ch["pts"]:
                f_ = int(round(p["t"] * FPS))
                if f_ in rmap:
                    wr.writerow([f_, round(p["t"], 2), r, c, p.get("track_id", ""),
                                 round((p["x1"] + p["x2"]) / 2, 1), round(p["x2"] - p["x1"]),
                                 round(rmap[f_]["r"], 1)])

    # 输出 3/3：文本报告 + 4 条自检
    lines = ["雷达桥 <-> 视频结构 对应报告", "=" * 44,
             "视频轨道表: %s" % os.path.basename(a.tracks),
             "雷达候选表: %s" % os.path.basename(a.radar_csv),
             "时间偏移 %.2f s" % a.offset, ""]
    for c, r in best[1]:
        s = table[(c, r)]
        ch = next(x for x in chains if x["id"] == c)
        rt = next(x for x in rts if x["id"] == r)
        lines.append("视频链 C%d（track %s, %.0f–%.0f s）<-> 雷达 R%d（az %.1f°, r %.1f m）"
                     % (c, ",".join(ch["ids"]), ch["t0"], ch["t1"], r, rt["az"], rt["r"]))
        lines.append("    rho(r,w)=%+.2f  rho(az,u)=%+.2f  共视 %d 帧  框宽中位 %.0f px"
                     % (s["rho_size"], s["rho_az"], s["n"], s["med_w"]))
    lines.append("")
    lines.append("自检:")
    lines.append("  1) 一对一: 是")
    lines.append("  2) 近大远小（rho(r,w) < -%.1f）: %s"
                 % (MIN_SIZE_RHO, "是" if all(-table[(c, r)]["rho_size"] >= MIN_SIZE_RHO for c, r in best[1]) else "否"))
    lines.append("  3) 消失顺序一致（视频先没的，雷达也先没）: %s" % ("是" if best[2] else "否"))
    lines.append("  4) 叠图：见 match/overlay，红框 = 对应上的桥")
    report = "\n".join(lines)
    with open(os.path.join(a.out, "report.txt"), "w", encoding="utf-8") as f:
        f.write(report)
    print("\n" + report)


if __name__ == "__main__":
    main()