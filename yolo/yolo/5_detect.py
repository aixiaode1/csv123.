# -*- coding: utf-8 -*-
"""⑤ 检测入口：任意视频 → 带框视频 + 逐帧 CSV（先体检，再正式跑）

这是给「换一个视频还能不能认出桥」准备的统一入口，和 1~4 步共用 config.py。

用法
----
    # 先把文件顶部的 INPUT_VIDEO / OUTPUT_DIR 改成你的路径，然后：

    # ① 先体检：每 30 帧抽 1 帧，告诉你这个视频能不能识别、哪几段能识别
    python 5_detect.py --check

    # ② 正式跑：输出带框视频 + 逐帧框表
    python 5_detect.py

    # 也可以临时用命令行覆盖路径（不改文件）：
    python 5_detect.py --source E:\\xxx\\video.mp4 --out-dir E:\\xxx\\out --check

    # 只出表不出视频；或只处理前 500 帧试跑
    python 5_detect.py --no-video
    python 5_detect.py --max-frames 500

    # 需要和雷达对时：传入视频第 0 帧的墙钟时间
    python 5_detect.py --start-time "2023-12-06 16:05:43"

输出（默认写在 OUTPUT_DIR，即 runs/ 下）
----------------------------------------
    <OUTPUT_DIR>/detect_<名字>.mp4      带框 + track_id 的视频
    <OUTPUT_DIR>/detect_<名字>.csv      逐帧逐目标：frame, time_s, wallclock, track_id, label, conf, x1..y2
    <OUTPUT_DIR>/check_<名字>.csv       体检结果（--check）
    <OUTPUT_DIR>/check_<名字>/*.jpg     体检抽样截图（--check）

时间基准
--------
不用「帧号 / fps」，而是读 cv2 的 PTS（CAP_PROP_POS_MSEC）。
这段素材中间有 5 处时间戳跳变（累计约 15 s），用帧号算墙钟会越算越偏；
用 PTS 则和视频容器里的真实时间一致，csv 里的 wallclock 才敢拿去和雷达对时。

注意
----
- 模型是单场景微调出来的（46 张、一座桥），换桥/换路线先跑 --check 看检出率；
  >=70% 基本可用，30~70% 需要补标 50~150 帧微调，<30% 要按新场景重标。
- 默认用 ByteTrack 追踪；静态桥的 track_id 断了会换新号，这是正常的。
- 输入是视频；图片目录请用 4_track.py。
"""
import argparse
import csv
import datetime
import os
import shutil
import sys

import cv2

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import config as C  # noqa: E402


# ================= 输入 / 输出路径（先改这里） =================
# 输入视频：任意 mp4 / avi / mov；默认是当前项目的那一条
INPUT_VIDEO = r"E:\work\nzy\yolo\video\K21407651_1_20231206T153751Z_20231206T154923Z.mp4"
# 输入权重：换模型时改这里
INPUT_WEIGHTS = C.WEIGHTS
# 输出目录：带框视频、CSV、体检结果都写到这里（不存在会自动创建）
OUTPUT_DIR = r"E:\work\nzy\yolo\running"
# 输出文件名前缀；留空 = 用视频文件名（如 detect_<视频名>.mp4）
OUTPUT_NAME = ""


# ================= 可调节参数（按需改） =================
CONF = C.CONF
IOU = C.IOU
IMGSZ = C.IMGSZ
DEVICE = C.DEVICE
TRACKER = C.TRACKER
START_TIME = ""            # 视频第 0 帧的墙钟时间，如 "2023-12-06 15:37:51"；空=wallclock 留空
CHECK_STRIDE = 30          # --check 体检抽帧间隔（每 N 帧抽 1 帧）
MAX_FRAMES = 0             # 0 = 全片；>0 只处理前 N 帧（试跑）
BOX_THICK = 2
FONT_SCALE = 0.6
COLORS = [(56, 56, 255), (151, 157, 255), (31, 112, 255),
          (29, 178, 255), (49, 210, 207), (10, 249, 72)]


# ================= 小工具 =================
def imwrite_unicode(path, img, quality=92):
    """cv2.imwrite 在中文/特殊字符路径下会静默失败，改走 imencode + tofile。"""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise IOError("JPEG 编码失败: %s" % path)
    buf.tofile(path)


def wallclock(ms, start_str):
    """PTS(ms) + 起录墙钟时间 → 'YYYY-MM-DD HH:MM:SS.mmm'；没给起始时间就返回空串。"""
    if not start_str:
        return ""
    t0 = datetime.datetime.strptime(start_str, "%Y-%m-%d %H:%M:%S")
    return (t0 + datetime.timedelta(milliseconds=float(ms))).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def open_writer(path, fps, w, h):
    """cv2.VideoWriter 在中文路径下会静默失败 —— 先写到 ASCII 路径。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if vw.isOpened():
            return vw, codec
        vw.release()
    raise RuntimeError("VideoWriter 打不开: %s" % path)


def get_fps(cap):
    fps = cap.get(cv2.CAP_PROP_FPS)
    return fps if fps and fps > 0 else 15.0


def frame_ms(cap, idx, fps):
    """当前帧的 PTS(ms)。个别后端拿不到时退回 idx/fps。"""
    ms = cap.get(cv2.CAP_PROP_POS_MSEC)
    if ms is None or ms < 0:
        return idx * 1000.0 / fps
    return ms


def infer_start_time(source, cli_value):
    """没显式给 --start-time 时：如果就是 config.VIDEO，用 config.VIDEO_START。"""
    if cli_value:
        return cli_value
    try:
        if os.path.abspath(source) == os.path.abspath(C.VIDEO):
            return C.VIDEO_START
    except Exception:
        pass
    return ""


def coverage_table(rows, bucket_s=30):
    """rows: [(time_s, n_boxes), ...] → 每 bucket_s 秒的检出率。"""
    buckets = {}
    for t, n in rows:
        k = int(t // bucket_s)
        buckets.setdefault(k, [0, 0])
        buckets[k][1] += 1
        if n > 0:
            buckets[k][0] += 1
    lines = []
    for k in sorted(buckets):
        hit, tot = buckets[k]
        lines.append("%3d-%3ds : %2d/%2d 帧有框 (%3d%%)"
                     % (k * bucket_s, (k + 1) * bucket_s, hit, tot, round(100.0 * hit / tot)))
    return lines


def verdict(rate):
    if rate >= 0.70:
        return "≥70%：这个视频基本可以直接用。"
    if rate >= 0.30:
        return "30%~70%：能识别一部分，建议补标 50~150 帧后微调。"
    return "<30%：和训练场景差异太大，需要按新场景重新标注训练。"


# ================= 体检模式 =================
def run_check(a, model):
    cap = cv2.VideoCapture(a.source)
    if not cap.isOpened():
        raise SystemExit("打不开视频: %s" % a.source)
    fps = get_fps(cap)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    start = infer_start_time(a.source, a.start_time)
    name = a.name or os.path.splitext(os.path.basename(a.source))[0]

    print("体检: %s  (%dx%d, %.2f fps)" % (a.source, w, h, fps))
    print("输出目录: %s" % a.out_dir)
    print("每 %d 帧抽 1 帧，conf=%.2f，imgsz=%d" % (a.stride, a.conf, a.imgsz))
    if not start:
        print("[!] 没给 --start-time，wallclock 列留空（对雷达时需要传视频起录时间）")

    os.makedirs(a.out_dir, exist_ok=True)
    prev_dir = os.path.join(a.out_dir, "check_%s" % name)
    os.makedirs(prev_dir, exist_ok=True)
    rows, samples = [], []
    idx = 0
    preview_every = max(1, a.stride * 20)
    saved = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % a.stride == 0:
            ms = frame_ms(cap, idx, fps)
            res = model.predict(frame, conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                                device=a.device, verbose=False)[0]
            n = 0 if res.boxes is None else len(res.boxes)
            best_conf = 0.0
            max_area = 0.0
            if n:
                best_conf = float(res.boxes.conf.max())
                xy = res.boxes.xyxy.cpu().numpy()
                max_area = float(((xy[:, 2] - xy[:, 0]) * (xy[:, 3] - xy[:, 1])).max())
            rows.append((ms / 1000.0, n))
            samples.append([idx, "%.3f" % (ms / 1000.0), wallclock(ms, start),
                            n, "%.4f" % best_conf, "%.0f" % max_area])
            if idx % preview_every == 0 and saved < 8:
                imwrite_unicode(os.path.join(prev_dir, "preview_%05d.jpg" % idx), res.plot())
                saved += 1
            if len(rows) % 50 == 0:
                print("  已抽 %d 帧（当前帧 %d）" % (len(rows), idx))
        idx += 1
        if a.max_frames and idx >= a.max_frames:
            break
    cap.release()

    if not rows:
        raise SystemExit("一帧都没读到: %s" % a.source)

    hit = sum(1 for _, n in rows if n > 0)
    rate = hit / float(len(rows))
    csv_path = os.path.join(a.out_dir, "check_%s.csv" % name)
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "time_s", "wallclock", "n_boxes", "max_conf", "max_box_area_px"])
        wr.writerows(samples)

    print("\n抽查 %d 帧，%d 帧检出（%.1f%%）" % (len(rows), hit, 100 * rate))
    for line in coverage_table(rows):
        print("  " + line)
    print("\n结论：" + verdict(rate))
    print("体检表: %s" % csv_path)
    print("抽样图: %s" % prev_dir)
    return rate


# ================= 正式追踪模式 =================
def run_track(a, model):
    name = a.name or os.path.splitext(os.path.basename(a.source))[0]
    start = infer_start_time(a.source, a.start_time)

    cap = cv2.VideoCapture(a.source)
    if not cap.isOpened():
        raise SystemExit("打不开视频: %s" % a.source)
    fps = get_fps(cap)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    C.ensure_dirs()
    os.makedirs(a.out_dir, exist_ok=True)
    raw_mp4 = os.path.join(C.ASCII_RUN_DIR, "detect_%s.mp4" % name)
    out_mp4 = os.path.join(a.out_dir, "detect_%s.mp4" % name)
    out_csv = os.path.join(a.out_dir, "detect_%s.csv" % name)

    print("追踪: %s  (%dx%d, %.2f fps)" % (a.source, w, h, fps))
    print("输出目录: %s" % a.out_dir)
    print("权重: %s  conf=%.2f  imgsz=%d  tracker=%s" % (a.weights, a.conf, a.imgsz, a.tracker))
    if not start:
        print("[!] 没给 --start-time，wallclock 列留空（对雷达时需要传视频起录时间）")

    writer = None
    if a.video:
        writer, codec = open_writer(raw_mp4, fps, w, h)
        print("写视频: %s (%s)" % (raw_mp4, codec))

    # 自己逐帧读，用 PTS 记时间（比 4_track 的 帧号/fps 准，能扛时间戳跳变）
    cap = cv2.VideoCapture(a.source)
    rows = []
    n_frames = 0
    frames_with_box = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ms = frame_ms(cap, n_frames, fps)
        res = model.track(frame, persist=True, conf=a.conf, iou=a.iou, imgsz=a.imgsz,
                          device=a.device, tracker=a.tracker, verbose=False)[0]
        boxes = res.boxes
        if boxes is not None and len(boxes):
            frames_with_box += 1
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(xyxy)
            for (x1, y1, x2, y2), cf, cl, tid in zip(xyxy, confs, clss, ids):
                rows.append([n_frames, "%.3f" % (ms / 1000.0), wallclock(ms, start),
                             int(tid), res.names.get(int(cl), str(cl)), "%.4f" % cf,
                             "%.1f" % x1, "%.1f" % y1, "%.1f" % x2, "%.1f" % y2])
                if writer is not None:
                    col = COLORS[(int(tid) if tid >= 0 else 0) % len(COLORS)]
                    p1 = (int(x1), int(y1))
                    p2 = (int(x2), int(y2))
                    cv2.rectangle(frame, p1, p2, col, BOX_THICK)
                    tag = "#%d %s %.2f" % (tid, res.names.get(int(cl), cl), cf)
                    cv2.putText(frame, tag, (p1[0], max(20, p1[1] - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, col, 2)
        if writer is not None:
            writer.write(frame)
        n_frames += 1
        if n_frames % 100 == 0:
            print("  已处理 %d 帧，累计 %d 个框" % (n_frames, len(rows)))
        if a.max_frames and n_frames >= a.max_frames:
            break
    cap.release()

    if writer is not None:
        writer.release()
        shutil.copy2(raw_mp4, out_mp4)
        try:
            os.remove(raw_mp4)
        except OSError:
            pass
        print("视频 → %s" % out_mp4)

    if a.csv:
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.writer(fh)
            wr.writerow(["frame", "time_s", "wallclock", "track_id", "label", "conf",
                         "x1", "y1", "x2", "y2"])
            wr.writerows(rows)
        print("CSV  → %s（%d 行）" % (out_csv, len(rows)))

    ids = set(r[3] for r in rows)
    print("\n合计 %d 帧，%d 个框，%d 条轨迹；有框帧 %d（%.1f%%）"
          % (n_frames, len(rows), len(ids), frames_with_box,
             100.0 * frames_with_box / max(1, n_frames)))
    print("提示：先跑 --check 体检；csv 的 wallclock 只有在传了 --start-time 时才有值。")


# ================= 程序内调用 =================
def recognize(source, weights=None, conf=CONF, iou=IOU, imgsz=IMGSZ, device=DEVICE,
              tracker=TRACKER, start_time="", max_frames=0):
    """不落盘的检测入口：给视频路径，直接返回逐目标列表。

    用法（文件名叫 5_detect.py，import 要用 importlib）::

        import importlib, sys
        sys.path.insert(0, r"E:\\work\\nzy\\yolo")
        det = importlib.import_module("5_detect")
        rows = det.recognize(r"E:\\xxx\\video.mp4", start_time="2023-12-06 16:05:43")
        # rows = [{'frame':0, 'time_s':0.0, 'wallclock':'...', 'track_id':1,
        #          'label':'bridge', 'conf':0.69, 'x1':294.4, ...}, ...]

    只做检测/追踪，不写视频和 CSV；需要文件请用命令行跑本脚本。
    """
    from ultralytics import YOLO

    wpath = weights or INPUT_WEIGHTS
    if not os.path.isfile(wpath):
        raise FileNotFoundError(wpath)
    model = YOLO(wpath)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise IOError("打不开视频: %s" % source)
    fps = get_fps(cap)
    start = infer_start_time(source, start_time)

    out, idx = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        ms = frame_ms(cap, idx, fps)
        res = model.track(frame, persist=True, conf=conf, iou=iou, imgsz=imgsz,
                          device=device, tracker=tracker, verbose=False)[0]
        boxes = res.boxes
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None else [-1] * len(xyxy)
            for (x1, y1, x2, y2), cf, cl, tid in zip(xyxy, confs, clss, ids):
                out.append({"frame": idx, "time_s": round(ms / 1000.0, 3),
                            "wallclock": wallclock(ms, start), "track_id": int(tid),
                            "label": res.names.get(int(cl), str(cl)), "conf": round(float(cf), 4),
                            "x1": round(float(x1), 1), "y1": round(float(y1), 1),
                            "x2": round(float(x2), 1), "y2": round(float(y2), 1)})
        idx += 1
        if max_frames and idx >= max_frames:
            break
    cap.release()
    return out


# ================= 入口 =================
def build_parser():
    ap = argparse.ArgumentParser(description="桥检测入口：任意视频 → 带框视频 + CSV")
    ap.add_argument("--source", default=INPUT_VIDEO,
                    help="输入视频，默认取文件顶部的 INPUT_VIDEO")
    ap.add_argument("--out-dir", default=OUTPUT_DIR,
                    help="输出目录，默认取文件顶部的 OUTPUT_DIR")
    ap.add_argument("--weights", default=INPUT_WEIGHTS, help="默认 runs/best.pt")
    ap.add_argument("--check", action="store_true", help="只体检，不出视频（推荐先跑）")
    ap.add_argument("--stride", type=int, default=CHECK_STRIDE, help="体检抽帧间隔")
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--iou", type=float, default=IOU)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--tracker", default=TRACKER)
    ap.add_argument("--name", default=OUTPUT_NAME, help="输出文件名前缀，空=用视频文件名")
    ap.add_argument("--start-time", default=START_TIME, help='视频第 0 帧的墙钟时间，如 "2023-12-06 15:37:51"')
    ap.add_argument("--no-video", dest="video", action="store_false", help="不出视频")
    ap.add_argument("--no-csv", dest="csv", action="store_false", help="不出 CSV")
    ap.add_argument("--max-frames", type=int, default=MAX_FRAMES, help="只处理前 N 帧，0=全部")
    ap.set_defaults(video=True, csv=True)
    return ap


def main():
    a = build_parser().parse_args()
    if not os.path.isfile(a.source):
        raise SystemExit("找不到视频: %s" % a.source)
    if not os.path.isfile(a.weights):
        raise SystemExit("找不到权重 %s —— 先训练，或把 --weights 指向 best.pt" % a.weights)
    if a.stride < 1:
        a.stride = 1

    from ultralytics import YOLO
    model = YOLO(a.weights)
    print("模型: %s  names=%s" % (a.weights, model.names))

    if a.check:
        run_check(a, model)
    else:
        run_track(a, model)


if __name__ == "__main__":
    main()
