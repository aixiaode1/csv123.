# -*- coding: utf-8 -*-
"""④ 推理 + 追踪（ByteTrack）：视频 → 带框视频 + 逐帧 CSV

    python 4_track.py                         # 跑 config.VIDEO
    python 4_track.py --weights runs/best.pt
    python 4_track.py --source E:\\xxx.mp4 --csv 只出表
    python 4_track.py --source frames/ --no-video    # 对图片目录批量推理

输出：
    runs/track_<名字>.mp4     带框和 track_id 的视频
    runs/track_<名字>.csv     每帧每目标的框、置信度、轨迹 ID、墙钟时间

CSV 里的 wallclock 和雷达 CSV 的 timestamp 是同一套时间，直接可对齐。

输入/输出路径：见文件顶部 INPUT_WEIGHTS / INPUT_SOURCE / OUTPUT_DIR / OUTPUT_NAME
（默认取 config.py，可单独覆盖）。
"""
import argparse
import csv
import os
import shutil

import cv2

import config as C

# ================= 输入 / 输出路径（先改这里） =================
# 默认取 config.py；要单独给本脚本换路径，直接把等号右边改成字符串，例如：
#   INPUT_SOURCE = r"E:\new\video.mp4"
INPUT_WEIGHTS = C.WEIGHTS          # 输入：权重
INPUT_SOURCE = C.VIDEO             # 输入：视频 / 图片目录
OUTPUT_DIR = C.RUNS_DIR            # 输出：带框视频 + 逐帧 CSV
OUTPUT_NAME = ""                   # 输出文件名前缀，空 = "track"

# ================= 可调节参数（按需改） =================
IMGSZ = C.IMGSZ
DEVICE = C.DEVICE
TRACKER = C.TRACKER
CONF = C.CONF
IOU = C.IOU
SAVE_VIDEO = C.TRACK_VIDEO
SAVE_CSV = C.TRACK_CSV
BOX_THICK = 2
FONT_SCALE = 0.6

COLORS = [(56, 56, 255), (151, 157, 255), (31, 112, 255),
          (29, 178, 255), (49, 210, 207), (10, 249, 72)]


def wallclock(sec, start_str):
    import datetime
    fmt = "%Y-%m-%d %H:%M:%S"
    t0 = datetime.datetime.strptime(start_str, fmt)
    return (t0 + datetime.timedelta(seconds=float(sec))).strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]


def open_writer(path, fps, w, h):
    """cv2.VideoWriter 在中文路径下会静默失败 —— 先写到 ASCII 路径。"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for codec in ("avc1", "mp4v"):
        vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*codec), fps, (w, h))
        if vw.isOpened():
            return vw, codec
        vw.release()
    raise RuntimeError("VideoWriter 打不开: %s" % path)


def main():
    ap = argparse.ArgumentParser(description="YOLOv11 推理 + ByteTrack 追踪")
    ap.add_argument("--weights", default=INPUT_WEIGHTS)
    ap.add_argument("--source", default=INPUT_SOURCE)
    ap.add_argument("--out-dir", default=OUTPUT_DIR, help="输出目录，默认 runs/")
    ap.add_argument("--tracker", default=TRACKER)
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--iou", type=float, default=IOU)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--name", default=OUTPUT_NAME, help="输出文件名前缀，空=track")
    ap.add_argument("--no-video", action="store_true", help="不输出视频")
    ap.add_argument("--no-csv", action="store_true", help="不输出 CSV")
    a = ap.parse_args()

    if not os.path.isfile(a.weights):
        raise SystemExit("找不到权重 %s —— 先跑 3_train.py" % a.weights)
    from ultralytics import YOLO

    C.ensure_dirs()
    os.makedirs(a.out_dir, exist_ok=True)
    name = a.name or "track"
    tmp_dir = C.ASCII_RUN_DIR            # 视频先写这里（纯 ASCII）
    raw_mp4 = os.path.join(tmp_dir, "track_%s.mp4" % name)
    out_mp4 = os.path.join(a.out_dir, "track_%s.mp4" % name)
    out_csv = os.path.join(a.out_dir, "track_%s.csv" % name)
    print("输入: %s" % a.source)
    print("输出目录: %s" % a.out_dir)

    cap = cv2.VideoCapture(a.source)
    has_video = cap.isOpened()
    if has_video:
        fps = cap.get(cv2.CAP_PROP_FPS) or 15.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        cap.release()
    else:
        fps, w, h = 15.0, 1920, 1080

    model = YOLO(a.weights)
    names = model.names
    writer = None
    if has_video and not a.no_video and SAVE_VIDEO:
        writer, codec = open_writer(raw_mp4, fps, w, h)
        print("写视频: %s (%s)" % (raw_mp4, codec))

    rows = []
    n_frames = 0
    print("推理: %s" % a.source)
    for res in model.track(source=a.source, stream=True, persist=True,
                           tracker=a.tracker, conf=a.conf, iou=a.iou,
                           imgsz=a.imgsz, device=a.device, verbose=False):
        n_frames += 1
        frame = res.orig_img
        boxes = res.boxes
        if writer is not None:
            canvas = frame.copy()
        if boxes is not None and len(boxes):
            xyxy = boxes.xyxy.cpu().numpy()
            confs = boxes.conf.cpu().numpy()
            clss = boxes.cls.cpu().numpy().astype(int)
            ids = boxes.id.cpu().numpy().astype(int) if boxes.id is not None \
                else [-1] * len(xyxy)
            for (x1, y1, x2, y2), cf, cl, tid in zip(xyxy, confs, clss, ids):
                sec = n_frames / fps
                rows.append([n_frames, "%.3f" % sec, wallclock(sec, C.VIDEO_START),
                             int(tid), names.get(int(cl), str(cl)), "%.4f" % cf,
                             "%.1f" % x1, "%.1f" % y1, "%.1f" % x2, "%.1f" % y2])
                if writer is not None:
                    col = COLORS[(int(tid) if tid >= 0 else 0) % len(COLORS)]
                    p1 = (int(x1), int(y1)); p2 = (int(x2), int(y2))
                    cv2.rectangle(canvas, p1, p2, col, BOX_THICK)
                    tag = "#%d %s %.2f" % (tid, names.get(int(cl), cl), cf)
                    cv2.putText(canvas, tag, (p1[0], max(20, p1[1] - 6)),
                                cv2.FONT_HERSHEY_SIMPLEX, FONT_SCALE, col, 2)
        if writer is not None:
            writer.write(canvas)
        if n_frames % 100 == 0:
            print("  已处理 %d 帧，累计 %d 个框" % (n_frames, len(rows)))

    if writer is not None:
        writer.release()
        shutil.copy2(raw_mp4, out_mp4)
        try:
            os.remove(raw_mp4)
        except OSError:
            pass
        print("视频 → %s" % out_mp4)

    if SAVE_CSV and not a.no_csv:
        with open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
            wr = csv.writer(fh)
            wr.writerow(["frame", "time_s", "wallclock", "track_id", "label", "conf",
                         "x1", "y1", "x2", "y2"])
            wr.writerows(rows)
        print("CSV  → %s（%d 行）" % (out_csv, len(rows)))

    ids = set(r[3] for r in rows)
    print("\n合计 %d 帧，%d 个框，%d 条轨迹" % (n_frames, len(rows), len(ids)))


if __name__ == "__main__":
    main()