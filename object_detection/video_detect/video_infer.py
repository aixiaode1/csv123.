# -*- coding: utf-8 -*-
"""路线 B：自己跑 YOLO 推理，输出逐帧桥框 CSV。

    python object_detection/video_detect/video_infer.py
    python object_detection/video_detect/video_infer.py --weights ... --overlay-every 10

输出（见“输入输出”）：
    out/video_boxes.csv   frame,time_s,x1,y1,x2,y2,conf
    out/overlays/*.jpg    可选，人工抽查用
    out/summary.txt

CPU 参考：640 输入、yolo11s 微调模型、4,642 帧约 35 分钟。
"""
import argparse
import csv
import os
import sys

import cv2

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_HERE = os.path.dirname(os.path.abspath(__file__))          # object_detection/video_detect
_ROOT = os.path.dirname(os.path.dirname(_HERE))             # 项目根

# ================= 输入 / 输出（改这里） =================
WEIGHTS = os.path.join(_ROOT, "yolo", "yolo", "runs", "best.pt")   # 已训练好的桥模型
INPUT_VIDEO = os.path.join(
    _ROOT, "raw_data", "videoi",
    "K21407651_1_20231206T160543Z_20231206T161052Z.mp4")
OUTPUT_CSV = os.path.join(_HERE, "out", "video_boxes.csv")
OVERLAY_DIR = os.path.join(_HERE, "out", "overlays")

# ================= 可调参数（改这里） =================
IMGSZ = 640            # 与训练时一致
CONF = 0.20            # 模型召回约 77%，放低一点多留候选，靠轨迹关联去噪
IOU = 0.45             # NMS 阈值；默认 0.7 会留下多个重叠框
MAX_DET = 5            # 每帧最多保留几个框
STRIDE = 1             # 每 k 帧推理一次
OVERLAY_EVERY = 0.0    # 每 N 秒存一张叠图；0 = 不存
START_S = 0.0
END_S = None
JPEG_QUALITY = 90
MAX_BAD_FRAMES = 100   # 连续解码失败超过该数就收工（HEVC 偶尔坏帧）


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=WEIGHTS)
    ap.add_argument("-v", "--video", default=INPUT_VIDEO)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--conf", type=float, default=CONF)
    ap.add_argument("--iou", type=float, default=IOU)
    ap.add_argument("--max-det", type=int, default=MAX_DET, help="每帧最多保留几个框（两座桥）")
    ap.add_argument("--stride", type=int, default=STRIDE, help="每 k 帧推理一次，其余留空")
    ap.add_argument("--out", default=OUTPUT_CSV)
    ap.add_argument("--overlay-every", type=float, default=OVERLAY_EVERY, help="每 N 秒存一张叠图，0=不存")
    ap.add_argument("--start", type=float, default=START_S)
    ap.add_argument("--end", type=float, default=END_S)
    a = ap.parse_args()

    from ultralytics import YOLO          # 延迟导入：--help 时不用加载 torch

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        raise SystemExit("打不开视频: %s" % a.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 15.0     # 有些容器读出来是 0，兜底 15
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 总帧数（HEVC 可能略偏大）
    end = n if a.end is None else min(n, int(a.end * fps))   # 只跑前 end 帧
    overlay_dir = OVERLAY_DIR
    if a.overlay_every > 0:
        os.makedirs(overlay_dir, exist_ok=True)  # 只有要抽检图时才建目录

    model = YOLO(a.weights)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)

    rows = []
    n_hit = 0                # 有检出的帧数（不是框数）
    last_overlay = -1e9      # 上次存抽检图的时间，控制间隔
    t0 = int(a.start * fps)
    cap.set(cv2.CAP_PROP_POS_FRAMES, t0)
    idx = t0
    bad = 0
    while idx < end:
        ok, frame = cap.read()
        if not ok:
            # HEVC 偶发坏帧：跳到下一帧继续，别整段中断
            bad += 1
            idx += 1
            if bad > MAX_BAD_FRAMES:            # 连续坏太多说明文件有问题，收工
                print("  连续坏帧过多，提前结束于 %d" % idx)
                break
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)   # 手动 seek 过坏帧
            continue
        bad = 0
        if idx % a.stride == 0:                 # stride > 1 时跳帧推理
            r = model.predict(frame, imgsz=a.imgsz, conf=a.conf, iou=a.iou,
                              max_det=a.max_det, verbose=False)[0]
            t = idx / fps
            boxes = r.boxes
            if boxes is not None and len(boxes) > 0:
                data = boxes.xyxy.cpu().numpy()      # 左上右下，像素坐标
                confs = boxes.conf.cpu().numpy()
                order = confs.argsort()[::-1]        # 置信度从高到低，CSV 里也按这个序
                n_hit += 1
                for k in order:
                    x1, y1, x2, y2 = data[k]
                    rows.append((idx, round(t, 3), int(x1), int(y1),
                                 int(x2), int(y2), round(float(confs[k]), 4)))
                if a.overlay_every > 0 and t - last_overlay >= a.overlay_every:
                    last_overlay = t
                    for k in order:                  # 画框 + 置信度
                        x1, y1, x2, y2 = [int(v) for v in data[k]]
                        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 220, 255), 3)
                        cv2.putText(frame, "bridge %.2f" % confs[k], (x1, max(20, y1 - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
                    cv2.putText(frame, "t=%.1fs f=%d" % (t, idx), (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
                    # 中文路径下 imwrite 静默失败，所以走 imencode
                    ok2, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    if ok2:
                        buf.tofile(os.path.join(overlay_dir, "f%06d.jpg" % idx))
        idx += 1
        if idx % 500 == 0:                       # 每 500 帧报一次进度，CPU 跑得慢
            print("  %d/%d 帧，已检出 %d 帧" % (idx, end, n_hit))

    with open(a.out, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["frame", "time_s", "x1", "y1", "x2", "y2", "conf"])
        wr.writerows(rows)

    total = max(1, end - t0)
    summary = ("视频 %s\n帧数 %d，推理 %d，检出帧 %d（%.1f%%），框 %d 个\n"
               % (os.path.basename(a.video), total, total, n_hit, 100.0 * n_hit / total, len(rows)))
    with open(os.path.join(os.path.dirname(a.out), "summary.txt"), "w", encoding="utf-8") as f:
        f.write(summary)
    print(summary)
    print("输出: %s" % a.out)
    print("下一步: python object_detection/bridge_match.py --video-csv \"%s\"" % a.out)


if __name__ == "__main__":
    main()