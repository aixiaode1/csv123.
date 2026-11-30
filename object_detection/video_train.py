# -*- coding: utf-8 -*-
"""训练桥检测器（YOLO11，CPU 也能跑）。

    python object_detection/video_train.py              # 正式训练
    python object_detection/video_train.py --smoke      # 冒烟：1 epoch、10% 数据、320
    python object_detection/video_train.py --epochs 120 --imgsz 1280

说明：
    · 目标只有一类且占画面很大，yolo11n + 960 足够；CPU 上 150 张约 60–90 s/epoch
    · 首次运行会自动下载 yolo11n.pt（约 5 MB），需要联网
    · 权重输出在 object_detection/video/runs/<RUN_NAME>/weights/best.pt
"""
import argparse
import os
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_VIDEO = os.path.join(_ROOT, "object_detection", "video")

# ================= 输入 / 输出（改这里） =================
DATA_YAML = os.path.join(_VIDEO, "dataset", "bridge.yaml")   # video_labels.py 生成
RUNS_DIR = os.path.join(_VIDEO, "runs")                      # 训练输出根目录

# ================= 可调参数（改这里） =================
MODEL = "yolo11n.pt"    # 预训练权重；换 yolo11s.pt 更准但更慢
IMGSZ = 960             # 桥是大目标，960 足够；小目标多再上 1280
EPOCHS = 80
BATCH = 4               # CPU 8 核建议 4
WORKERS = 4
DEVICE = "cpu"          # 有 N 卡改 "0"
PATIENCE = 20           # 连续多少 epoch 不涨就早停
RUN_NAME = "bridge"
FLIPLR = 0.5            # 水平翻转：桥左右对称，可开
FLIPUD = 0.0            # 上下翻转：场景有重力方向，关掉
MOSAIC = 0.5
CLOSE_MOSAIC = 10


def main():
    """训练 YOLO11：读 bridge.yaml，输出到 video/runs/<name>/weights/best.pt。

    --smoke 只跑 1 epoch、10% 数据、320 输入，用来先确认数据与依赖没问题，
    再正式训练（CPU 上 80 epoch 要 1.5–2 小时）。
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA_YAML)
    ap.add_argument("--model", default=MODEL, help="预训练权重或 .yaml")
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--device", default=DEVICE, help="cpu / 0（有 N 卡时）")
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--name", default=RUN_NAME)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()

    if not os.path.exists(a.data):
        raise SystemExit("找不到 %s\n先跑 video_labels.py 生成数据集" % a.data)
    try:
        from ultralytics import YOLO
    except Exception as e:
        raise SystemExit("没装 ultralytics: %s\n"
                         "pip install ultralytics" % e)

    epochs = 1 if a.smoke else a.epochs          # 冒烟：只 1 轮
    imgsz = 320 if a.smoke else a.imgsz          # 冒烟：小尺寸，跑得快
    name = a.name + ("_smoke" if a.smoke else "")  # 冒烟结果单独一个目录，别覆盖正式训练
    print("训练: model=%s imgsz=%d epochs=%d batch=%d device=%s"
          % (a.model, imgsz, epochs, a.batch, a.device))

    model = YOLO(a.model)
    kwargs = dict(
        data=a.data, imgsz=imgsz, epochs=epochs, batch=a.batch,
        device=a.device, workers=a.workers, patience=a.patience,
        project=RUNS_DIR, name=name,
        exist_ok=True, pretrained=True, verbose=True,
        fliplr=FLIPLR, flipud=FLIPUD,
        mosaic=MOSAIC, close_mosaic=CLOSE_MOSAIC,
    )
    if a.smoke:
        kwargs.update(fraction=0.1, val=False)
    model.train(**kwargs)

    best = os.path.join(RUNS_DIR, name, "weights", "best.pt")
    print("\n完成。权重: %s" % best)
    print("下一步: python object_detection/video_infer.py --weights \"%s\"" % best)


if __name__ == "__main__":
    main()