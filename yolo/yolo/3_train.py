# -*- coding: utf-8 -*-
"""③ 训练 YOLOv11 桥检测模型

    python 3_train.py                       # 用 config.py 里的参数
    python 3_train.py --model yolo11n.pt --batch 8   # 显存紧张
    python 3_train.py --resume              # 断点续训

权重输出到 C:\\yolo_runs\\train\\weights\\{best,last}.pt，
训完自动拷一份 best.pt 到本项目的 runs/ 下。

输入/输出路径：见文件顶部 INPUT_DATA / INPUT_MODEL / OUTPUT_RUNS / OUTPUT_BEST
（默认取 config.py，可单独覆盖）。

4070 12 GB + 约 400 张图，yolo11s @640 batch16 大约 15~25 分钟 100 轮。
"""
import argparse
import os
import shutil

import config as C

# ================= 输入 / 输出路径（先改这里） =================
# 默认取 config.py；要单独给本脚本换路径，直接把等号右边改成字符串，例如：
#   INPUT_DATA = r"E:\other\dataset\data.yaml"
INPUT_DATA = os.path.join(C.DATASET_DIR, "data.yaml")   # 输入：数据集配置
INPUT_MODEL = C.MODEL                                   # 输入：预训练权重（yolo11s.pt 等）
OUTPUT_RUNS = C.ASCII_RUN_DIR                           # 输出：训练现场（ASCII 路径）
OUTPUT_BEST = os.path.join(C.RUNS_DIR, "best.pt")       # 输出：best.pt 拷贝

# ================= 可调节参数（按需改） =================
EPOCHS = C.EPOCHS
BATCH = C.BATCH
IMGSZ = C.IMGSZ
PATIENCE = C.PATIENCE      # 多少轮没提升就早停；不想早停就设成 >= EPOCHS
WORKERS = C.WORKERS
DEVICE = C.DEVICE          # 0 = 第一块 GPU；没 GPU 写 "cpu"
SEED = C.SEED
RUN_NAME = "train"         # 训练产物子目录：<OUTPUT_RUNS>/<RUN_NAME>
MOSAIC = 1.0               # 马赛克增强；小数据集可降到 0.5
CLOSE_MOSAIC = 10          # 最后 N 轮关闭 mosaic
PLOTS = True               # 是否画训练曲线
VAL = True                 # 训练中是否做验证（早停/mAP 依赖它）


def check_env():
    try:
        import torch
    except ImportError:
        raise SystemExit("没装 torch。先跑：pip install -r requirements.txt")
    print("torch %s  cuda %s" % (torch.__version__, torch.version.cuda))
    if torch.cuda.is_available():
        n = torch.cuda.device_count()
        for i in range(n):
            p = torch.cuda.get_device_properties(i)
            print("  GPU%d %s  %.1f GB  sm_%d%d" %
                  (i, p.name, p.total_memory / 1024 ** 3, p.major, p.minor))
    else:
        print("  ⚠ 没有可用 CUDA，只能用 CPU 训（慢 20 倍以上）")
    return torch


def main():
    ap = argparse.ArgumentParser(description="训练 YOLOv11 桥检测")
    ap.add_argument("--data", default=INPUT_DATA)
    ap.add_argument("--model", default=INPUT_MODEL)
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--batch", type=int, default=BATCH)
    ap.add_argument("--imgsz", type=int, default=IMGSZ)
    ap.add_argument("--patience", type=int, default=PATIENCE)
    ap.add_argument("--workers", type=int, default=WORKERS)
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--name", default=RUN_NAME)
    ap.add_argument("--out-dir", default=OUTPUT_RUNS, help="训练现场目录（weights/ results.csv）")
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    check_env()
    if not os.path.isfile(a.data):
        raise SystemExit("找不到 %s —— 先跑 2_make_dataset.py" % a.data)

    from ultralytics import YOLO

    model = YOLO(a.model)
    print("\n开始训练：%s  epochs=%d  batch=%d  imgsz=%d  device=%s"
          % (a.model, a.epochs, a.batch, a.imgsz, a.device))
    r = model.train(
        data=a.data,
        epochs=a.epochs,
        batch=a.batch,
        imgsz=a.imgsz,
        patience=a.patience,
        workers=a.workers,
        device=a.device,
        project=a.out_dir,           # 必须 ASCII，否则某些环境下写盘会出问题
        name=a.name,
        exist_ok=True,
        resume=a.resume,
        seed=SEED,
        mosaic=MOSAIC,
        close_mosaic=CLOSE_MOSAIC,
        plots=PLOTS,
        val=VAL,
    )

    save_dir = str(getattr(r, "save_dir", os.path.join(a.out_dir, a.name)))
    best = os.path.join(save_dir, "weights", "best.pt")
    C.ensure_dirs()
    if os.path.isfile(best):
        shutil.copy2(best, OUTPUT_BEST)
        print("\nbest.pt → %s" % OUTPUT_BEST)
    print("训练产物：%s" % save_dir)
    print("\n下一步：python 4_track.py")


if __name__ == "__main__":
    main()