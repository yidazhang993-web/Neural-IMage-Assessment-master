"""
逐帧美学评分：对 frames/ 下每个视频目录的帧批量推理（NIMA, ckpts/epoch-75.pth）。
输出：frame_scores.csv（根目录），列 video/frame_time/score/std
运行：D:\anaconda3\envs\pytorch\python.exe score_frames.py
"""

import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torch.utils.tensorboard import SummaryWriter
from torchvision import models, transforms
from tqdm import tqdm

from model.model import NIMA

WEIGHT_PATH = os.path.join("ckpts", "epoch-75.pth")
FRAME_DIR = "frames"
BATCH_SIZE = 32
SCORES = np.arange(1, 11)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("设备：", device)

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])


class FrameDataset(Dataset):
    """扁平文件列表数据集（模块级定义，可被 pickle）"""

    def __init__(self, paths):
        self.paths = paths

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        return transform(img), i


def main():
    # 收集全部帧，文件名 t000.50s.jpg -> 秒数（只认标准命名，忽略 tmp 等残留）
    frame_re = re.compile(r"^t(\d+(?:\.\d+)?)s\.jpg$")
    records = []
    for path in sorted(glob.glob(os.path.join(FRAME_DIR, "*", "t*.jpg"))):
        m = frame_re.match(os.path.basename(path))
        if not m:
            continue
        video = os.path.basename(os.path.dirname(path))
        t = float(m.group(1))
        records.append({"video": video, "time": t, "path": path})

    print(f"共 {len(records)} 帧，来自 {len(set(r['video'] for r in records))} 个视频")
    ds = FrameDataset([r["path"] for r in records])
    loader = DataLoader(ds, batch_size=BATCH_SIZE, num_workers=0, shuffle=False)

    base_model = models.vgg16(weights=None)
    model = NIMA(base_model)
    model.load_state_dict(torch.load(WEIGHT_PATH, map_location="cpu",
                                     weights_only=True), strict=True)
    model.to(device).eval()

    all_probs = []
    with torch.inference_mode(), torch.autocast("cuda", enabled=device.type == "cuda"):
        for images, _ in tqdm(loader, desc="逐帧评分"):
            all_probs.append(model(images.to(device)).cpu().numpy())
    probs = np.concatenate(all_probs)

    # 每帧加权均值与标准差
    for r, p in zip(records, probs):
        r["score"] = float(SCORES @ p)
        r["std"] = float(np.sqrt(np.sum(((SCORES - r["score"]) ** 2) * p)))

    df = pd.DataFrame([{"video": r["video"], "time": r["time"],
                        "score": r["score"], "std": r["std"]} for r in records])
    os.makedirs("csvs", exist_ok=True)
    df.to_csv(os.path.join("csvs", "frame_scores.csv"), index=False, encoding="utf-8-sig")
    print("\n已保存 frame_scores.csv")

    # 写入 TensorBoard（独立日志目录，每视频一条曲线，x=帧时间）
    writer = SummaryWriter("logs/video_scores")
    for video, g in df.groupby("video"):
        for _, r in g.sort_values("time").iterrows():
            writer.add_scalar(video, r["score"], r["time"])
    writer.close()
    print("已写入 TensorBoard: logs/video_scores/（启动: tensorboard --logdir logs）")


    # 每个视频的摘要
    print(f"\n{'视频':<26}{'帧数':>4}{'均分':>7}{'波动':>7}{'最低':>7}{'最低时刻':>8}")
    for video, g in df.groupby("video"):
        low = g.loc[g["score"].idxmin()]
        print(f"{video:<26}{len(g):>4}{g['score'].mean():>7.2f}{g['score'].std():>7.2f}"
              f"{low['score']:>7.2f}{low['time']:>7.1f}s")


if __name__ == "__main__":
    main()
