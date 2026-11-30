"""
视频抽帧：对 video-test/ 下的短视频按固定帧率抽帧。
输出：frames/{视频名}/frame_{秒数:07.3f}s.jpg
运行：D:\anaconda3\envs\pytorch\python.exe extract_frames.py
"""

import os
import re
import subprocess

FFMPEG = r"C:\Users\Administrator\.local\bin\ffmpeg.exe"
VIDEO_DIR = "video-test"
FRAME_DIR = "frames"
SAMPLE_FPS = 2  # 每秒抽 2 帧
MAX_SECONDS = 180  # 处理 3 分钟内的视频（覆盖 v07 的 2m20s，跳过 v08 长片）

SCORES = re.compile(r"_(\d+)s\.mp4$|_(\d+)m(\d+)s\.mp4$")


def video_seconds(name):
    m = SCORES.search(name)
    if m.group(1):
        return int(m.group(1))
    return int(m.group(2)) * 60 + int(m.group(3))


def main():
    videos = [v for v in sorted(os.listdir(VIDEO_DIR))
              if v.endswith(".mp4") and video_seconds(v) <= MAX_SECONDS]
    print(f"待处理 {len(videos)} 个视频（<= {MAX_SECONDS}s），抽帧率 {SAMPLE_FPS} fps")

    total = 0
    for v in videos:
        stem = v.rsplit("_", 1)[0]  # v01_17400350_2160x3840
        out_dir = os.path.join(FRAME_DIR, stem)

        # 已抽过帧的视频跳过（目录里已有 t*.jpg）
        if os.path.isdir(out_dir) and any(
                f.startswith("t") and f.endswith(".jpg")
                for f in os.listdir(out_dir)):
            print(f"{v} -> 已有帧，跳过")
            continue

        os.makedirs(out_dir, exist_ok=True)

        tmp_pattern = os.path.join(out_dir, "tmp_%04d.jpg")
        cmd = [FFMPEG, "-hide_banner", "-loglevel", "error",
               "-i", os.path.join(VIDEO_DIR, v),
               "-vf", f"fps={SAMPLE_FPS}",
               "-q:v", "2", tmp_pattern]
        subprocess.run(cmd, check=True)

        # tmp 序号 -> 实际秒数（fps 滤镜输出第 n 帧对应 n/SAMPLE_FPS 秒）
        for f in sorted(os.listdir(out_dir)):
            if not f.startswith("tmp_"):
                continue
            idx = int(f.split("_")[1].split(".")[0])
            sec = idx / SAMPLE_FPS
            os.rename(os.path.join(out_dir, f),
                      os.path.join(out_dir, f"t{sec:06.2f}s.jpg"))

        n = len([f for f in os.listdir(out_dir) if f.endswith(".jpg")])
        total += n
        print(f"{v} -> {out_dir}/ 共 {n} 帧")

    print(f"\n完成，共抽 {total} 帧，输出在 {FRAME_DIR}/")


if __name__ == "__main__":
    main()
