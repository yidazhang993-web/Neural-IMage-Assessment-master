"""
字幕烧录：把逐帧美学评分以字幕形式烧进视频，生成带分数显示的回放版。
输入：video-test/ 里的视频名（不含扩展名，如 v01_17400350_2160x3840_8s）
      frame_scores.csv（score_frames.py 的输出）
输出：scored_{视频名}.mp4（根目录）
运行：D:\anaconda3\envs\pytorch\python.exe burn_scores.py v01_17400350_2160x3840_8s
"""

import os
import subprocess
import sys

import pandas as pd

FFMPEG = r"C:\Users\Administrator\.local\bin\ffmpeg.exe"
VIDEO_DIR = "video-test"
SCORES_CSV = os.path.join("csvs", "frame_scores.csv")
SUBTITLES_DIR = "subtitles"

ASS_HEADER = """[Script Info]
Script Type: V4.00+
PlayResX: 1920
PlayResY: 1080

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, Bold, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV
Style: Score,Arial,54,&H00FFFFFF,1,1,2,0,9,60,60,40

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def sec2ass(t):
    """秒 -> ASS 时间 H:MM:SS.cc"""
    h = int(t // 3600)
    m = int((t % 3600) // 60)
    s = t % 60
    return f"{h}:{m:02d}:{int(s):02d}.{int(round((s - int(s)) * 100)):02d}"


def main():
    if len(sys.argv) != 2:
        print("用法: python burn_scores.py <视频名，如 v01_17400350_2160x3840_8s>")
        sys.exit(1)

    stem = sys.argv[1]
    video = os.path.join(VIDEO_DIR, stem + ".mp4")
    if not os.path.isfile(video):
        print(f"找不到视频: {video}")
        sys.exit(1)

    # 该视频的评分曲线（tag = frames 目录名 = stem 去掉时长后缀）
    df = pd.read_csv(SCORES_CSV)
    tag = stem.rsplit("_", 1)[0]
    g = df[df["video"] == tag].sort_values("time")
    if g.empty:
        print(f"frame_scores.csv 里没有 {tag} 的评分，先跑 score_frames.py")
        sys.exit(1)

    # 生成 ASS：每帧分数持续 0.5 秒（下一帧时间前）
    ass_path = os.path.join(SUBTITLES_DIR, f"score_{tag}.ass")
    os.makedirs(SUBTITLES_DIR, exist_ok=True)
    lines = [ASS_HEADER]
    times = g["time"].tolist()
    scores = g["score"].tolist()
    for i, (t, score) in enumerate(zip(times, scores)):
        end = times[i + 1] if i + 1 < len(times) else t + 0.5
        lines.append(f"Dialogue: 0,{sec2ass(t)},{sec2ass(end)},Score,,0,0,0,,{score:.2f}")
    with open(ass_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"字幕: {ass_path}（{len(g)} 条，分数范围 {scores and f'{min(scores):.2f}~{max(scores):.2f}'}）")

    # 烧录（注意 filter 里路径用正斜杠），输出到 scored_videos/
    os.makedirs("scored_videos", exist_ok=True)
    out = os.path.join("scored_videos", f"scored_{stem}.mp4")
    cmd = [FFMPEG, "-hide_banner", "-loglevel", "error", "-y",
           "-i", video,
           "-vf", f"subtitles=filename={ass_path.replace(os.sep, '/')}",
           "-c:a", "copy",
           out]
    subprocess.run(cmd, check=True)
    print(f"完成: {out}")


if __name__ == "__main__":
    main()
