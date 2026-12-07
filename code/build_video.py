# -*- coding: utf-8 -*-
"""生成3—5分钟演示视频MP4（无旁白，含动态进度条）"""
from __future__ import annotations

import json
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "06_演示视频" / "题目E_演示视频_3-5分钟.mp4"
S2 = ROOT / "02_S2_建模验证"
S3 = ROOT / "03_S3_变更与页面"
FIG = ROOT / "04_图表"

FONT_PATH = "C:/Windows/Fonts/simhei.ttf"
W, H = 1280, 720
FPS = 12
SECONDS_PER_SLIDE = 50
TOTAL_SECONDS = SECONDS_PER_SLIDE * 4

summary = json.loads((S2 / "metrics_summary.json").read_text(encoding="utf-8"))
ind = summary["test_2025_lr_ind"]
base = summary["test_2025_lr"]
rf = summary["test_2025_rf"]
th = summary["threshold"]

slides = [
    {
        "title": "题目E：上市公司财务风险预警与可解释记分卡",
        "lines": [
            "202364069-王锐 ｜ 随机种子 20261015",
            "预测时点：第 t 年年报披露后 → 预测第 t+1 年风险警示",
            "数据：80家公司 × 3年 = 240条；正类 63 条，占 26.25%",
            "三步交付：S1 手算与泄漏排查 ｜ S2 建模验证 ｜ S3 变更与记分卡",
            "本视频约 200 秒，依次展示口径、模型、外推与交付",
        ],
    },
    {
        "title": "S1 口径设计与泄漏排查",
        "lines": [
            "主键 company_id + year 唯一，240 行无重复",
            "缺失 21 格（约0.42%）：训练期中位数填补，不以0填比率",
            "异常值：训练期 1%/99% 缩尾，验证期只套用训练期边界",
            "逐字段披露时点核查：20个原始字段预测时点均可得",
            "剔除项：risk_label 及任何标签衍生变量（非相关性理由）",
            "特征清单 22 项，覆盖偿债/盈利/营运/现金流/成长/治理六类",
        ],
    },
    {
        "title": "S2 建模验证与业务阈值",
        "lines": [
            f"滚动验证：2023→2024；2023—2024→2025（阈值 {th:.2f}）",
            f"混样LR：AUC={base['AUC']}  Recall={base['Recall']}  Precision={base['Precision']}  F1={base['F1']}",
            f"最终行业标准化LR：AUC={ind['AUC']}  Recall={ind['Recall']}  Precision={ind['Precision']}  F1={ind['F1']}",
            f"随机森林：AUC={rf['AUC']}  Recall={rf['Recall']}（未达0.70线）",
            f"行业标准化代价 {ind['cost_5to1']} 优于混样 {base['cost_5to1']}（漏判:误判=5:1）",
            "Top5：资产负债率、质押比例、非标审计、现金负债比、ROA",
        ],
    },
    {
        "title": "S3 变更响应与交付",
        "lines": [
            "新增20家公司；连续两年警示只计首次，11条样本由正改负",
            "变更单称新增1个行业，实际归一化后有新能源、建筑业两个未见行业",
            "v2合并含新行业：AUC=0.8500，Recall=0.8000；新增公司子集明显下降",
            "应对：重新校准 + 未见行业全局标准化回退 + 缩小适用范围 + 口径提示",
            "交付：可登录记分卡页面、3张图、8—12页报告、AI纠错记录、GitHub源码",
            "风险分仅作初筛，不是违约概率，不构成投资建议",
        ],
    },
]

font_big = ImageFont.truetype(FONT_PATH, 34)
font_mid = ImageFont.truetype(FONT_PATH, 22)
font_small = ImageFont.truetype(FONT_PATH, 17)


def make_slide(idx: int, progress: float) -> Image.Image:
    s = slides[idx]
    img = Image.new("RGB", (W, H), "#F4F6F9")
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W, 110], fill="#1F4E79")
    d.text((60, 32), s["title"], font=font_big, fill="white")
    d.text((60, 78), f"题目E · 演示 slides {idx + 1}/4", font=font_small, fill="#D6E4F0")
    y = 160
    for i, line in enumerate(s["lines"]):
        d.rounded_rectangle([60, y - 8, W - 60, y + 38], radius=8, fill="white", outline="#DCE3EA")
        d.text((82, y), f"{i + 1}. {line}", font=font_mid, fill="#1F2937")
        y += 62
    # 底部进度条
    d.rectangle([60, H - 72, W - 60, H - 58], fill="#DCE3EA")
    d.rectangle([60, H - 72, 60 + int((W - 120) * progress), H - 58], fill="#2F7DB8")
    d.text((60, H - 48), f"总进度 {progress * 100:.1f}% ｜ 202364069-王锐 ｜ 非投资建议", font=font_small, fill="#6B7280")
    return img


def frames():
    for si in range(4):
        for f in range(FPS * SECONDS_PER_SLIDE):
            local = (f + 1) / (FPS * SECONDS_PER_SLIDE)
            progress = (si + local) / 4
            yield np.array(make_slide(si, progress))


writer = imageio_ffmpeg.write_frames(
    str(OUT), size=(W, H), fps=FPS, codec="libx264",
    quality=6, output_params=["-pix_fmt", "yuv420p", "-movflags", "+faststart"],
)
writer.send(None)
for frame in frames():
    writer.send(frame)
writer.close()
print(f"video written: {OUT} ({TOTAL_SECONDS}s, {FPS}fps)")
