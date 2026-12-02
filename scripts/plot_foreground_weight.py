"""Plot paired held-out foreground F1 values from the study JSON at 300 dpi."""

import argparse
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding="utf8"))
    values = {(r["seed"], r["weight"]): r["test"]["pixels"]["f1"] for r in report["runs"]}
    seeds = sorted({seed for seed, _ in values})
    if not seeds or set(values) != {(seed, w) for seed in seeds for w in (1, 4)}:
        raise ValueError("Each seed must have results for both weighting conditions")
    img = Image.new("RGB", (1920, 1050), "white")
    draw = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=43)
    small = ImageFont.load_default(size=35)
    top, bottom, left, right = 105, 835, 240, 1720
    for n in range(6):
        y = bottom - (bottom - top) * n / 5
        draw.line((left, y, right, y), fill="#d8dde3", width=3)
        draw.text((left - 15, y), f"{n / 5:.1f}", fill="black", font=small, anchor="rm")
    draw.line((left, top, left, bottom, right, bottom), fill="black", width=4)
    draw.text((left, 40), "Held-out foreground F1", fill="black", font=font)
    colors = ("#246394", "#a44d24")
    for i, seed in enumerate(seeds):
        center = left + (right - left) * (i + 0.5) / len(seeds)
        for j, weight in enumerate((1, 4)):
            y = bottom - (bottom - top) * values[seed, weight]
            x = center + (j - 0.5) * 145
            draw.rectangle((x - 65, y, x + 65, bottom), fill=colors[j])
        draw.text((center, bottom + 30), str(seed), fill="black", font=small, anchor="mt")
    draw.text(((left + right) / 2, 945), "Training seed", fill="black", font=font, anchor="mt")
    for j, weight in enumerate((1, 4)):
        x = 1040 + j * 330
        draw.rectangle((x, 44, x + 34, 78), fill=colors[j])
        draw.text((x + 50, 43), f"Weight {weight}", fill="black", font=small)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    img.save(args.output, dpi=(300, 300))


if __name__ == "__main__":
    main()
