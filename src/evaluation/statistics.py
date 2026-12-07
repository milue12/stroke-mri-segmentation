"""Saved-result plots and paired volume resampling. No model dependency."""
import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

COLORS = ("#35628f", "#248778", "#b85840")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def paired_bootstrap(delta, reps=20000, seed=20261110):
    delta = np.asarray(delta, dtype=float)
    if delta.ndim != 1 or not delta.size or not np.isfinite(delta).all() or reps < 1:
        raise ValueError("Expected a nonempty, finite vector of paired Dice differences.")
    indices = np.random.default_rng(seed).integers(len(delta), size=(reps, len(delta)))
    low, high = np.quantile(delta[indices].mean(axis=1), [.025, .975])
    return dict(n=len(delta), delta=float(delta.mean()), ci_low=float(low), ci_high=float(high),
                resamples=reps, seed=seed)


def paired_dice_csv(left, right):
    """Read counts exported by Notebook 04; pair positive volumes by (case, cohort)."""
    def index(path):
        result = {}
        for r in read_csv(path):
            key = r["case"], r["cohort"]
            if key in result:
                raise ValueError("Duplicate case/cohort in input CSV.")
            tp, pred, target = (int(r[k]) for k in ("tp", "pred", "target"))
            if (not 0 <= tp <= min(pred, target) or r["cohort"] not in ("IS", "NC")
                    or (target > 0) != (r["cohort"] == "IS")):
                raise ValueError("Invalid counts or cohort.")
            result[key] = (target, 2*tp/(pred+target) if target else None)
        return result

    a, b = index(left), index(right)
    if a.keys() != b.keys() or any(a[k][0] != b[k][0] for k in a):
        raise ValueError("Input CSVs cover different cases or target counts.")
    if sum(k[1] == "IS" for k in a) != 200 or sum(k[1] == "NC" for k in a) != 200:
        raise ValueError("Expected 200 positive and 200 control development volumes.")
    return np.asarray([b[k][1]-a[k][1] for k in a if k[1] == "IS"])


def result_chart(rows):
    image = Image.new("RGB", (1050, 540), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=19)
    draw.text((32, 28), "Seed 42 | Best development Dice within 24k updates", fill="#182538",
              font=ImageFont.load_default(size=27))
    labels = {"M_H1_25": "H1 25%", "M_H1_50": "H1 50%", "M_H1_100": "H1 100%",
              "M_H3_R3": "H3 R3", "M_H3_R5": "H3 R5"}
    for i in range(6):
        x = 170 + 135*i
        draw.line((x, 86, x, 453), fill="#dce5ec", width=2)
        draw.text((x, 463), f"{i/5:.1f}", fill="#53657b", font=font, anchor="mt")
    for i, row in enumerate(rows):
        y = 99 + 72*i
        draw.text((32, y+12), labels[row["experiment"]], fill="#182538", font=font)
        for j, model in enumerate(("small", "medium")):
            top = y + 23*j
            value = float(row[f"{model}_dice"])
            x = 170 + 675*value
            draw.rectangle((170, top, x, top+16), fill=COLORS[j])
            draw.text((x+9, top+8), f"{value:.4f}", fill="#182538", font=font, anchor="lm")
    for i, label in enumerate(("Small", "Medium")):
        x = 170+125*i
        draw.rectangle((x, 500, x+16, 516), fill=COLORS[i])
        draw.text((x+23, 498), label, fill="#182538", font=font)
    return image


def panel(images, labels):
    out = Image.new("RGB", (256*len(images), 286), "white")
    draw = ImageDraw.Draw(out)
    for j, (image, label) in enumerate(zip(images, labels)):
        out.paste(Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB"), (256*j, 30))
        draw.text((256*j+8, 6), label, fill="#182538", font=ImageFont.load_default(size=17))
    return out


def plot_masks(variants):
    images = []
    for points in variants.values():
        mask = np.zeros((256, 256), dtype=np.uint8)
        if points:
            x, y = np.asarray(points).T
            mask[y, x] = 255
        images.append(mask)
    return panel(images, [key.upper() for key in variants])


def plot_prediction(image, target, prediction):
    return panel([image, target.astype(np.uint8)*255, prediction.astype(np.uint8)*255],
                 ["DWI", "Original Polygon", "Prediction"])
