"""Draw the extension figures from the checked-in measurements and model samples."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np

BASE = Path(__file__).resolve().parent / "evidence/extensions"
NAVY, DIM, TEAL, BLUE, RUST = "#12304A", "#435E70", "#007C73", "#2665AB", "#B85125"
plt.rcParams.update({
    "text.color": NAVY, "axes.labelcolor": DIM, "axes.edgecolor": "#CEDCE4",
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.labelsize": 9, "axes.titleweight": "bold", "font.size": 10,
    "xtick.color": DIM, "ytick.color": DIM, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
    "pdf.fonttype": 42, "figure.facecolor": "#FFFFFF",
})
NAMES = dict(ddpm="DDPM", sm="SM-Dif", fm_dif="FM-Dif", control="FM-OT", mbot="Minibatch OT",
             cfg="Conditional FM-OT")
CLASSES = ["Plane", "Car", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"]


def load(name):
    return json.loads((BASE / f"{name}.json").read_text(encoding="utf8"))


def finish(fig, out, name, vector=False):
    fig.savefig(out / (name + ".png"), dpi=210, bbox_inches="tight", pad_inches=.06)
    if vector:
        fig.savefig(out / (name + ".pdf"), bbox_inches="tight", pad_inches=.06)
    plt.close(fig)


def mosaic(out, tag, tiles, rows, columns, side=.77, groups=()):
    n, m, h, w, channels = tiles.shape
    assert (n, m, h, w, channels) == (len(rows), len(columns), 32, 32, 3)
    assert tiles.dtype == np.uint8
    fig, ax = plt.subplots(figsize=(side*m, side*n))
    # All pixels are the model's quantized outputs. Nearest-neighbor display only.
    for r in range(n):
        for c in range(m):
            ax.imshow(tiles[r, c], extent=(c+.02,c+.98,r+.98,r+.02), interpolation="nearest")
    ax.set(xlim=(0,m), ylim=(n,0))
    ax.set_aspect("equal")
    ax.set_xticks(np.arange(m)+.5, columns)
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(n)+.5, rows)
    ax.tick_params(axis="both", pad=6)
    for k in groups:
        ax.axhline(k, color=TEAL, lw=.9)
    for spine in ax.spines.values():
        spine.set_visible(False)
    finish(fig, out, tag)


def paths(out):
    with np.load(BASE / "trajectories.npz", allow_pickle=False) as frames:
        methods = ("ddpm", "sm", "fm_dif", "control", "mbot")
        order = [(key, n) for n in (0, 1) for key in methods]
        arr = np.stack([frames[key][:, n] for key, n in order])
        mosaic(out, "progressions", arr, [f"{n+1}   {NAMES[k]}" for k,n in order],
               ["Noise", "0.2", "0.4", "0.6", "0.8", "End"], groups=(5,))
        mosaic(out, "progression", arr[:5], [NAMES[k] for k in methods],
               ["Noise", "0.2", "0.4", "0.6", "0.8", "End"], side=.93)
        rows = [(n,k) for n in range(3) for k in range(3)]
        arr = np.stack([frames[f"cfg-{k}"][-1, n*10:n*10+10] for n, k in rows])
        mosaic(out, "guidance", arr, [f"{n+1}    s = {k}" for n,k in rows], CLASSES, groups=(3,6))
        mosaic(out, "guidance_one", arr[:3], [f"s = {k}" for k in range(3)], CLASSES)
    with np.load(BASE / "examples.npz", allow_pickle=False) as imgs:
        cases = [(n,m) for n in (4,8,16) for m in ("control","mbot")]
        arr = np.stack([imgs[f"{key}-midpoint-{n}"][:10] for n,key in cases])
        mosaic(out, "low_budget", arr, [f"{n:2d}    {NAMES[k]}" for n,k in cases],
               [f"#{j+1}" for j in range(10)], groups=(2,4))


def tradeoffs(out):
    d = {x["case"]:x for x in load("sampling")}
    probe = load("class_probe")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
    for g in (ax,bx):
        g.grid(axis="y", color="#E4EBF1")
        g.yaxis.set_major_locator(MaxNLocator(5))
        g.margins(.12,.22)
    for k, color, marker in (("control",BLUE,"o"), ("mbot",TEAL,"D")):
        y = [d[f"{k}-midpoint-{n}"]["fid"] for n in (4,8,16)]
        ax.plot([0,1,2], y, color=color, marker=marker, lw=2, label=NAMES[k])
    ax.set_xticks([0,1,2],["4", "8", "16"])
    ax.set(xlabel="Network evaluations", ylabel="FID-50k")
    ax.set_title("Midpoint at matched cost", loc="left", fontsize=11)
    ax.legend(frameon=False, fontsize=9)
    x = [100*probe["generated"][str(k)]["accuracy"] for k in range(3)]
    y = [d[f"cfg-{k}"]["fid"] for k in range(3)]
    bx.plot(x,y,c="#9BB9C5", lw=1.5)
    for k,c in enumerate([BLUE,TEAL,RUST]):
        bx.scatter(x[k], y[k], color=c, s=54, edgecolors="white", zorder=4)
        bx.annotate(f"s = {k}", (x[k],y[k]), xytext=(0,9), textcoords="offset points",
                    color=c, fontsize=9, weight="bold", ha="center")
    bx.set(xlabel="Probe agreement with requested class (%)", ylabel="FID-50k")
    bx.set_title("Guidance on the same labels and noise", loc="left", fontsize=11)
    finish(fig,out,"tradeoffs",True)


def training(out):
    data = load("training")
    fig, axes = plt.subplots(1, 5, figsize=(12,2.65), layout="constrained")
    for ax,key in zip(axes,("control","mbot","cfg","ddpm","sm")):
        rows = data[key]["history"]
        x = np.array([r["step"] for r in rows])/1000
        y = np.array([r["loss"] for r in rows])
        ax.plot(x,y,color="#ADC6D1", lw=.85)
        med = np.median(np.lib.stride_tricks.sliding_window_view(y,11),axis=1)
        ax.plot(x[5:-5],med,color=TEAL, lw=1.5)
        ax.set_xticks([0,10,20,30])
        ax.set_yscale("log")
        ax.grid(axis="y",color="#E4EBF1")
        ax.set_title(NAMES[key],fontsize=10)
        ax.set_xlabel("Updates (thousands)")
    axes[0].set_ylabel("Logged objective")
    finish(fig,out,"training",True)


def pilots(out):
    data = load("pilot")["rows"]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.1), layout="constrained")
    for ax in (left, right):
        ax.grid(axis="y", color="#E4EBF1", which="both", alpha=.7)
        ax.set_xticks([5, 10, 20, 30])
        ax.set_xlabel("Updates (thousands)")
        ax.margins(.09, .1)
    for k, color, mark in zip(("ddpm", "sm", "control", "mbot"),
                              (RUST, "#775198", BLUE, TEAL), ("s", "^", "o", "D")):
        series = sorted((r for r in data if r["case"] == k), key=lambda r: r["ema_updates"])
        x = np.array([r["ema_updates"] for r in series])/1000
        left.plot(x, [r["kid"]*1000 for r in series], color=color, marker=mark, label=NAMES[k])
        right.plot(x, [r["mean_nfe"] for r in series], color=color, marker=mark)
    left.axhline(0, color=DIM, lw=.7)
    left.legend(frameon=False, fontsize=8.5)
    left.set_title("KID × 1,000   /   128 generated, 2,048 real", loc="left", fontsize=11)
    right.set_title("Dopri5 evaluations   /   one batch of 128", loc="left", fontsize=11)
    right.set_yscale("log")
    finish(fig, out, "pilots", True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    paths(args.out)
    tradeoffs(args.out)
    training(args.out)
    pilots(args.out)


if __name__ == "__main__":
    main()
