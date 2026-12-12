"""Regenerate the vector plots in the report using the checked-in measurements."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, NullFormatter
import numpy as np

HERE = Path(__file__).resolve().parent
INK, TEAL, GOLD, BLUE, GRAY = "#12304A", "#007C73", "#C55B27", "#2665AB", "#52677C"
plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "font.size":10,
                     "axes.labelcolor":INK, "text.color":INK, "xtick.color":GRAY,
                     "ytick.color":GRAY, "axes.spines.top":False, "axes.spines.right":False,
                     "axes.edgecolor":"#9DB0BB", "axes.titleweight":"bold"})


def read(f):
    return json.loads(f.read_text(encoding="utf8"))


def export(fig, dest):
    fig.savefig(dest, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)


def tradeoff(data, out):
    rows = read(data / "samplers_50000.json")["rows"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.25), sharey=True, layout="constrained")
    for j, (ax, key, label) in enumerate(zip(axes, ("nfe", "wall_seconds"),
                                            ("Mean NFE", "Sampling wall time (min)"))):
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DEE6EB")
        for i, row in enumerate(rows):
            x = row[key] / (60 if j else 1)
            y = row["fid"]
            color = (BLUE, TEAL, GOLD, GOLD, GOLD, INK)[i]
            ax.scatter(x, y, s=58, color=color, marker="o" if i<2 else "s", edgecolors="white", zorder=5)
            name = ["Native Dopri5","torchdiffeq","Uniform RK4","Power RK4","Tail RK4","VP exp."][i]
            dx, dy, ha = [(-4,10,"right"),(-5,-17,"right"),(10,-2,"left"),(10,-2,"left"),
                          (9,4,"left"),(9,4,"left")][i]
            ax.annotate(name, (x,y), xytext=(dx,dy), textcoords="offset points", ha=ha, fontsize=9, color=color)
        ax.set(xlabel=label, ylim=(7.27,8.095), xlim=(0, 130 if j else 1650))
    axes[0].set_ylabel("TF-GAN FID  /  50k generated")
    export(fig, out / "cost.pdf")


def solver_error(data, out):
    rows = read(data / "solver_study.json")["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.23), layout="constrained", sharey=True)
    for ax, method in zip(axes, ("sm_dif","fm_dif","fm_ot")):
        ax.grid(axis="y", color="#DEE6EB")
        ax.set_title(method.replace("_","-").replace("fm","FM").replace("sm","SM").replace("dif","Dif").replace("ot","OT"), fontsize=11)
        for name, color, marker in [("euler",BLUE,"o"),("midpoint",TEAL,"s"),("rk4",GOLD,"^")]:
            items = [x for x in rows if x["solver"]==name and x["model"]==method]
            ns = sorted(set(x["nfe"] for x in items))
            vs = np.array([[x["trajectory_mse"] for x in items if x["nfe"]==n] for n in ns])
            ax.loglog(ns, vs.mean(1), color=color, label=name.capitalize() if name!="rk4" else "RK4",
                      marker=marker, markersize=5, lw=1.8)
            ax.fill_between(ns, vs.min(1), vs.max(1), color=color, alpha=.16, linewidth=0)
        ax.set_xticks(ns)
        ax.tick_params(which="minor", bottom=False)
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.set_xlabel("Measured NFE")
    axes[0].set_ylabel("Two-time MSE vs. RK4 (1000 NFE)")
    axes[-1].legend(frameon=False, fontsize=9, loc="lower left")
    export(fig, out / "error.pdf")


def terminal(data, out):
    r = read(data / "time_391000.json")
    a,b = r["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(10, 2.14), layout="constrained")
    for ax, key, title, fmt in zip(axes, ("nfe","fid","wall_seconds"),
            ("Mean NFE","TF-GAN FID","Wall time (s)"), (".2f",".4f",",d")):
        values = [a[key], b[key]]
        ax.barh([1,0], values, color=[BLUE,TEAL], height=.55)
        for j,x in enumerate(values):
            ax.text(.04*max(values),1-j, format(x,fmt),ha="left",va="center",color="white",weight="bold",fontsize=12)
        ax.set_xlim(0,max(values)*1.04)
        ax.set_yticks([1,0], ["Physical","Log time"] if key=="nfe" else ["",""])
        ax.set_title(title,loc="left", fontsize=11)
        ax.tick_params(axis="both",length=0)
        ax.set_xticks([])
        for edge in ax.spines.values():
            edge.set_visible(False)
    export(fig, out/"time.pdf")


def paired_grid(data, out):
    """Visualize every fixed-budget condition without dropping unstable cases."""
    rows = read(data / "paired_30000.json")["rows"]
    fixed = [r for r in rows if r["budget"] is not None]
    if len(fixed) != 18:
        raise ValueError("Need both paths, three solvers and three budgets")
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 5.55), layout="constrained")
    for i, name in enumerate(("fm_ot", "fm_dif")):
        path = [r for r in fixed if r["method"] == name]
        values = [r["fid"] for r in path]
        ref = next(r["fid"] for r in rows if r["method"] == name and r["solver"] == "dopri5")
        # Keep the same vertical scale within each row. The two paths need not have similar FID.
        values.append(ref)
        log_axis = max(values) / min(values) > 4
        for j, ax in enumerate(axes[i]):
            ax.grid(axis="y", color="#dfe7ec", linewidth=.7)
            ax.set_axisbelow(True)
            if log_axis:
                ax.set_yscale("log")
                ax.yaxis.set_major_formatter(ScalarFormatter())
                lo, hi = min(values)/1.15, max(values)*1.15
                ax.set_ylim(lo, hi)
                ax.set_yticks([t for t in (5, 7, 10, 15, 20, 30, 50, 100, 150, 200) if lo <= t <= hi])
                ax.yaxis.set_minor_formatter(NullFormatter())
            else:
                span = max(max(values) - min(values), .1)
                ax.set_ylim(min(values)-span*.13, max(values)+span*.13)
            ax.axhline(ref, color="#798b9a", lw=1.3, ls=(0, (4, 3)), label="Adaptive FID")
            for solver, color, marker in (("euler", BLUE, "o"), ("midpoint", TEAL, "s"), ("rk4", GOLD, "^")):
                points = sorted([r for r in path if r["solver"] == solver],key=lambda r:r["budget"])
                x = [r["mean_nfe"] if not j else r["sampler_gpu_seconds"]/50 for r in points]
                y = [r["fid"] for r in points]
                ax.plot(x, y, color=color, marker=marker, lw=1.9, markersize=6.6,
                        markeredgecolor="white", markeredgewidth=.7, label="RK4" if solver=="rk4" else solver.title())
            if not j:
                ax.set_xticks([16,32,64])
                ax.set_xlim(12,68)
            if not i:
                ax.set_title("Matched network calls" if not j else "Measured sampling cost",
                             loc="left", fontsize=11, pad=9)
            else:
                ax.set_xlabel("NFE per image" if not j else "GPU-seconds per 1,000 images")
            if not j:
                ax.set_ylabel(("FM-OT" if not i else "FM-Dif")+"   /   FID"+(" (log)" if log_axis else ""))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles[1:]+handles[:1], labels[1:]+labels[:1], ncol=4, loc="upper center",
               bbox_to_anchor=(.5,1.083), frameon=False)
    export(fig,out/"grid.pdf")


def paired_examples(data, out):
    from PIL import Image
    with np.load(data / "paired_examples.npz", allow_pickle=False) as ar:
        canvas = np.full((98, 538, 3), 255, np.uint8)
        for x0, key in [(0, "dopri5_fm_ot"), (275, "dopri5_fm_dif")]:
            for i, a in enumerate(ar[key]):
                y, x = divmod(i, 8)
                canvas[y*33:y*33+32, x0+x*33:x0+x*33+32] = a
    Image.fromarray(canvas).resize((2152, 392), resample=Image.Resampling.NEAREST).save(out/"paired.png")


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=HERE / "evidence")
    p.add_argument("--out", type=Path, default=HERE.parent / "outputs/plots")
    args=p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    tradeoff(args.data,args.out)
    terminal(args.data,args.out)
    if (args.data/"solver_study.json").is_file():
        solver_error(args.data,args.out)
    if (args.data/"paired_30000.json").is_file():
        paired_grid(args.data,args.out)
    if (args.data/"paired_examples.npz").is_file():
        paired_examples(args.data,args.out)
