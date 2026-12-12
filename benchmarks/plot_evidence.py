"""Regenerate the vector plots in the report using the checked-in measurements."""
from pathlib import Path
import argparse
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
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
