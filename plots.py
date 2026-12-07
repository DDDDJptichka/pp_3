"""Rebuild the figure and the metrics table using only the recorded CSV/JSON."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

ROOT = Path(__file__).resolve().parent
STYLES = {"Constant": ("#25588a", "-"), "Linear": ("#bb5723", "--"),
          "Cosine": ("#127964", "-.")}


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def main(folder):
    history = read_csv(folder / "history.csv")
    results = read_csv(folder / "final.csv")
    info = json.loads((folder / "run_info.json").read_text(encoding="utf-8"))
    seeds = info["seeds"]
    steps = list(range(1, info["optimizer_steps"] + 1))
    checkpoints = [0] + [n for n in steps if n % info["eval_interval"] == 0]
    fig, (lr_ax, loss_ax) = plt.subplots(2, 1, figsize=(7.1, 5.85), constrained_layout=True,
                                       gridspec_kw={"height_ratios": [0.84, 1.16]})
    summary = []
    for schedule, (color, line) in STYLES.items():
        rows = [r for r in results if r["schedule"] == schedule]
        if sorted(int(r["seed"]) for r in rows) != sorted(seeds):
            raise ValueError(f"Incomplete or duplicated runs for {schedule}")
        table = {(int(r["seed"]), int(r["step"])): r for r in history if r["schedule"] == schedule}
        rates = [1000 * float(table[seeds[0], s]["lr"]) for s in steps]
        losses = np.array([[float(table[seed, s]["validation_nll"]) for s in checkpoints]
                           for seed in seeds])
        avg, sd = losses.mean(axis=0), losses.std(axis=0, ddof=1)
        lr_ax.plot(steps, rates, color=color, linestyle=line, lw=2, label=schedule)
        loss_ax.plot(checkpoints, avg, color=color, linestyle=line, marker="o",
                     markersize=3.0, lw=1.8, label=schedule)
        loss_ax.fill_between(checkpoints, avg - sd, avg + sd, color=color, alpha=0.11, linewidth=0)
        record = {"schedule": schedule, "runs": len(rows)}
        for key in ("validation_nll", "test_nll", "test_ppl"):
            values = [float(r[key]) for r in rows]
            record[key + "_mean"] = mean(values)
            record[key + "_sd"] = stdev(values)
        summary.append(record)
    lr_ax.set(ylabel="LR, ×10⁻³", xlabel="Номер обновления", xlim=(1, steps[-1]),
              ylim=(-0.03, 1.10))
    lr_ax.set_xticks([1, 16, 32, 48, 64])
    lr_ax.legend(ncol=3, frameon=False, loc="lower left", bbox_to_anchor=(0, 0.01))
    loss_ax.axhline(info["target_nll"], ls=":", lw=0.95, color="#565e67")
    loss_ax.set(xlabel="Выполнено обновлений", ylabel="Валидационная NLL, нат/токен",
                xlim=(0, steps[-1]))
    loss_ax.set_xticks(checkpoints)
    loss_ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    for ax in (lr_ax, loss_ax):
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x, pos: f"{x:g}".replace(".", ",")))
        ax.grid(axis="y", alpha=0.22, linewidth=0.7)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=9)
    fig.savefig(folder / "curves.png", dpi=210)
    plt.close(fig)
    with (folder / "summary.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=summary[0].keys())
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved {folder / 'curves.png'} and {folder / 'summary.csv'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    main(parser.parse_args().results)