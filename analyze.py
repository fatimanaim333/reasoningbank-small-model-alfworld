"""Summarise runs/ into a results table + figures.

  python analyze.py --runs runs --out results
Produces results/summary.md, results/by_type.md, results/learning_curve.png, results/judge_quality.md
"""
import argparse
import glob
import json
import os

import numpy as np


def load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def summarise(name, rows):
    won = np.array([r["won"] for r in rows], dtype=float)
    steps = np.array([r["steps"] for r in rows], dtype=float)
    succ_steps = steps[won == 1]
    labeled = [r for r in rows if r["label"] is not None]
    out = {
        "run": name, "n": len(rows),
        "SR%": 100 * won.mean() if len(rows) else float("nan"),
        "SR_95ci": 196 * np.sqrt(won.mean() * (1 - won.mean()) / max(len(rows), 1)),
        "steps_all": steps.mean() if len(rows) else float("nan"),
        "steps_succ": succ_steps.mean() if len(succ_steps) else float("nan"),
        "agent_tok/task": np.mean([r["agent_tokens"] for r in rows]),
        "mem_tok/task": np.mean([r["memory_tokens"] for r in rows]),
        "bank_items": rows[-1]["bank_items"] if rows else 0,
    }
    if labeled:
        y = np.array([r["won"] for r in labeled])
        p = np.array([r["label"] == "success" for r in labeled])
        tp, fp, fn = (y & p).sum(), (~y & p).sum(), (y & ~p).sum()
        out.update({"label_acc%": 100 * (y == p).mean(),
                    "label_prec%": 100 * tp / max(tp + fp, 1),
                    "label_rec%": 100 * tp / max(tp + fn, 1)})
    return out


def md_table(dicts, keys):
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    for d in dicts:
        cells = []
        for k in keys:
            v = d.get(k, "")
            cells.append(f"{v:.1f}" if isinstance(v, (float, np.floating)) else str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    runs = {os.path.basename(os.path.dirname(p)): load(p) for p in sorted(glob.glob(f"{a.runs}/*/results.jsonl"))}
    summ = [summarise(k, v) for k, v in runs.items()]
    keys = ["run", "n", "SR%", "SR_95ci", "steps_all", "steps_succ", "agent_tok/task", "mem_tok/task", "bank_items",
            "label_acc%", "label_prec%", "label_rec%"]
    with open(f"{a.out}/summary.md", "w") as f:
        f.write(md_table(summ, keys) + "\n")
    print(md_table(summ, keys))

    types = sorted({r["task_type"] for v in runs.values() for r in v})
    bt = []
    for k, v in runs.items():
        d = {"run": k}
        for t in types:
            rs = [r["won"] for r in v if r["task_type"] == t]
            d[t] = 100 * np.mean(rs) if rs else float("nan")
        bt.append(d)
    with open(f"{a.out}/by_type.md", "w") as f:
        f.write(md_table(bt, ["run"] + types) + "\n")

    # does a retrieved FAILURE memory help? success rate conditioned on retrieved label
    cond = []
    for k, v in runs.items():
        for lab in ("success", "failure"):
            rs = [r["won"] for r in v if r["retrieved_labels"] and r["retrieved_labels"][0] == lab]
            if rs:
                cond.append({"run": k, "top1_retrieved": lab, "n": len(rs), "SR%": 100 * np.mean(rs)})
    with open(f"{a.out}/conditional_on_retrieval.md", "w") as f:
        f.write(md_table(cond, ["run", "top1_retrieved", "n", "SR%"]) + "\n")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(7, 4))
        for k, v in runs.items():
            won = np.array([r["won"] for r in v], dtype=float)
            ax.plot(np.arange(1, len(won) + 1), np.cumsum(won) / np.arange(1, len(won) + 1), label=k)
        ax.set_xlabel("tasks seen (streaming order)")
        ax.set_ylabel("cumulative success rate")
        ax.legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(f"{a.out}/learning_curve.png", dpi=160)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()
