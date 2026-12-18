"""Write the CML model report (markdown + chart) for a pull request.

Usage: python ci/model_report.py BASE_REF OUT_DIR
Reads metrics/ from the working tree (this branch, after `dvc repro`) and from BASE_REF
(e.g. origin/main) through git, so it needs no DVC remote. Exits 0; the workflow reads
`gate.passed` itself to decide whether to fail.
"""

import json
import subprocess
import sys
from pathlib import Path


def from_ref(ref: str, path: str):
    try:
        return json.loads(subprocess.run(["git", "show", f"{ref}:{path}"], check=True,
                                         capture_output=True, text=True).stdout)
    except (subprocess.CalledProcessError, json.JSONDecodeError):
        return None


def dvc(*args: str) -> str:
    result = subprocess.run(["dvc", *args], capture_output=True, text=True)
    return result.stdout.strip() or "_No differences._"


def fmt(value) -> str:
    return f"{value:.4f}" if isinstance(value, float) else str(value)


def delta(new, old, lower_is_better: bool) -> str:
    if not isinstance(new, int | float) or not isinstance(old, int | float):
        return ""
    diff = new - old
    if abs(diff) < 1e-9:
        return "±0"
    better = diff < 0 if lower_is_better else diff > 0
    return f"{diff:+.4f} {'🟢' if better else '🔴'}"


def chart(branch: list[dict], base: list[dict] | None, out: Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return False
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharex=True)
    for ax, metric in zip(axes, ("precision", "recall", "ndcg")):
        ax.plot([r["k"] for r in branch], [r[metric] for r in branch], marker="o", label="this branch")
        if base:
            ax.plot([r["k"] for r in base], [r[metric] for r in base], marker="o", linestyle="--", label="base")
        ax.set_title(f"{metric} @ k")
        ax.set_xlabel("k")
        ax.grid(alpha=0.3)
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    return True


def main(base_ref: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    current = json.loads(Path("metrics/eval.json").read_text())
    base = from_ref(base_ref, "metrics/eval.json")
    gate = current["gate"]

    lines = ["## 🎬 Model report", ""]
    if "candidate_rmse" in gate:
        verdict = "✅ **passes**" if gate["passed"] else "❌ **fails**"
        lines += [
            f"Promotion gate vs the committed baseline {verdict} "
            f"(candidate RMSE must be ≤ baseline × {gate['tolerance']}, on {gate['rows']:,} held-out "
            "ratings neither model trained on).", "",
            "| | RMSE |", "|---|---|",
            f"| Candidate | {gate['candidate_rmse']:.4f} |",
            f"| Baseline (`models/versions/baseline`) | {gate['baseline_rmse']:.4f} |", "",
        ]
    else:
        lines += [f"⚠️ Baseline not compared: {gate.get('note', 'no overlap')}.", ""]

    rows = [
        ("Holdout RMSE", ("candidate", "rmse"), True),
        ("Holdout MAE", ("candidate", "mae"), True),
        ("Precision@10", ("ranking", "precision_at_10"), False),
        ("Recall@10", ("ranking", "recall_at_10"), False),
        ("NDCG@10", ("ranking", "ndcg_at_10"), False),
        ("Catalogue coverage@10", ("ranking", "coverage_at_10"), False),
    ]
    lines += [f"### This branch vs `{base_ref}`", ""]
    if base is None:
        lines += [f"_No metrics on `{base_ref}` yet; showing this branch only._", ""]
    lines += ["| Metric | This branch | Base | Change |", "|---|---|---|---|"]
    for label, (section, key), lower in rows:
        new = current.get(section, {}).get(key)
        old = (base or {}).get(section, {}).get(key)
        lines.append(f"| {label} | {fmt(new)} | {fmt(old) if old is not None else '–'} | {delta(new, old, lower)} |")
    lines += ["", "Ranking metrics score the model term alone over every movie a user did not rate in "
              "training; a held-out rating ≥ 4 counts as relevant.", ""]

    branch_plot = json.loads(Path("metrics/plots/ranking_at_k.json").read_text())
    if chart(branch_plot, from_ref(base_ref, "metrics/plots/ranking_at_k.json"), out / "ranking.png"):
        lines += ["![Ranking quality at k](./ranking.png)", ""]

    lines += ["<details><summary>Parameters changed</summary>", "", dvc("params", "diff", base_ref, "--md"),
              "", "</details>", "",
              "<details><summary>All metrics (dvc metrics diff)</summary>", "",
              dvc("metrics", "diff", base_ref, "--md"), "", "</details>"]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
