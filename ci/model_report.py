"""Write the CML model report (markdown, plus a chart for the workflow artifacts).

Usage: python ci/model_report.py BASE_LABEL BASE_GIT_REF BASE_DIR OUT_DIR

Reads metrics/ from the working tree (this branch, after `dvc repro`) and from BASE_DIR, a
checkout of the base branch on which the workflow also ran `dvc repro` on the same runner.
Training is not bit-identical across machines (RMSE moved by ~0.008 between a laptop and the
GitHub runner), so both sides are measured in the same place rather than comparing with
numbers committed from elsewhere. Tables only: CML's image host is gone, so the chart is
uploaded as an artifact instead of embedded. Exits 0; the workflow reads `gate.passed` itself.
"""

import json
import subprocess
import sys
from pathlib import Path


def load(base_dir: Path | None, path: str):
    file = (base_dir / path) if base_dir else Path(path)
    try:
        return json.loads(file.read_text())
    except (OSError, json.JSONDecodeError):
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


def main(base_ref: str, base_git_ref: str, base_dir: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    current = load(None, "metrics/eval.json")
    base = load(Path(base_dir), "metrics/eval.json")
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
        lines += [f"_`{base_ref}` has no model pipeline yet; showing this branch only._", ""]
    lines += ["| Metric | This branch | Base | Change |", "|---|---|---|---|"]
    for label, (section, key), lower in rows:
        new = current.get(section, {}).get(key)
        old = (base or {}).get(section, {}).get(key)
        lines.append(f"| {label} | {fmt(new)} | {fmt(old) if old is not None else '–'} | {delta(new, old, lower)} |")
    lines += ["", "Ranking metrics score the model term alone over every movie a user did not rate in "
              "training; a held-out rating ≥ 4 counts as relevant.", ""]

    branch_plot = load(None, "metrics/plots/ranking_at_k.json")
    base_plot = load(Path(base_dir), "metrics/plots/ranking_at_k.json")
    base_by_k = {r["k"]: r for r in base_plot or []}
    lines += ["<details><summary>Ranking at k</summary>", "",
              "| k | Precision | Recall | NDCG |" + (" Base NDCG |" if base_by_k else ""),
              "|---|---|---|---|" + ("---|" if base_by_k else "")]
    for r in branch_plot:
        row = f"| {r['k']} | {r['precision']:.4f} | {r['recall']:.4f} | {r['ndcg']:.4f} |"
        if base_by_k:
            row += f" {base_by_k[r['k']]['ndcg']:.4f} |" if r["k"] in base_by_k else " – |"
        lines.append(row)
    lines += ["", "</details>", ""]
    chart(branch_plot, base_plot, out / "ranking.png")  # uploaded with the workflow artifacts

    lines += ["<details><summary>Parameters changed</summary>", "", dvc("params", "diff", base_git_ref, "--md"),
              "", "</details>"]
    (out / "report.md").write_text("\n".join(lines) + "\n")
    print((out / "report.md").read_text())


if __name__ == "__main__":
    main(*sys.argv[1:5])
