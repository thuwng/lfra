"""Assemble the antibody-ablation result table.

Combines the sources into the one LaTeX table the write-up uses, per split and
averaged over the five seeds:

* the full LFRA reference, read from the completed checkpoints'
  ``final_metrics.json`` (the established baseline);
* the blind-trained reference (``lfra_no_antibody_*``), LFRA retrained with the
  antibody removed, read from its runs' ``final_metrics.json``;
* blind inference on the full checkpoints, read from ``blind_eval.py``'s JSON, one
  row per variant -- ``zero``, ``mean``, ``mismatched`` and ``dispersion`` (the
  prediction under an unknown antibody, averaged over the donors).

Every row is reported at the threshold each underlying run deployed, on the test
split.  Per column the best mean is bolded and the runner-up underlined; all five
metrics are higher-is-better.  The dispersion variant's threshold-free cross-donor
spread does not fit the metric columns, so it is printed as a compact block below
the table.  A source that has not been produced yet is skipped with a note rather
than failing, so the table can be rebuilt as each stage lands.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

SPLITS = ("group", "ratio")
SEEDS = tuple(range(42, 47))
COLUMNS = (("mcc", r"$\mathrm{MCC}$"), ("precision", r"$\mathrm{Precision}$"),
           ("recall", r"$\mathrm{Recall}$"), ("auroc", r"$\mathrm{AUROC}$"),
           ("f1", r"$\mathrm{F1}$"))
VARIANTS = ("zero", "mean", "mismatched", "dispersion")
VARIANT_LABELS = {"zero": r"LFRA w/o Ab (zero)", "mean": r"LFRA w/o Ab (mean)",
                  "mismatched": r"LFRA w/o Ab (mismatched)",
                  "dispersion": r"LFRA w/o Ab (dispersion)"}
BLIND_TRAIN_PREFIX = "lfra_no_antibody"


def mean_std(values: Sequence[float]) -> Tuple[float, float]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan")
    mean = sum(values) / n
    if n == 1:
        return mean, 0.0
    variance = sum((value - mean) ** 2 for value in values) / (n - 1)
    return mean, math.sqrt(variance)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def tuned_metrics(entry: Dict[str, Any]) -> Dict[str, float]:
    return {name: float(entry[name]) for name, _ in COLUMNS}


def load_full(root: Path, split: str) -> Dict[int, Dict[str, float]]:
    """Full LFRA test metrics per seed, straight from the trained checkpoints."""

    per_seed: Dict[int, Dict[str, float]] = {}
    if not root.is_dir():
        return per_seed
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        metrics_path = directory / "final_metrics.json"
        if not metrics_path.is_file():
            continue
        metrics = read_json(metrics_path)
        if str(metrics.get("split")) != split or metrics.get("seed") not in SEEDS:
            continue
        config_path = directory / "config.resolved.json"
        if config_path.is_file() and "ablation" in read_json(config_path):
            continue
        per_seed[int(metrics["seed"])] = tuned_metrics(metrics["test_metrics_tuned"])
    return per_seed


def load_blind_train(root: Path, split: str) -> Dict[int, Dict[str, float]]:
    """Blind-trained LFRA test metrics per seed; the run's own metrics are already blind."""

    per_seed: Dict[int, Dict[str, float]] = {}
    if not root.is_dir():
        return per_seed
    for directory in sorted(p for p in root.iterdir()
                            if p.is_dir() and p.name.startswith(BLIND_TRAIN_PREFIX)):
        config_path = directory / "config.resolved.json"
        metrics_path = directory / "final_metrics.json"
        if not metrics_path.is_file():
            continue
        if config_path.is_file() and "ablation" not in read_json(config_path):
            continue
        metrics = read_json(metrics_path)
        if str(metrics.get("split")) != split or metrics.get("seed") not in SEEDS:
            continue
        per_seed[int(metrics["seed"])] = tuned_metrics(metrics["test_metrics_tuned"])
    return per_seed


def load_blind_inference(path: Path, split: str) -> Tuple[Dict[str, Dict[int, Dict[str, float]]],
                                                          Dict[str, List[float]], Dict[str, List[float]]]:
    """Per-variant blind-inference metrics per seed, plus the dispersion spread.

    Returns ``(per_variant_metrics, dispersion_std, dispersion_disagreement)`` where
    the last two map the dispersion variant to its per-seed cross-donor probability
    std and decision-disagreement rate, for the block below the table.
    """

    per_variant: Dict[str, Dict[int, Dict[str, float]]] = {}
    disp_std: Dict[str, List[float]] = {"probability_std_mean": [], "decision_disagreement_rate": []}
    if not path.is_file():
        return per_variant, disp_std["probability_std_mean"], disp_std["decision_disagreement_rate"]
    for run in read_json(path).get("runs", []):
        if str(run.get("split")) != split or run.get("seed") not in SEEDS:
            continue
        for variant, block in run.get("variants", {}).items():
            per_variant.setdefault(variant, {})[int(run["seed"])] = tuned_metrics(block["metrics_tuned"])
            if variant == "dispersion" and "cross_donor" in block:
                disp_std["probability_std_mean"].append(float(block["cross_donor"]["probability_std_mean"]))
                disp_std["decision_disagreement_rate"].append(
                    float(block["cross_donor"]["decision_disagreement_rate"]))
    return per_variant, disp_std["probability_std_mean"], disp_std["decision_disagreement_rate"]


def summarize(per_seed: Dict[int, Dict[str, float]]) -> Optional[Dict[str, Tuple[float, float]]]:
    if not per_seed:
        return None
    return {name: mean_std([metrics[name] for metrics in per_seed.values()])
            for name, _ in COLUMNS}


def format_cell(mean: float, std: float, rank: int) -> str:
    body = f"{mean:.3f}\\pm{std:.3f}"
    if rank == 0:
        return rf"$\mathbf{{{body}}}$"
    if rank == 1:
        return rf"$\underline{{{body}}}$"
    return f"${body}$"


def build_split_block(split: str, rows: Sequence[Tuple[str, Optional[Dict[str, Tuple[float, float]]]]]) -> List[str]:
    present = [(label, summary) for label, summary in rows if summary is not None]
    lines: List[str] = [r"\midrule", rf"\multicolumn{{6}}{{l}}{{\textit{{{split}}}}} \\"]
    if not present:
        lines.append(r"\multicolumn{6}{l}{no results yet} \\")
        return lines
    # Rank each column across the present rows (higher mean is better), so the best is
    # bolded and the runner-up underlined independently per metric.
    rank_by_label: Dict[str, Dict[str, int]] = {label: {} for label, _ in present}
    for name, _ in COLUMNS:
        ordered = sorted(present, key=lambda pair: -pair[1][name][0])
        for position, (label, _) in enumerate(ordered):
            rank_by_label[label][name] = position
    for label, summary in present:
        cells = [format_cell(summary[name][0], summary[name][1], rank_by_label[label][name])
                 for name, _ in COLUMNS]
        lines.append(label + " & " + " & ".join(cells) + r" \\")
    return lines


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full-root", required=True,
                        help="directory of the completed full LFRA checkpoints")
    parser.add_argument("--blind-train-root",
                        help="runs root holding lfra_no_antibody_* training runs")
    parser.add_argument("--blind-inference", help="blind_eval.py results JSON")
    parser.add_argument("--output", help="also write the table to this file")
    args = parser.parse_args(argv)

    full_root = Path(args.full_root).expanduser()
    blind_train_root = Path(args.blind_train_root).expanduser() if args.blind_train_root else Path()
    blind_inference_path = Path(args.blind_inference).expanduser() if args.blind_inference else Path()

    header = [r"\begin{tabular}{l" + "c" * len(COLUMNS) + "}", r"\toprule",
              "Method " + " ".join(f"& {title}" for _, title in COLUMNS) + r" \\"]
    lines: List[str] = list(header)
    notes: List[str] = []
    dispersion_lines: List[str] = []
    for split in SPLITS:
        rows: List[Tuple[str, Optional[Dict[str, Tuple[float, float]]]]] = [
            ("LFRA", summarize(load_full(full_root, split))),
            (r"LFRA w/o Ab (retrained)",
             summarize(load_blind_train(blind_train_root, split)) if args.blind_train_root else None),
        ]
        per_variant, disp_std, disp_disagree = (
            load_blind_inference(blind_inference_path, split) if args.blind_inference
            else ({}, [], []))
        for variant in VARIANTS:
            rows.append((VARIANT_LABELS[variant], summarize(per_variant.get(variant, {}))))
        for label, summary in rows:
            if summary is None:
                notes.append(f"{split}: missing {label}")
        lines.extend(build_split_block(split, rows))
        if disp_std:
            dispersion_lines.append(
                f"{split}: dispersion cross-donor probability std "
                f"{mean_std(disp_std)[0]:.4f}, decision disagreement "
                f"{mean_std(disp_disagree)[0]:.4f}")
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    table = "\n".join(lines)
    print(table)
    if dispersion_lines:
        print("\n% dispersion (threshold-free antibody conditioning):")
        for line in dispersion_lines:
            print(f"%   {line}")
    if notes:
        print("\n% notes:", "; ".join(notes))
    if args.output:
        output = Path(args.output).expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(table + "\n")
        print(f"\nwrote {output}")


if __name__ == "__main__":
    main()
