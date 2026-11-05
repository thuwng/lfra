"""Blind inference: score already-trained LFRA checkpoints with the antibody removed or replaced.

This never trains.  For every completed LFRA run under the checkpoints root it
rebuilds the dataset with this tree's loader, reloads the best checkpoint, and
re-runs test inference with the antibody intervened on, in four variants:

* ``zero``        the antibody bundle replaced by one fixed zero placeholder;
* ``mean``        the same placeholder, but filled with the mean training-split
                  IgFold CDR embedding (closer to the distribution the checkpoint
                  trained on);
* ``mismatched``  another complex's real antibody attached to this antigen, so the
                  input is in distribution and only the pairing is wrong;
* ``dispersion``  several such donors, reporting how far the prediction moves across
                  them -- antibody conditioning measured without a threshold.

A *clean* forward is run as well and is the reference every variant is compared
against, so clean and blind are scored on identical data with identical code.  The
clean forward is also compared with the run's own stored test metrics and the gap
recorded, but it is deliberately *not* a gate: these checkpoints predate this
tree's cache schema, a small reproduction gap is expected, and the quantity that
matters here is the clean-to-blind delta, which is unaffected by it.  Hard errors
still abort -- a dataset whose sample count, split sizes or feature widths disagree
with the checkpoint is not the dataset that produced it, and anything scored on it
would be meaningless.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablations import antibody  # noqa: E402
from baselines import runtime  # noqa: E402
from baselines.se3bench import train as shared  # noqa: E402
from baselines.se3bench.data import load_or_build_dataset  # noqa: E402

METHOD = "LFRA"
SEEDS = tuple(range(42, 47))
SPLITS = ("ratio", "group")
VARIANTS = ("zero", "mean", "mismatched", "dispersion")
DEFAULT_DONORS = 4
PROTOCOL_NAME = "antibody_blind"
# The table the experiment reports; AUPRC is computed but not requested in it.
METRIC_NAMES = ("mcc", "precision", "recall", "auroc", "f1")
# How many complex/donor pairings a report spells out.  The full mapping is a pure
# function of (protocol, seed, abdbid, donor pool) and the pool is recorded, so the
# rest is derivable and repeating it would only bury the numbers.
DONOR_PAIRS_REPORTED = 8


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def dataset_config(split: str) -> Dict[str, Any]:
    """The canonical PLM dataset for one split, resolved against this machine."""

    data_root = runtime.machine_paths()["data_root"]
    cache_root = runtime.machine_paths()["cache_root"]
    return {
        "id_list_path": str(data_root / "asepv1-AbDb-IDs.txt"),
        "interim_graph_dir": str(data_root / "asepv1_interim_graphs"),
        "pdb_root": str(data_root / "structures"),
        "split_path": str(data_root / "split_dict.pt"),
        "split_method": f"epitope_{split}",
        "ab_embedding_model": "igfold",
        "ag_embedding_model": "esm2",
        "normalize_plm": False,
        "strict_coords": True,
        "rebuild_cache": False,
        "verbose": False,
        "cache_path": str(cache_root / "asep_pairs_plm_v4.pt"),
    }


def discover_runs(root: Path, splits: Sequence[str], seeds: Sequence[int]) -> List[Dict[str, Any]]:
    """Completed LFRA runs below ``root``, selected by split and seed."""

    runs = []
    for directory in sorted(p for p in root.iterdir() if p.is_dir()):
        metrics_path = directory / "final_metrics.json"
        if not metrics_path.is_file():
            continue
        try:
            metrics = json.loads(metrics_path.read_text())
        except json.JSONDecodeError:
            continue
        split, seed = str(metrics.get("split")), metrics.get("seed")
        if split not in splits or seed not in seeds:
            continue
        if not (directory / "best_model.pt").is_file():
            continue
        runs.append({"root": directory, "name": directory.name, "split": split,
                     "seed": int(seed), "metrics": metrics})
    return runs


def evaluate(model: torch.nn.Module, samples: Sequence[Any], device: torch.device) -> List[Dict[str, Any]]:
    model.eval()
    results = []
    for sample in samples:
        batch = shared.prepare_sample(sample, device)
        with torch.set_grad_enabled(False):
            logits = model(**{key: value for key, value in batch.items() if key != "y_g"})
        valid = batch["mask_g"].bool()
        logits = logits.detach()[valid].float().cpu()
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"{sample.abdbid}: non-finite logits")
        results.append({"abdbid": sample.abdbid,
                        "probabilities": torch.sigmoid(logits),
                        "labels": batch["y_g"].detach()[valid].float().cpu()})
    return results


def pooled(results: Sequence[Dict[str, Any]]) -> Tuple[np.ndarray, np.ndarray]:
    return (np.concatenate([entry["probabilities"].numpy() for entry in results]),
            np.concatenate([entry["labels"].numpy() for entry in results]))


def cross_check(fresh_meta: Dict[str, Any], split_indices: Dict[str, torch.Tensor],
                checkpoint_meta: Dict[str, Any], run_name: str) -> Dict[str, Any]:
    """Refuse the run only if the rebuilt dataset is structurally a different one.

    Sample counts, split sizes, feature widths and token totals are schema-independent
    aggregates; if any disagrees, this is not the dataset that produced the checkpoint
    and nothing scored on it is meaningful.  ``samples_sha256`` is not compared
    strictly -- the v3 cache this checkpoint trained on and this tree's v4 cache hash a
    different record layout -- and is only reported.
    """

    problems = []
    for key in ("input_ab_dim", "input_ag_dim", "num_samples",
                "total_ab_tokens", "total_ag_tokens", "positive_ag_tokens"):
        fresh, stored = fresh_meta.get(key), checkpoint_meta.get(key)
        if fresh != stored:
            problems.append(f"{key}: rebuilt={fresh} checkpoint={stored}")
    fresh_sizes = {name: int(split_indices[name].numel()) for name in ("train", "val", "test")}
    for name, size in fresh_sizes.items():
        stored = checkpoint_meta.get("split_sizes", {}).get(name)
        if size != stored:
            problems.append(f"split_sizes[{name}]: rebuilt={size} checkpoint={stored}")
    if problems:
        raise ValueError(f"{run_name}: rebuilt dataset disagrees with the checkpoint: {problems}")
    return {"samples_sha256_match":
            bool(fresh_meta.get("samples_sha256") == checkpoint_meta.get("samples_sha256"))}


def metrics_at(probabilities: np.ndarray, labels: np.ndarray, threshold: float) -> Dict[str, float]:
    return {name: float(value) for name, value in
            shared.binary_metrics(probabilities, labels, threshold=threshold).items()
            if name in METRIC_NAMES}


def canonical_variant(variant: str, targets: Sequence[Any], model: torch.nn.Module,
                      device: torch.device, mean_fill: torch.Tensor,
                      threshold: float, labels: np.ndarray) -> Dict[str, Any]:
    fill = None if variant == "zero" else mean_fill
    blinded = [antibody.canonical_antibody(sample, fill) for sample in targets]
    bundles = {antibody.antibody_fingerprint(sample) for sample in blinded}
    # One bundle for every complex is the whole claim: it is what makes the blinded
    # prediction a function of the antigen alone.
    if len(bundles) != 1:
        raise AssertionError(f"the {variant} antibody bundle differs across complexes")
    probabilities, blind_labels = pooled(evaluate(model, blinded, device))
    if not np.array_equal(labels, blind_labels):
        raise AssertionError(f"the {variant} variant changed the labels")
    return {"metrics_tuned": metrics_at(probabilities, labels, threshold),
            "antibody_bundle_sha256": next(iter(bundles)),
            "antibody_tokens": antibody.CANONICAL_TOKENS}


def donor_variant(variant: str, targets: Sequence[Any], by_id: Dict[str, Any],
                  donor_pool: Sequence[str], model: torch.nn.Module, device: torch.device,
                  seed: int, donors: int, threshold: float, labels: np.ndarray) -> Dict[str, Any]:
    counts = 1 if variant == "mismatched" else donors
    drawn = {sample.abdbid: antibody.draw_donors(sample.abdbid, donor_pool,
                                                 protocol=PROTOCOL_NAME, seed=seed, count=counts)
             for sample in targets}
    provenance = {"donor_pool": len(donor_pool), "donors_per_complex": counts,
                  "donor_pairs_sample": {name: donors_for for name, donors_for in
                                         sorted(drawn.items())[:DONOR_PAIRS_REPORTED]}}
    if variant == "mismatched":
        swapped = [antibody.mismatched_antibody(sample, by_id[drawn[sample.abdbid][0]])
                   for sample in targets]
        probabilities, blind_labels = pooled(evaluate(model, swapped, device))
        if not np.array_equal(labels, blind_labels):
            raise AssertionError("the mismatched variant changed the labels")
        return {"metrics_tuned": metrics_at(probabilities, labels, threshold), **provenance}

    runs = [evaluate(model, [antibody.mismatched_antibody(sample, by_id[drawn[sample.abdbid][index]])
                             for sample in targets], device)
            for index in range(counts)]
    # Probability stack across the donors, [donors, residues], concatenated over
    # complexes in the same order as ``labels``.
    stacked = np.concatenate(
        [torch.stack([run[position]["probabilities"] for run in runs]).numpy()
         for position in range(len(targets))], axis=1)
    if not np.array_equal(labels, np.concatenate(
            [runs[0][position]["labels"].numpy() for position in range(len(targets))])):
        raise AssertionError("the dispersion variant changed the labels")
    decisions = stacked >= threshold
    return {
        # The headline is the prediction under an unknown antibody, the mean over the
        # donors; the cross-donor spread below is the threshold-free measure of how
        # much the antibody alone moves the prediction.
        "metrics_tuned": metrics_at(stacked.mean(axis=0), labels, threshold),
        "cross_donor": {
            "residues": int(stacked.shape[1]),
            "probability_std_mean": float(stacked.std(axis=0).mean()),
            "probability_std_p95": float(np.quantile(stacked.std(axis=0), 0.95)),
            "probability_range_mean": float((stacked.max(axis=0) - stacked.min(axis=0)).mean()),
            # A residue whose decision is not the same under every donor is a residue
            # the antibody decided, not the antigen.
            "decision_disagreement_rate": float((~(decisions == decisions[:1]).all(axis=0)).mean()),
        },
        **provenance,
    }


def evaluate_run(run: Dict[str, Any], dataset: Tuple[List[Any], Dict[str, torch.Tensor], Dict[str, Any]],
                 mean_fill: torch.Tensor, variants: Sequence[str], donors: int,
                 device: torch.device) -> Dict[str, Any]:
    data_list, split_indices, fresh_meta = dataset
    metrics = run["metrics"]
    threshold = float(metrics["best_threshold_by_val_mcc"])
    stored = metrics["test_metrics_tuned"]
    checkpoint = torch.load(run["root"] / "best_model.pt", map_location=device, weights_only=True)
    check = cross_check(fresh_meta, split_indices, checkpoint["dataset_metadata"], run["name"])
    model = shared.build_model(METHOD, int(checkpoint["input_ab_dim"]),
                               int(checkpoint["input_ag_dim"]),
                               checkpoint["config"]["hparams"], device)
    model.load_state_dict(checkpoint["model_state_dict"])
    test_samples = [data_list[int(index)] for index in split_indices["test"].tolist()]
    by_id = {sample.abdbid: sample for sample in data_list}
    donor_pool = [data_list[int(index)].abdbid for index in split_indices["test"].tolist()]

    clean = evaluate(model, test_samples, device)
    probabilities, labels = pooled(clean)
    clean_metrics = metrics_at(probabilities, labels, threshold)
    # Informational only: these checkpoints predate this tree's cache schema, so a gap
    # between the fresh clean forward and the stored metrics is expected and is not a
    # reason to drop the run.  The ablation delta below uses the fresh clean numbers.
    reproduction = {name: round(abs(clean_metrics[name] - float(stored.get(name, float("nan")))), 6)
                    for name in METRIC_NAMES}

    variant_blocks: Dict[str, Any] = {}
    for variant in variants:
        if variant in ("zero", "mean"):
            block = canonical_variant(variant, test_samples, model, device, mean_fill,
                                      threshold, labels)
        else:
            block = donor_variant(variant, test_samples, by_id, donor_pool, model, device,
                                  run["seed"], donors, threshold, labels)
        block["delta_tuned"] = {name: block["metrics_tuned"][name] - clean_metrics[name]
                                for name in METRIC_NAMES}
        variant_blocks[variant] = block

    del model
    return {
        "run_name": run["name"], "split": run["split"], "seed": run["seed"],
        "threshold": threshold,
        "test_complexes": len(test_samples), "residues": int(labels.size),
        "dataset_check": check,
        "clean_reproduction_abs_delta": reproduction,
        "clean_metrics_tuned": clean_metrics,
        "reference_test_metrics_tuned": {name: float(stored.get(name, float("nan")))
                                         for name in METRIC_NAMES},
        "variants": variant_blocks,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints-root", required=True,
                        help="directory holding one completed LFRA run per subdirectory")
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=SPLITS)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=VARIANTS)
    parser.add_argument("--donors", type=int, default=DEFAULT_DONORS,
                        help="donor antibodies per complex for the dispersion variant")
    parser.add_argument("--limit", type=int, default=0,
                        help="score only the first N runs (0 = all); used by the smoke gate")
    parser.add_argument("--output", default="blind_inference_results.json")
    args = parser.parse_args(argv)

    root = Path(args.checkpoints_root).expanduser()
    if not root.is_dir():
        raise FileNotFoundError(root)
    runs = discover_runs(root, tuple(args.splits), tuple(args.seeds))
    if not runs:
        raise SystemExit(f"no completed LFRA runs for splits={args.splits} seeds={args.seeds} under {root}")
    expected = len(args.splits) * len(args.seeds)
    if len(runs) != expected:
        print(f"warning: found {len(runs)} of the {expected} expected runs", file=sys.stderr)
    if args.limit > 0:
        runs = runs[:args.limit]

    if not torch.cuda.is_available():
        print("warning: no CUDA device; scoring on CPU", file=sys.stderr)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    datasets: Dict[str, Any] = {}
    mean_fills: Dict[str, torch.Tensor] = {}
    results = []
    for run in sorted(runs, key=lambda r: (r["split"], r["seed"])):
        split = run["split"]
        if split not in datasets:
            with shared.resource_lock(Path(dataset_config(split)["cache_path"])):
                datasets[split] = load_or_build_dataset(dataset_config(split))
            data_list, split_indices, _ = datasets[split]
            mean_fills[split], _ = antibody.mean_antibody_embedding(
                data_list, split_indices["train"].tolist())
        entry = evaluate_run(run, datasets[split], mean_fills[split],
                             tuple(args.variants), args.donors, device)
        results.append(entry)
        deltas = {variant: block["delta_tuned"]["mcc"] for variant, block in entry["variants"].items()}
        delta_text = "  ".join(f"{variant}={value:+.4f}" for variant, value in deltas.items())
        print(f"{split:5s} s{run['seed']}  clean mcc={entry['clean_metrics_tuned']['mcc']:.4f}  {delta_text}")

    document = {
        "schema": "antibody_blind_inference_v1",
        "generated_at": utc_now(),
        "method": METHOD,
        "checkpoints_root": str(root),
        "splits": list(args.splits), "seeds": list(args.seeds),
        "variants": list(args.variants), "donors": args.donors,
        "metric_names": list(METRIC_NAMES),
        "runs": results,
    }
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    main()
