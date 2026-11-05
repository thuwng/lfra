"""Ablations 1-3: coordinate-perturbation inference on trained checkpoints.

This script never trains for real.  It loads the best checkpoint of an
already-completed baseline run, re-runs test inference on perturbed coordinates,
and reports what changed.  Three protocols:

  whole_rigid        one translation / SO(3) / SE(3) transform applied to the
                     entire complex, preserving the antigen-antibody relative
                     pose.  A geometrically consistent model cannot detect this.
  independent_rigid  a separate transform per partner, which additionally
                     destroys the relative pose.  This is a diagnostic, not an
                     invariance claim: it reveals whether a model reads geometry
                     across the interface or only within each chain.
  coordinate_noise   isotropic Gaussian noise on the backbone atoms at several
                     sigma, pricing resolution against coordinate error.

Two numbers are reported per perturbation, because a metric delta alone cannot
distinguish "invariant" from "not evaluated": the metric delta at the threshold
the reference run actually deployed, and the logit delta together with the count
of residue decisions that flip.

Invariance here is exact in arithmetic but not in float32: the local-frame
displacement ``R_i^T (x_j - x_i)`` is unchanged under ``x -> Qx + t`` because
``R_i -> Q R_i``, yet evaluating it on the transformed coordinates rounds
differently.  The rigid protocols therefore report a logit delta at round-off
magnitude with zero decision flips, and the interesting quantity is the ratio
between that floor and the change a perturbation actually causes.

One job covers one protocol and one method, so the shard runs its eleven methods
at the harness parallelism and retries them independently.

In smoke mode no completed baseline runs exist yet, so the script first trains a
throwaway one-epoch reference of the *same method* through the ordinary
validated launcher and perturbs that.  Training the same method matters: the
DeepInteract full-chain context path only executes for DeepInteract, and that is
exactly the path where a perturbation could silently miss the coordinates the
model actually reads.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import json
import os
import platform
import socket
import sys
import time
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablations.protocols import (  # noqa: E402
    METRIC_NAMES, PROTOCOLS, SCHEMA, perturbation_grid,
)
from ablations.transforms import (  # noqa: E402
    draw_subset, frame_orientation_shift, perturb_sample,
)
from baselines import run as launcher  # noqa: E402
from baselines.se3bench import train as shared  # noqa: E402
from baselines.se3bench.data import load_or_build_dataset  # noqa: E402

REFERENCE_FILES = ("best_model.pt", "config.resolved.json", "final_metrics.json")
ARTIFACTS = ("config.resolved.json", "run_metadata.json", "perturbation_report.json",
             "perturbation_summary.json", "final_metrics.json")


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def load_reference(root: Path, expected_source: Optional[str]) -> dict[str, Any]:
    missing = [name for name in REFERENCE_FILES if not (root / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"reference run {root.name} is incomplete under {root}: missing {missing}; the "
            "baseline shards must be trained and mirrored before the perturbation shards run"
        )
    metrics = read_json(root / "final_metrics.json")
    config = read_json(root / "config.resolved.json")
    actual_source = metrics["provenance"]["implementation_fingerprint"]
    if expected_source is not None and actual_source != expected_source:
        raise ValueError(
            f"reference run {root.name} was trained by implementation {actual_source}, but this "
            f"tree is {expected_source}; refusing to load those weights into a different model"
        )
    threshold = float(metrics["best_threshold_by_val_mcc"])
    # Inclusive bounds: 0.0 and 1.0 are degenerate but legitimate operating points
    # (predict everything positive / everything negative), and an ablation should
    # record what the reference actually deployed rather than refuse to load it.
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 1.0:
        raise ValueError(f"reference run {root.name} has an unusable threshold {threshold!r}")
    return {"run_name": root.name, "root": root, "metrics": metrics, "config": config,
            "method": str(metrics["method"]), "split": str(metrics["split"]),
            "seed": int(metrics["seed"]), "threshold": threshold,
            "implementation_fingerprint": actual_source,
            "parameter_count": int(metrics["parameter_count"])}


def evaluation_config(reference: dict[str, Any], run_name: str) -> dict[str, Any]:
    """Rebuild this reference's scientific config against the current machine.

    The stored ``config.resolved.json`` carries absolute paths from the training
    node, including a scratch cache path that does not exist here.  The template
    still holds the ``${EPITOPE_*}`` placeholders, so resolving it again yields
    correct paths, and ``scientific_config`` equality then proves that nothing
    scientific drifted between the two.
    """

    stored = reference["config"]
    template = Path(__file__).resolve().parents[1] / "baselines" / "configs" / f"{reference['method']}.yaml"
    config = shared.load_config(str(template))
    for key in ("method", "split", "seed", "monitor", "hparams", "callbacks",
                "optimizer", "debug_limit"):
        config[key] = copy.deepcopy(stored[key])
    for key in ("split_method", "normalize_plm", "strict_coords", "rebuild_cache"):
        if key in stored["dataset"]:
            config["dataset"][key] = copy.deepcopy(stored["dataset"][key])
    config = launcher.prepare_config(config, run_name=run_name)
    if launcher.scientific_config(config) != launcher.scientific_config(stored):
        raise ValueError(
            f"the rebuilt evaluation config for {reference['run_name']} differs scientifically "
            "from the stored training config"
        )
    return config


def build_dataset(config: dict[str, Any], with_structure: bool) -> tuple[list[Any], dict[str, Any], dict[str, Any]]:
    dataset_config = dict(config["dataset"])
    cache_paths = [Path(dataset_config["cache_path"])]
    if with_structure:
        cache_paths.append(Path(dataset_config["deepinteract_context_cache"]))
    with contextlib.ExitStack() as locks:
        for cache in sorted(set(cache_paths)):
            locks.enter_context(shared.resource_lock(cache))
        data_list, split_indices, metadata = load_or_build_dataset(dataset_config)
        if with_structure:
            from baselines.DeepInteract.data import attach_structure

            metadata["structure"] = attach_structure(data_list, dataset_config)
    return data_list, split_indices, metadata


def evaluate(model: torch.nn.Module, samples: Sequence[Any], device: torch.device) -> list[dict[str, Any]]:
    """Per-complex inference, matching shared.run_epoch's evaluation settings."""

    model.eval()
    results = []
    for sample in samples:
        batch = shared.prepare_sample(sample, device)
        with torch.set_grad_enabled(False):
            logits = model(**{key: value for key, value in batch.items() if key != "y_g"})
        valid = batch["mask_g"].bool()
        logits = logits.detach()[valid].float().cpu()
        results.append({"abdbid": sample.abdbid, "logits": logits,
                        "probabilities": torch.sigmoid(logits),
                        "labels": batch["y_g"].detach()[valid].float().cpu()})
    return results


def pooled(results: Sequence[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    if not results:
        raise ValueError("no residues to score")
    return (np.concatenate([entry["probabilities"].numpy() for entry in results]),
            np.concatenate([entry["labels"].numpy() for entry in results]))


def metric_block(results: Sequence[dict[str, Any]], threshold: float) -> dict[str, Any]:
    probabilities, labels = pooled(results)
    return {"residues": int(labels.size), "positives": int(labels.sum()),
            "metrics_tuned": shared.binary_metrics(probabilities, labels, threshold),
            "metrics_05": shared.binary_metrics(probabilities, labels, 0.5)}


def compare(clean: Sequence[dict[str, Any]], perturbed: Sequence[dict[str, Any]],
            threshold: float) -> dict[str, Any]:
    if [entry["abdbid"] for entry in clean] != [entry["abdbid"] for entry in perturbed]:
        raise AssertionError("clean and perturbed evaluations cover different complexes")
    absolute, flips, total = [], 0, 0
    for before, after in zip(clean, perturbed):
        if before["logits"].shape != after["logits"].shape:
            raise AssertionError(f"residue count changed for {before['abdbid']}")
        delta = (after["logits"] - before["logits"]).abs().numpy()
        absolute.append(delta)
        flips += int(((before["probabilities"].numpy() >= threshold)
                      != (after["probabilities"].numpy() >= threshold)).sum())
        total += int(delta.size)
    joined = np.concatenate(absolute)
    clean_probabilities, labels = pooled(clean)
    perturbed_probabilities, _ = pooled(perturbed)
    out: dict[str, Any] = {
        "residues": total,
        "logit_max_abs_delta": float(joined.max()),
        "logit_mean_abs_delta": float(joined.mean()),
        "logit_p99_abs_delta": float(np.quantile(joined, 0.99)),
        "probability_max_abs_delta": float(np.abs(perturbed_probabilities - clean_probabilities).max()),
        "decision_flips": flips,
        "decision_flip_rate": flips / max(total, 1),
    }
    for key, value in (("tuned", threshold), ("05", 0.5)):
        before = shared.binary_metrics(clean_probabilities, labels, value)
        after = shared.binary_metrics(perturbed_probabilities, labels, value)
        out[f"metrics_{key}"] = after
        out[f"delta_{key}"] = {name: after[name] - before[name] for name in METRIC_NAMES}
    out["bitwise_identical"] = bool(out["logit_max_abs_delta"] == 0.0)
    return out


def mean_frame_shift(selected: Sequence[Any], perturbed: Sequence[Any]) -> dict[str, float]:
    shifts = [frame_orientation_shift(before, after)
              for before, after in zip(selected, perturbed)]
    return {"complexes": len(shifts),
            "mean_degrees": round(float(np.mean([s["mean_degrees"] for s in shifts])), 4),
            "p95_degrees": round(float(np.mean([s["p95_degrees"] for s in shifts])), 4)}


def run_protocol(protocol_name: str, inventory: list[dict[str, Any]], output_dir: Path,
                 device: torch.device, *, smoke: bool, expected_source: Optional[str]) -> dict[str, Any]:
    protocol = PROTOCOLS[protocol_name]
    grid = perturbation_grid(protocol)
    loaded = [load_reference(Path(entry["root"]), expected_source) for entry in inventory]
    if not loaded:
        raise ValueError("no reference runs to evaluate")
    subset_size = 2 if smoke else int(protocol["subset_size"])
    report: dict[str, Any] = {
        "schema": SCHEMA, "protocol": protocol_name, "title": protocol["title"],
        "mode": protocol["mode"], "claim": protocol["claim"], "smoke": smoke,
        "grid": [dict(point) for point in grid], "subset_size": subset_size,
        "reference_implementation_fingerprint": sorted({r["implementation_fingerprint"] for r in loaded}),
        "runs": [],
    }
    # Ordered so that every run sharing a dataset is contiguous, which lets one
    # dataset stay resident instead of one per (split, structure) combination.
    loaded.sort(key=lambda r: (r["split"], r["method"], r["seed"]))
    resident_key: Optional[tuple[str, bool]] = None
    resident: Any = None
    for reference in loaded:
        with_structure = reference["method"] == "DeepInteract"
        # The config is rebuilt per reference, not per dataset group: hparams are
        # method-specific, and a job may cover more than one method.
        config = evaluation_config(reference, f"perturb_source_{protocol_name}")
        key = (reference["split"], with_structure)
        if key != resident_key:
            resident = build_dataset(config, with_structure)
            resident_key = key
        data_list, split_indices, metadata = resident
        checkpoint = torch.load(reference["root"] / "best_model.pt",
                                map_location=device, weights_only=True)
        if metadata["samples_sha256"] != checkpoint["dataset_metadata"]["samples_sha256"]:
            raise ValueError(f"{reference['run_name']}: the rebuilt dataset is not the one it trained on")
        by_id = {sample.abdbid: sample for sample in data_list}
        test_ids = [data_list[int(index)].abdbid for index in split_indices["test"].tolist()]
        # Distinct subset draws, one per grid point that uses a different seed.
        subsets = {point["subset_seed"]: draw_subset(test_ids, seed=point["subset_seed"],
                                                    size=subset_size) for point in grid}
        union = sorted({name for ids in subsets.values() for name in ids})
        selected = [by_id[name] for name in union]
        model = shared.build_model(reference["method"], int(checkpoint["input_ab_dim"]),
                                   int(checkpoint["input_ag_dim"]),
                                   config["hparams"], device)
        model.load_state_dict(checkpoint["model_state_dict"])
        clean = evaluate(model, selected, device)
        entry: dict[str, Any] = {
            "run_name": reference["run_name"], "method": reference["method"],
            "split": reference["split"], "seed": reference["seed"],
            "parameter_count": reference["parameter_count"],
            "threshold": reference["threshold"],
            "test_complexes_available": len(test_ids),
            "subsets": {str(seed): list(ids) for seed, ids in sorted(subsets.items())},
            "clean_by_subset_seed": {
                str(seed): metric_block(clean_subset(clean, [by_id[name] for name in ids]),
                                       reference["threshold"])
                for seed, ids in sorted(subsets.items())},
            "reference_test_metrics_tuned": reference["metrics"]["test_metrics_tuned"],
            "perturbations": [],
        }
        for point in grid:
            ids = subsets[point["subset_seed"]]
            targets = [by_id[name] for name in ids]
            pairs = [perturb_sample(sample, protocol=protocol_name, seed=int(point["seed"]),
                                    kind=point["kind"], sigma=point["sigma"],
                                    mode=protocol["mode"],
                                    noise_mode=protocol.get("noise_mode", "per_atom"))
                     for sample in targets]
            perturbed = evaluate(model, [pair[0] for pair in pairs], device)
            block = compare(clean_subset(clean, targets), perturbed, reference["threshold"])
            block.update(perturbation=point["perturbation"], seed=point["seed"],
                         subset_seed=point["subset_seed"], complexes=len(targets))
            if point["sigma"] is not None:
                block["noise_sigma_angstrom"] = point["sigma"]
                block["frame_shift"] = mean_frame_shift(targets, [pair[0] for pair in pairs])
            else:
                block["kind"] = point["kind"]
                block["relative_pose_destroyed"] = protocol["mode"] == "independent"
            entry["perturbations"].append(block)
        report["runs"].append(entry)
        del model, clean
    shared.atomic_write_json(output_dir / "perturbation_report.json", report)
    return report


def clean_subset(clean: Sequence[dict[str, Any]], targets: Sequence[Any]) -> list[dict[str, Any]]:
    index = {entry["abdbid"]: entry for entry in clean}
    wanted = [sample.abdbid for sample in targets]
    missing = [name for name in wanted if name not in index]
    if missing:
        raise AssertionError(f"the clean evaluation is missing complexes {missing[:5]}")
    return [index[name] for name in wanted]


def summarize(report: dict[str, Any]) -> dict[str, Any]:
    """Per method/split/perturbation aggregation over seeds."""

    cells: dict[tuple[str, str, str], list[tuple[int, dict[str, Any]]]] = {}
    for run in report["runs"]:
        for block in run["perturbations"]:
            cells.setdefault((run["method"], run["split"], block["perturbation"]),
                             []).append((int(run["seed"]), block))
    rows = []
    for (method, split, perturbation), pairs in sorted(cells.items()):
        blocks = [block for _, block in pairs]
        row: dict[str, Any] = {
            "method": method, "split": split, "perturbation": perturbation,
            "n_observations": len(blocks),
            "n_model_seeds": len({seed for seed, _ in pairs}),
            "n_transform_seeds": len({block["seed"] for block in blocks}),
            "complexes": blocks[0]["complexes"],
            "residues": blocks[0]["residues"],
            "bitwise_identical_runs": sum(int(block["bitwise_identical"]) for block in blocks),
            "max_logit_abs_delta": max(block["logit_max_abs_delta"] for block in blocks),
            "mean_logit_abs_delta": float(np.mean([block["logit_mean_abs_delta"] for block in blocks])),
            "p99_logit_abs_delta": max(block["logit_p99_abs_delta"] for block in blocks),
            "decision_flips": sum(block["decision_flips"] for block in blocks),
            "mean_decision_flip_rate": float(np.mean([block["decision_flip_rate"] for block in blocks])),
        }
        for key in ("tuned", "05"):
            for name in METRIC_NAMES:
                values = [block[f"metrics_{key}"][name] for block in blocks]
                row[f"{name}_{key}_mean"] = float(np.mean(values))
                deltas = [block[f"delta_{key}"][name] for block in blocks]
                row[f"delta_{name}_{key}_mean"] = float(np.mean(deltas))
                row[f"delta_{name}_{key}_std"] = (
                    float(np.std(deltas, ddof=1)) if len(deltas) > 1 else 0.0)
        if "frame_shift" in blocks[0]:
            row["frame_shift_mean_degrees"] = float(
                np.mean([block["frame_shift"]["mean_degrees"] for block in blocks]))
            row["noise_sigma_angstrom"] = blocks[0]["noise_sigma_angstrom"]
        rows.append(row)
    return {"schema": f"{SCHEMA}_summary", "protocol": report["protocol"],
            "title": report["title"], "claim": report["claim"], "smoke": report["smoke"],
            "metric_names": list(METRIC_NAMES), "rows": rows}


def smoke_reference(method: str, smoke_set: Sequence[str] = ()) -> dict[str, Any]:
    """Train one throwaway reference of this method so the smoke gate is real.

    The name carries the pid and a random suffix because a retried job reuses the
    same scratch runs root, and the launcher refuses to overwrite a nonempty
    experiment directory.

    ``smoke_set`` carries the architecture overrides the harness used for this
    method's formal runs.  The template alone is not enough: a method may pin its
    own architecture, and ``NoGeometry`` is exactly that case -- its template says
    ``n_layers_ab=1`` while its Model requires 0, because the formal jobs pass 0
    explicitly.  Reproducing the formal overrides keeps the smoke reference
    architecturally identical to the checkpoints it stands in for.

    ``launcher.execute`` deep-copies through ``prepare_config`` and returns the
    resolved config; the dict passed in is never mutated, so ``output_dir`` has to
    be read from the return value.
    """

    name = f"smoke_perturbation_reference_{method}_{os.getpid()}_{uuid.uuid4().hex[:6]}"
    template = Path(__file__).resolve().parents[1] / "baselines" / "configs" / f"{method}.yaml"
    config = shared.load_config(str(template))
    config.update(method=method, split="ratio", seed=42, debug_limit=16)
    config["dataset"]["split_method"] = "epitope_ratio"
    config = shared.apply_overrides(config, list(smoke_set))
    config["hparams"]["max_epochs"] = 1
    prepared = launcher.execute(config, run_name=name)
    root = Path(prepared["output_dir"])
    if not (root / "best_model.pt").is_file():
        raise FileNotFoundError(f"the smoke reference produced no checkpoint: {root}")
    return {"run_name": name, "root": str(root)}


def main(argv: Optional[list[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Rigid-transform and coordinate-noise perturbation inference")
    parser.add_argument("--protocol", required=True, choices=sorted(PROTOCOLS))
    parser.add_argument("--methods", nargs="+", required=True,
                        help="methods this job covers; the inventory is filtered to them")
    parser.add_argument("--inventory", help="JSON listing reference runs; required unless --smoke")
    parser.add_argument("--reference-root",
                        help="directory whose runs/ holds the reference checkpoints; defaults to "
                             "the parent of the resolved runs root, i.e. this machine's own runs")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke-set", action="append", default=[], metavar="KEY=VALUE",
                        help="architecture overrides for the throwaway smoke reference; the "
                             "harness passes the same hparams it used for that method's formal "
                             "runs, because a template alone does not pin every method's "
                             "architecture")
    parser.add_argument("--expect-source",
                        help="implementation fingerprint every reference run must match")
    args = parser.parse_args(argv)

    runs_root = Path(os.environ.get("EPITOPE_RUNS_ROOT")
                     or launcher.runtime.machine_paths()["runs_root"]).expanduser()
    reference_root = Path(args.reference_root).expanduser() if args.reference_root else runs_root.parent
    output_dir = runs_root / args.run_name
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"refusing to overwrite a nonempty perturbation run: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("a visible CUDA GPU is required for perturbation inference")
    device = torch.device("cuda:0")

    started = time.perf_counter()
    metadata: dict[str, Any] = {
        "schema": f"{SCHEMA}_metadata", "started_at": utc_now(), "status": "running",
        "protocol": args.protocol, "smoke": args.smoke, "run_name": args.run_name,
        "methods": sorted(args.methods), "reference_root": str(reference_root),
        "host": socket.gethostname(), "platform": platform.platform(),
        "python": sys.version, "python_executable": sys.executable,
        "torch": torch.__version__, "cuda": torch.version.cuda, "device": str(device),
        "command": [sys.executable, *sys.argv],
    }
    shared.atomic_write_json(output_dir / "run_metadata.json", metadata)
    try:
        if args.smoke:
            inventory = [smoke_reference(method, args.smoke_set)
                         for method in sorted(args.methods)]
            reference_root = runs_root
        else:
            if not args.inventory:
                parser.error("--inventory is required unless --smoke")
            document = read_json(Path(args.inventory))
            wanted = set(args.methods)
            inventory = [{"run_name": entry["run_name"],
                          "root": str(reference_root / "runs" / entry["run_name"])}
                         for entry in document["runs"] if entry["method"] in wanted]
            if not inventory:
                raise ValueError(f"the inventory holds no run for methods {sorted(args.methods)}")
        report = run_protocol(args.protocol, inventory, output_dir, device, smoke=args.smoke,
                              # Defaults to this tree's own fingerprint, so a checkpoint
                              # trained by different code is refused rather than misloaded.
                              expected_source=(args.expect_source
                                               or shared.implementation_fingerprint("LFRA")[0]))
        summary = summarize(report)
        shared.atomic_write_json(output_dir / "config.resolved.json", {
            "schema": f"{SCHEMA}_config", "protocol": args.protocol,
            "grid": report["grid"], "subset_size": report["subset_size"],
            "methods": sorted(args.methods), "reference_root": str(reference_root),
            "reference_runs": sorted(entry["run_name"] for entry in inventory),
        })
        shared.atomic_write_json(output_dir / "perturbation_summary.json", summary)
        metadata.update(status="completed", finished_at=utc_now(),
                        seconds=round(time.perf_counter() - started, 3),
                        reference_runs=len(report["runs"]),
                        perturbations=len(report["grid"]))
        # Written last, so its presence marks a complete perturbation run.
        shared.atomic_write_json(output_dir / "final_metrics.json", summary)
    except BaseException as error:
        metadata.update(status="failed", finished_at=utc_now(),
                        error=f"{type(error).__name__}: {error}")
        raise
    finally:
        shared.atomic_write_json(output_dir / "run_metadata.json", metadata)


if __name__ == "__main__":
    main()
