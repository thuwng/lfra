"""Launch the epitope benchmark with a fixed shared shell and PLM-only inputs."""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import platform
import re
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from . import runtime
from .se3bench import train as shared

METHODS = shared.METHODS


def prepare_config(config: dict[str, Any], run_name: str | None = None) -> dict[str, Any]:
    config = runtime.resolve_config(copy.deepcopy(config))
    if config.get("method") not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    dataset = config.setdefault("dataset", {})
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be a mapping")
    split = config.get("split", str(dataset.get("split_method", "epitope_group")).removeprefix("epitope_"))
    if split not in ("ratio", "group"):
        raise ValueError("split must be ratio or group")
    expected_split = f"epitope_{split}"
    if dataset.get("split_method", expected_split) not in (split, expected_split):
        raise ValueError(f"split={split} requires dataset.split_method={expected_split}")
    config["split"], dataset["split_method"] = split, expected_split
    for key, value in (("ab_embedding_model", "igfold"), ("ag_embedding_model", "esm2")):
        if key in dataset and dataset[key] != value:
            raise ValueError(f"this suite embeds with dataset.{key}={value!r}")
        dataset[key] = value
    paths = runtime.machine_paths()
    dataset.setdefault("cache_path", str(paths["cache_root"] / "asep_pairs_plm_v4.pt"))
    if config["method"] == "DeepInteract":
        dataset.setdefault("deepinteract_context_cache", str(paths["cache_root"] / "deepinteract_structure_plm_v3.pt"))
    config.setdefault("hparams", {})
    config.setdefault("monitor", "auprc")
    if run_name is not None:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", run_name):
            raise ValueError("run-name must start with a letter/digit and contain only letters, digits, _, - or .")
        config["output_dir"] = str(paths["runs_root"] / run_name)
    config.setdefault("output_dir", str(paths["runs_root"] / f"{config['method']}_{split}_seed{config.get('seed', 42)}"))
    output = Path(config["output_dir"]).expanduser().resolve()
    protected = {runtime.REPO_ROOT, *paths.values()}
    if output in protected or output.is_relative_to(Path(__file__).resolve().parent) or output.is_relative_to(paths["data_root"]):
        raise ValueError(f"output_dir must be a dedicated experiment directory outside source/data: {output}")
    config["output_dir"] = str(output)
    shared._validate_experiment_config(config)
    return config


def _utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _git_info() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.check_output(
            ["git", "-C", str(runtime.REPO_ROOT), *args],
            stderr=subprocess.DEVNULL, text=True,
        ).strip()
    try:
        commit = git("rev-parse", "HEAD")
        changes = git("status", "--porcelain=v1")
        return {"commit": commit, "dirty": bool(changes), "changes": changes.splitlines()}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None, "changes": [], "available": False}


def _input_digest(value: Any) -> dict[str, Any]:
    if not value:
        return {"path": None, "sha256": None}
    path = Path(value)
    if not path.is_file():
        return {"path": str(path), "sha256": None, "missing": True}
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "sha256": digest.hexdigest()}


def run_metadata(config: dict[str, Any], mode: str) -> dict[str, Any]:
    gpu = None
    if mode != "build-cache" and config.get("try_gpu", True):
        index = int(config.get("gpu", 0))
        properties = torch.cuda.get_device_properties(index)
        gpu = {"index": index, "name": properties.name, "total_memory_bytes": properties.total_memory}
    dataset = config["dataset"]
    code_digest, files = shared.implementation_fingerprint(config["method"])
    return {
        "started_at": _utc_now(), "status": "running", "mode": mode,
        "git": _git_info(), "host": socket.gethostname(), "platform": platform.platform(),
        "python": sys.version, "python_executable": sys.executable,
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": gpu,
        "command": [sys.executable, *sys.argv], "config": config,
        "input_files": {key: _input_digest(dataset.get(key)) for key in ("id_list_path", "split_path")},
        "implementation_fingerprint": code_digest, "implementation_files": files,
    }


def scientific_config(config: dict[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(config)
    for key in ("output_dir", "gpu", "try_gpu", "num_threads", "cuda_memory_fraction"):
        value.pop(key, None)
    dataset = value.get("dataset", {})
    for key in ("id_list_path", "interim_graph_dir", "pdb_root", "split_path", "cache_path",
                "deepinteract_context_cache", "rebuild_cache", "verbose"):
        dataset.pop(key, None)
    value.get("hparams", {}).pop("progress", None)
    return value


def validate_evaluation(config: dict[str, Any], output: Path) -> None:
    checkpoint_path = output / "best_model.pt"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("config"), dict):
        raise ValueError("evaluation checkpoint must contain its original configuration")
    if scientific_config(checkpoint["config"]) != scientific_config(config):
        raise ValueError("evaluation configuration differs from checkpoint science settings; use the original resolved configuration")
    metadata_path = output / "run_metadata.json"
    if metadata_path.is_file():
        original = json.loads(metadata_path.read_text())
        if original.get("implementation_fingerprint") != shared.implementation_fingerprint(config["method"])[0]:
            raise ValueError("evaluation implementation differs from the original training code")
        for key in ("id_list_path", "split_path"):
            digest = original.get("input_files", {}).get(key, {}).get("sha256")
            if digest and digest != _input_digest(config["dataset"].get(key))["sha256"]:
                raise ValueError(f"evaluation {key} content differs from original training input")


def validate_inputs(config: dict[str, Any]) -> None:
    for key, is_directory in (("id_list_path", False), ("split_path", False),
                              ("interim_graph_dir", True), ("pdb_root", True)):
        value = config["dataset"].get(key)
        if not value:
            raise ValueError(f"dataset.{key} is required")
        path = Path(value)
        if not (path.is_dir() if is_directory else path.is_file()):
            raise FileNotFoundError(f"dataset.{key} does not exist as a {'directory' if is_directory else 'file'}: {path}")


def execute(config: dict[str, Any], *, run_name: str | None = None,
            dry_run: bool = False, build_cache_only: bool = False,
            eval_only: bool = False) -> dict[str, Any]:
    if build_cache_only and eval_only:
        raise ValueError("--build-cache-only and --eval-only are mutually exclusive")
    config = prepare_config(config, run_name)
    if dry_run:
        print(json.dumps(config, indent=2, sort_keys=True))
        return config
    validate_inputs(config)
    if build_cache_only:
        shared.train_model(config, build_cache_only=True)
        return config
    if config.get("try_gpu", True):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use --set try_gpu=false for an intentional CPU run")
        gpu = int(config.get("gpu", 0))
        if gpu < 0 or gpu >= torch.cuda.device_count():
            raise ValueError(f"GPU index {gpu} is outside visible CUDA devices")
    output = Path(config["output_dir"])
    mode = "evaluation" if eval_only else "training"
    with shared.resource_lock(output):
        if eval_only:
            validate_evaluation(config, output)
        elif output.exists() and (not output.is_dir() or any(output.iterdir())):
            raise FileExistsError(f"refusing to overwrite a nonempty experiment: {output}; choose a new --run-name")
        metadata = run_metadata(config, mode)
        output.mkdir(parents=True, exist_ok=True)
        suffix = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        metadata_path = output / (f"eval_metadata_{suffix}.json" if eval_only else "run_metadata.json")
        if not eval_only:
            shared.atomic_write_json(output / "config.resolved.json", config)
        shared.atomic_write_json(metadata_path, metadata)
        try:
            if config["method"] == "DeepInteract" and config.get("try_gpu", True):
                fraction = float(config.get("cuda_memory_fraction", 0.65))
                torch.cuda.set_per_process_memory_fraction(fraction, int(config.get("gpu", 0)))
            shared.train_model(config, eval_only=eval_only)
            metadata["status"] = "completed"
        except BaseException as error:
            metadata.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            metadata["finished_at"] = _utc_now()
            shared.atomic_write_json(metadata_path, metadata)
    return config


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", help="experiment YAML/JSON; defaults to the selected method template")
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--split", choices=("ratio", "group"))
    parser.add_argument("--run-name", help="unique directory below the machine's runs root")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--dry-run", action="store_true", help="print resolved config without data or GPU access")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--build-cache-only", action="store_true")
    mode.add_argument("--eval-only", action="store_true", help="reload the best checkpoint and rewrite final metrics")
    args = parser.parse_args(argv)
    template = args.config or str(Path(__file__).with_name("configs") / f"{args.method or 'LFRA'}.yaml")
    config = shared.load_config(template)
    if args.method:
        if args.config and config.get("method") != args.method:
            parser.error("--method differs from the supplied configuration; use its matching method template")
        config["method"] = args.method
    if args.split:
        config["split"] = args.split
        config["dataset"]["split_method"] = f"epitope_{args.split}"
    config = shared.apply_overrides(config, args.set)
    execute(config, run_name=args.run_name, dry_run=args.dry_run,
            build_cache_only=args.build_cache_only, eval_only=args.eval_only)


if __name__ == "__main__":
    main()
