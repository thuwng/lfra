#!/bin/bash
# Single-machine launcher for the ASEP epitope-prediction benchmark.
#
#   bash scripts/run_local.sh methods
#   bash scripts/run_local.sh protocols
#   bash scripts/run_local.sh train   <method> <ratio|group> <seed> [--set K=V ...]
#   bash scripts/run_local.sh perturb <protocol> [--method M ...] [--split S ...]
#                                                [--run-name GLOB ...]
#   bash scripts/run_local.sh blind-train <ratio|group> <seed> [--set K=V ...]
#   bash scripts/run_local.sh blind-eval  --checkpoints-root DIR [blind_eval options]
#   bash scripts/run_local.sh table       --full-root DIR [--blind-train-root DIR]
#                                         [--blind-inference FILE]
#
# The blind-* steps are the antibody-specificity ablation: blind-train retrains LFRA
# with the antibody removed (antigen only), blind-eval re-scores already-trained LFRA
# checkpoints with the antibody removed or replaced at test time, and table assembles
# the LaTeX result table from the full reference plus both ablations.
#
# Storage is resolved by baselines/runtime.py: environment variable, then
# machine.local.json at the repository root, then a repository-relative default.
#
#   EPITOPE_DATA_ROOT   dataset/asepv1.2.0     ASEP structures, graphs and splits
#   EPITOPE_CACHE_ROOT  .local/cache           the built feature caches
#   EPITOPE_RUNS_ROOT   .local/runs            one directory per run
#
# Both steps need one CUDA GPU.  Training writes a run directory below the runs root;
# a perturbation protocol is inference only and loads the checkpoints already there.
#
# A protocol scores one reference checkpoint per method, split and seed, so the
# selection has to be exact.  Narrow it with --run-name globs and read the per-method
# counts printed before the job starts:
#
#   bash scripts/run_local.sh perturb whole_rigid --method LFRA SpaceFormer
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PYTHON="${PYTHON:-python3}"
RUNS_ROOT="${EPITOPE_RUNS_ROOT:-$ROOT/.local/runs}"
# NoGeometry is the geometry-free control and its Model rejects any encoder layer, so
# its template's placeholder layer count is overridden here.  Every other method runs
# from its template unmodified.
NOGEOMETRY_OVERRIDE=(--set hparams.n_layers_ab=0 --set hparams.n_layers_ag=0)

usage() {
    # The header comment block is the documentation; print it up to the first line
    # that is not a comment, so it cannot drift out of step with the code below.
    sed -n '2,/^[^#]/p' "$0" | sed '/^[^#]/d; s/^# \{0,1\}//' >&2
    exit 2
}

require_gpu() {
    "$PYTHON" -c 'import torch,sys; sys.exit(0 if torch.cuda.is_available() else 1)' || {
        printf 'a visible CUDA GPU is required for this step\n' >&2
        exit 3
    }
}

cmd="${1:-}"; shift || true
case "$cmd" in
    methods)
        ls "$ROOT/baselines/configs" | sed 's/\.yaml$//'
        ;;

    protocols)
        cd "$ROOT" && "$PYTHON" - <<'PY'
from ablations.protocols import PROTOCOLS, perturbation_grid
for name, spec in PROTOCOLS.items():
    grid = perturbation_grid(spec)
    seeds = sorted({point["seed"] for point in grid})
    subset = spec.get("subset_size") or "whole split"
    print(f"{name:26s} {len(grid):2d} points  seeds {seeds}  {subset} complexes")
    print(f"{'':26s} {spec['title']}")
PY
        ;;

    train)
        method="${1:-}"; split="${2:-}"; seed="${3:-}"; shift 3 || usage
        [ -n "$method" ] && [ -n "$split" ] && [ -n "$seed" ] || usage
        [ -f "$ROOT/baselines/configs/$method.yaml" ] || {
            printf 'no config for method %s; try: bash scripts/run_local.sh methods\n' "$method" >&2
            exit 2
        }
        require_gpu
        extra=()
        [ "$method" = "NoGeometry" ] && extra=("${NOGEOMETRY_OVERRIDE[@]}")
        cd "$ROOT" && exec "$PYTHON" -m baselines.run \
            --method "$method" --split "$split" \
            --run-name "${RUN_NAME:-${method}_${split}_s${seed}}" \
            --set "seed=$seed" "${extra[@]}" "$@"
        ;;

    perturb)
        protocol="${1:-}"; shift || usage
        [ -n "$protocol" ] || usage
        # A reference checkpoint is addressed as <reference-root>/runs/<run-name>, so
        # the runs root has to be a directory literally named runs.
        if [ "$(basename "$RUNS_ROOT")" != "runs" ]; then
            printf 'EPITOPE_RUNS_ROOT must be a directory named runs; got %s\n' "$RUNS_ROOT" >&2
            exit 2
        fi
        require_gpu
        methods=(); splits=(); names=()
        while [ $# -gt 0 ]; do
            case "$1" in
                --method)   shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do methods+=("$1"); shift; done ;;
                --split)    shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do splits+=("$1"); shift; done ;;
                --run-name) shift; while [ $# -gt 0 ] && [ "${1#--}" = "$1" ]; do names+=("$1"); shift; done ;;
                *) printf 'unexpected argument %s\n' "$1" >&2; exit 2 ;;
            esac
        done
        inventory="$(mktemp)"
        trap 'rm -f "$inventory"' EXIT
        RUNS_ROOT="$RUNS_ROOT" \
        SELECT_METHODS="${methods[*]:-}" SELECT_SPLITS="${splits[*]:-}" \
        SELECT_NAMES="${names[*]:-}" INVENTORY="$inventory" \
        "$PYTHON" - <<'PY'
import fnmatch, json, os, sys
from pathlib import Path

runs_root = Path(os.environ["RUNS_ROOT"]).expanduser()
methods = os.environ["SELECT_METHODS"].split()
splits = os.environ["SELECT_SPLITS"].split()
patterns = os.environ["SELECT_NAMES"].split()
out = Path(os.environ["INVENTORY"])

found = []
for run in sorted(p for p in runs_root.iterdir() if p.is_dir()) if runs_root.is_dir() else []:
    # Perturbation runs live under the same root and have no threshold to deploy.
    if run.name.startswith("perturb_"):
        continue
    metrics_path = run / "final_metrics.json"
    if not metrics_path.is_file():
        continue
    try:
        metrics = json.loads(metrics_path.read_text())
    except json.JSONDecodeError:
        continue
    if not metrics.get("method") or "best_threshold_by_val_mcc" not in metrics:
        continue
    # The antibody-blind reference is a completed LFRA run with clean-looking metrics,
    # but it is an ablation, not a reference another ablation may score.
    config_path = run / "config.resolved.json"
    if config_path.is_file():
        try:
            if "ablation" in json.loads(config_path.read_text()):
                continue
        except json.JSONDecodeError:
            pass
    if patterns and not any(fnmatch.fnmatch(run.name, p) for p in patterns):
        continue
    method, split = str(metrics["method"]), str(metrics["split"])
    if methods and method not in methods:
        continue
    if splits and split not in splits:
        continue
    found.append({"run_name": run.name, "method": method, "split": split,
                  "seed": metrics.get("seed")})

if not found:
    sys.exit(f"no reference runs under {runs_root} match; train some first")
out.write_text(json.dumps({"schema": "asep_reference_inventory_v1",
                           "runs_root": str(runs_root.resolve()), "runs": found},
                          indent=2, sort_keys=True) + "\n")
by_method = {}
for run in found:
    by_method[run["method"]] = by_method.get(run["method"], 0) + 1
print(f"{len(found)} reference runs over {len(by_method)} methods:")
for method in sorted(by_method):
    print(f"  {method:<16} {by_method[method]}")
PY
        mapfile -t selected < <("$PYTHON" -c '
import json, sys
print("\n".join(sorted({r["method"] for r in json.load(open(sys.argv[1]))["runs"]})))
' "$inventory")
        run_name="perturb_${protocol}_$(IFS=+; echo "${selected[*]}")"
        printf 'protocol %s -> %s/%s\n' "$protocol" "$RUNS_ROOT" "$run_name"
        cd "$ROOT" && EPITOPE_RUNS_ROOT="$RUNS_ROOT" exec "$PYTHON" -m ablations.perturbation_eval \
            --protocol "$protocol" --run-name "$run_name" \
            --inventory "$inventory" --reference-root "$(dirname "$RUNS_ROOT")" \
            --methods "${selected[@]}"
        ;;

    blind-train)
        split="${1:-}"; seed="${2:-}"; shift 2 || usage
        [ -n "$split" ] && [ -n "$seed" ] || usage
        case "$split" in ratio|group) ;; *) usage ;; esac
        require_gpu
        cd "$ROOT" && exec "$PYTHON" -m ablations.blind_train \
            --split "$split" --seed "$seed" "$@"
        ;;

    blind-eval)
        require_gpu
        cd "$ROOT" && exec "$PYTHON" -m ablations.blind_eval "$@"
        ;;

    table)
        cd "$ROOT" && exec "$PYTHON" -m ablations.make_table "$@"
        ;;

    *)
        usage
        ;;
esac
