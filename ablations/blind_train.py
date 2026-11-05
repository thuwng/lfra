"""Train the antibody-blind reference: LFRA predicting the epitope from the antigen alone.

This is the capacity-matched control for the blind-inference ablation.  The
architecture, hyperparameters, optimizer, splits and seeds are exactly the full
LFRA reference's; the only change is that the antibody bundle is replaced by one
fixed placeholder before it reaches the model, at train, validation and test time
alike.  The model therefore learns whatever the antigen alone can support, and the
gap between it and the full LFRA is the contribution of the antibody, with no
difference in capacity or protocol to confound it.

The intervention is applied by swapping ``baselines.se3bench.train.prepare_sample``
for a wrapper that blinds each sample first.  Nothing under ``baselines/`` is
edited, which matters: that tree's files are hashed into the implementation
fingerprint every trained checkpoint records, so touching them would invalidate the
reference runs this experiment is compared against.

The resolved config carries an ``ablation`` marker.  Two guards fall out of it for
free: the perturbation driver rebuilds each reference's config from its method
template and refuses a run whose rebuilt config differs scientifically, and the
template has no marker, so a blind run can never be silently scored as a full one;
and the launcher's reference inventory skips any run whose config carries the
marker.  ``--eval-only`` re-scores a blind run through the same wrapper, so it
stays blind.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ablations import antibody  # noqa: E402
from baselines import run as launcher  # noqa: E402
from baselines import runtime  # noqa: E402
from baselines.se3bench import train as shared  # noqa: E402

METHOD = "LFRA"
RUN_PREFIX = "lfra_no_antibody"


def ablation_marker() -> Dict[str, Any]:
    return {
        "name": "antibody_blind_reference",
        "method": METHOD,
        "intervention": "canonical_empty_antibody",
        "antibody_tokens": antibody.CANONICAL_TOKENS,
        "note": "the antibody bundle is replaced by one fixed placeholder at train, val and "
                "test time, so the model predicts the epitope from the antigen alone; capacity, "
                "hyperparameters, splits and seeds match the full LFRA reference",
    }


def install_blinding() -> None:
    """Blind every sample before it is batched, for train, val and test alike.

    ``run_epoch`` resolves ``prepare_sample`` as a module global at call time, so
    replacing the attribute on the module is enough; the original is restored by
    the caller once the run finishes.
    """

    original = shared.prepare_sample

    def blinded(sample: Any, device: Any) -> Dict[str, Any]:
        return original(antibody.canonical_antibody(sample), device)

    shared.prepare_sample = blinded  # type: ignore[assignment]
    install_blinding.original = original  # type: ignore[attr-defined]


def uninstall_blinding() -> None:
    original = getattr(install_blinding, "original", None)
    if original is not None:
        shared.prepare_sample = original  # type: ignore[assignment]


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("ratio", "group"), required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name",
                        help=f"defaults to {RUN_PREFIX}_<split>_s<seed>")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="extra config overrides, applied after split/seed")
    parser.add_argument("--dry-run", action="store_true",
                        help="print the resolved config without data or GPU access")
    parser.add_argument("--eval-only", action="store_true",
                        help="reload the blind checkpoint and rewrite its metrics, still blind")
    args = parser.parse_args(argv)

    template = runtime.REPO_ROOT / "baselines" / "configs" / f"{METHOD}.yaml"
    config = shared.load_config(str(template))
    config["method"] = METHOD
    config["split"] = args.split
    config["dataset"]["split_method"] = f"epitope_{args.split}"
    config = shared.apply_overrides(config, [f"seed={args.seed}", *args.set])
    config["ablation"] = ablation_marker()
    run_name = args.run_name or f"{RUN_PREFIX}_{args.split}_s{args.seed}"

    install_blinding()
    try:
        launcher.execute(config, run_name=run_name,
                         dry_run=args.dry_run, eval_only=args.eval_only)
    finally:
        uninstall_blinding()


if __name__ == "__main__":
    main()
