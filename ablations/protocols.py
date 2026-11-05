"""The coordinate-perturbation protocol specifications.

Pure data and pure functions on dicts.  This module deliberately imports nothing
from ``baselines`` and nothing heavy, so a launcher or a manifest generator can
read it without torch, scikit-learn or biopython installed.  The driver that
actually evaluates the protocols is ``perturbation_eval.py``.

``SCHEMA`` names the on-disk report format, not this release.  It is kept at its
original value so reports already produced by these protocols stay readable.
"""
from __future__ import annotations

from typing import Any

SCHEMA = "exp261101_perturbation_v1"
RIGID_KINDS = ("translation", "so3", "se3")
NOISE_SIGMAS = (0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
METRIC_NAMES = ("auprc", "auroc", "mcc", "precision", "recall", "f1")

PROTOCOLS: dict[str, dict[str, Any]] = {
    "whole_rigid": {
        "title": "whole-complex rigid transformations",
        "mode": "whole",
        "prefix": "whole_complex",
        "kinds": RIGID_KINDS,
        "seeds": (42,),
        "subset_size": 50,
        "subset_seed": 42,
        "claim": "invariance",
    },
    "independent_rigid": {
        "title": "independent antigen/antibody diagnostic transformations",
        "mode": "independent",
        "prefix": "independent",
        "kinds": RIGID_KINDS,
        "seeds": (42, 43),
        # Each transform seed draws its own 50-complex subset, as specified.
        "subset_size": 50,
        "subset_seed": None,
        "claim": "diagnostic",
    },
    # sigma is chosen against measured ASEP scales rather than by taste: the
    # median nearest-neighbour CA-CA spacing is 3.80 A, the CA-N / CA-C bonds that
    # define the local frame are about 1.46 / 1.52 A, and 2.2 A is the longest
    # C-N distance the DeepInteract context still calls a peptide bond, so 2.0 A is
    # a natural ceiling.  The frame is much more sensitive than those bond lengths
    # suggest -- measured on synthetic backbones, 0.05 A of noise already rotates
    # the N-CA-C frame by a few degrees and 0.5 A by tens -- which is precisely why
    # the report records the frame rotation each sigma actually induces instead of
    # leaving the reader to convert Angstrom into something the model sees.
    "coordinate_noise": {
        "title": "coordinate noise, independent per atom",
        "mode": "noise",
        "prefix": "noise",
        "noise_mode": "per_atom",
        "sigmas": NOISE_SIGMAS,
        "seeds": (42,),
        "subset_size": 0,  # 0 means the whole test split
        "subset_seed": 42,
        "claim": "robustness",
    },
    # The same noise ladder, but one vector per residue applied to N, CA and C
    # together.  Bond lengths and frame orientations are then preserved exactly and
    # only the residue position moves, which is how coordinate error actually
    # appears in an experimental structure.  Reported alongside the per-atom
    # protocol because the two answer different questions and the per-atom one is
    # adversarial to local-frame methods by construction.
    "coordinate_noise_residue": {
        "title": "coordinate noise, one rigid jitter per residue",
        "mode": "noise",
        "prefix": "noise_residue",
        "noise_mode": "per_residue",
        "sigmas": NOISE_SIGMAS,
        "seeds": (42,),
        "subset_size": 0,
        "subset_seed": 42,
        "claim": "robustness",
    },
}


def perturbation_grid(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    """Every perturbation instance this protocol evaluates, in a fixed order.

    A protocol with several transform seeds emits the same ``perturbation`` name
    once per seed -- ``independent_rigid`` therefore lists ``independent_so3``
    twice -- and the ``seed`` and ``subset_seed`` fields say which draw a block
    came from.  The summarizer deliberately pools them, so one row covers every
    transform seed and every model seed; the counts it reports say how many.
    """

    if protocol["mode"] == "noise":
        return [{"perturbation": f"{protocol['prefix']}_{sigma:g}A", "seed": seed, "kind": None,
                 "sigma": float(sigma), "subset_seed": int(protocol["subset_seed"])}
                for seed in protocol["seeds"] for sigma in protocol["sigmas"]]
    return [{"perturbation": f"{protocol['prefix']}_{kind}", "seed": seed, "kind": kind,
             "sigma": None, "subset_seed": int(protocol["subset_seed"] or seed)}
            for seed in protocol["seeds"] for kind in protocol["kinds"]]


__all__ = ["METRIC_NAMES", "NOISE_SIGMAS", "PROTOCOLS", "RIGID_KINDS", "SCHEMA",
           "perturbation_grid"]
