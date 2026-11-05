"""Deterministic coordinate perturbations for the geometric invariance diagnostics.

Every perturbation is a pure function of ``(protocol, seed, abdbid)``, so the same
complex receives byte-identical transformed coordinates for every method.  That
is what makes the cross-method comparison meaningful: a difference between two
methods cannot come from a difference in the perturbation they were shown.

Two conventions matter and are easy to get wrong.

*Invalid residues are never perturbed.*  The loader stores the all-zero vector as
the sentinel for an unresolved residue and marks it false in ``coord_mask``.  A
perturbation must leave that sentinel exactly zero, otherwise it invents an atom
that the structure does not have.  Rigid transforms therefore use ``torch.where``
against the mask, and noise is multiplied by it.

*The DeepInteract full-chain context is perturbed consistently.*  That method
ignores the shared coordinate tensors and reads ``structure_{ab,ag}`` instead, and
``validate_context_against_sample`` requires the selected N/CA/C rows of the
context to equal the shared coordinates exactly.  Perturbing one and not the
other would silently evaluate DeepInteract on clean geometry.
"""
from __future__ import annotations

import dataclasses
import hashlib
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import torch
from torch import Tensor


BACKBONE_ATOMS = ("coords_n", "coords_ca", "coords_c")
PARTNERS = ("ab", "ag")


def sample_uniform_so3(batch_size: int, *, device=None, dtype=torch.float32,
                     generator=None) -> Tensor:
    """One rotation per batch element, uniform over SO(3).

    A unit quaternion drawn from a standard normal in four dimensions and normalized
    is uniform on the 3-sphere, and the map to SO(3) is the usual double cover, so the
    resulting rotation is Haar-uniform.  This is the distribution the rigid-transform
    protocols draw their diagnostic rotations from.
    """

    quaternion = torch.randn(batch_size, 4, device=device, dtype=dtype, generator=generator)
    quaternion = quaternion / quaternion.norm(dim=-1, keepdim=True).clamp_min(torch.finfo(dtype).tiny)
    w, x, y, z = quaternion.unbind(dim=-1)
    return torch.stack((
        1 - 2 * (y.square() + z.square()), 2 * (x * y - w * z), 2 * (x * z + w * y),
        2 * (x * y + w * z), 1 - 2 * (x.square() + z.square()), 2 * (y * z - w * x),
        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x.square() + y.square()),
    ), dim=-1).reshape(batch_size, 3, 3)


def derived_seed(*parts: Any) -> int:
    """Return a stable 63-bit seed for a perturbation instance.

    Hashing rather than arithmetic combination keeps the streams for different
    complexes, protocols and noise levels independent, and keeps them identical
    on every machine and every method.
    """

    payload = "|".join(str(part) for part in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") >> 1


def generator_for(*parts: Any) -> torch.Generator:
    return torch.Generator().manual_seed(derived_seed(*parts))


@dataclass(frozen=True)
class RigidTransform:
    """One rotation/translation pair in the row-vector convention x -> x R^T + t."""

    kind: str
    rotation: Tensor
    translation: Tensor

    @property
    def rotation_angle_degrees(self) -> float:
        trace = float(self.rotation.diagonal().sum())
        cosine = max(-1.0, min(1.0, (trace - 1.0) / 2.0))
        return float(torch.rad2deg(torch.tensor(cosine).arccos()))

    @property
    def translation_norm(self) -> float:
        return float(self.translation.norm())

    def apply(self, coords: Tensor, valid: Optional[Tensor] = None) -> Tensor:
        moved = coords @ self.rotation.to(coords.dtype).T + self.translation.to(coords.dtype)
        if valid is None:
            return moved
        return torch.where(valid.unsqueeze(-1), moved, coords)

    def describe(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "rotation": [[round(float(v), 9) for v in row] for row in self.rotation],
            "translation": [round(float(v), 9) for v in self.translation],
            "rotation_angle_degrees": round(self.rotation_angle_degrees, 6),
            "translation_norm_angstrom": round(self.translation_norm, 6),
        }


def uniform_unit_vector(generator: torch.Generator) -> Tensor:
    vector = torch.randn(3, generator=generator, dtype=torch.float64)
    return (vector / vector.norm().clamp_min(1e-12)).to(torch.float32)


def draw_rotation(generator: torch.Generator) -> Tensor:
    # The same quaternion sampler the training-time augmentation uses, so the
    # diagnostic distribution is Haar-uniform over SO(3).
    return sample_uniform_so3(1, generator=generator)[0]


def complex_diameter(sample: Any) -> float:
    """Largest CA-CA distance over both partners, used to scale translations."""

    parts = []
    for partner in PARTNERS:
        coords = getattr(sample, f"coords_ca_{partner}")
        valid = getattr(sample, f"coord_mask_{partner}")
        coords = coords[valid]
        if coords.shape[0]:
            parts.append(coords)
    if not parts:
        return 0.0
    joined = torch.cat(parts, dim=0).double()
    # Direct subtraction, not torch.cdist: cdist expands into squared norms whose
    # cancellation error grows with the coordinate magnitude.
    return float((joined[:, None, :] - joined[None, :, :]).norm(dim=-1).max())


def draw_rigid(kind: str, generator: torch.Generator, diameter: float) -> RigidTransform:
    """Draw one transform.  Translation magnitude is scaled to the complex itself.

    A fixed Angstrom shift would be arbitrary and would not transfer between a
    small antibody-antigen pair and a large one, so the magnitude is drawn
    uniformly from ``[0, diameter]``: the complex is displaced by at most its own
    extent.  Rotation is uniform on SO(3) and independent of scale.
    """

    if kind not in ("translation", "so3", "se3"):
        raise ValueError(f"unknown rigid transform kind {kind!r}")
    identity = torch.eye(3, dtype=torch.float32)
    rotation = identity if kind == "translation" else draw_rotation(generator)
    if kind == "so3":
        translation = torch.zeros(3, dtype=torch.float32)
    else:
        magnitude = float(torch.rand(1, generator=generator, dtype=torch.float64)) * max(diameter, 0.0)
        translation = (magnitude * uniform_unit_vector(generator)).to(torch.float32)
    return RigidTransform(kind=kind, rotation=rotation, translation=translation)


def _perturb_partner_coords(
    sample: Any,
    partner: str,
    transform: Optional[RigidTransform],
    noise: Optional[Mapping[str, Tensor]],
) -> dict[str, Tensor]:
    valid = getattr(sample, f"coord_mask_{partner}")
    output = {}
    for atom in BACKBONE_ATOMS:
        name = f"{atom}_{partner}"
        coords = getattr(sample, name)
        if transform is not None:
            coords = transform.apply(coords, valid)
        if noise is not None:
            # Zero the noise on invalid residues so the sentinel stays a sentinel.
            coords = coords + noise[atom] * valid.unsqueeze(-1).to(coords.dtype)
        output[name] = coords.float().contiguous()
    return output


def _perturb_structure(
    structure: Mapping[str, Tensor],
    transform: Optional[RigidTransform],
    noise: Optional[Tensor],
    shared: Optional[Mapping[str, Tensor]] = None,
) -> dict[str, Tensor]:
    """Perturb a DeepInteract full-chain context consistently with the sample."""

    coords = structure["coords"]
    atom_mask = structure["atom_mask"]
    if transform is not None:
        flat = coords.reshape(-1, 3)
        moved = transform.apply(flat, atom_mask.reshape(-1))
        coords = moved.reshape(coords.shape)
    if noise is not None:
        coords = coords + noise * atom_mask.unsqueeze(-1).to(coords.dtype)
    output = dict(structure)
    output["coords"] = coords.float().contiguous()
    if shared is not None:
        # Overwrite the selected N/CA/C rows with exactly the values the shared
        # sample fields now hold, so validate_context_against_sample still passes.
        indices = structure["selected_indices"]
        reconciled = output["coords"].clone()
        for atom_number, atom in enumerate(BACKBONE_ATOMS):
            reconciled[indices, atom_number] = shared[atom]
        output["coords"] = reconciled.float().contiguous()
    return output


def perturb_sample(
    sample: Any,
    *,
    protocol: str,
    seed: int,
    kind: Optional[str] = None,
    sigma: Optional[float] = None,
    mode: str = "whole",
    noise_mode: str = "per_atom",
) -> tuple[Any, dict[str, Any]]:
    """Return ``(perturbed_sample, record)`` for one complex.

    ``mode='whole'`` applies one transform to the entire complex, which a
    geometrically consistent model must not be able to detect.  ``mode=
    'independent'`` draws a separate transform per partner, which additionally
    destroys the antigen-antibody relative pose and so detects any model that
    reads across the interface.  ``sigma`` selects Gaussian coordinate noise
    instead of a rigid transform.

    ``noise_mode`` distinguishes two different experiments that are easy to
    conflate, and they answer different questions.

    ``per_atom`` draws an independent vector for each of N, CA and C.  This is the
    literal reading of "add Gaussian noise to the coordinates", and it is the
    harsher test, but it does not model how a real structure is wrong: it changes
    bond lengths and angles, so at sigma = 0.5 A a CA-N bond of 1.460 A becomes
    1.705 +/- 0.636 A, which is not a residue any more.  Its dominant effect is to
    randomize the N-CA-C frame, because the frame is built on a lever arm of only
    about 1.5 A.  It therefore measures how much a method depends on frame
    orientation, and it is adversarial to local-frame methods by construction.

    ``per_residue`` draws ONE vector per residue and applies it to N, CA and C
    together.  Bond lengths and angles are preserved exactly, the frame
    orientation is preserved exactly (a translation cannot rotate a frame), and
    only the residue's position moves -- which is what coordinate uncertainty in
    an experimental structure actually is, since internal geometry is determined
    far better than absolute placement.  This is the physically meaningful
    robustness question.
    """

    if noise_mode not in ("per_atom", "per_residue"):
        raise ValueError(f"noise_mode must be per_atom or per_residue, got {noise_mode!r}")
    if (kind is None) == (sigma is None):
        raise ValueError("supply exactly one of kind (rigid) or sigma (noise)")
    if sigma is None and mode not in ("whole", "independent"):
        raise ValueError(f"a rigid perturbation needs mode whole or independent, got {mode!r}")
    tag = f"noise{sigma}" if sigma is not None else kind
    record: dict[str, Any] = {
        "protocol": protocol, "mode": mode, "abdbid": sample.abdbid,
        "perturbation": tag, "seed": seed,
        "diameter_angstrom": round(complex_diameter(sample), 4),
    }
    if sigma is not None:
        generator = generator_for(protocol, seed, sample.abdbid, "noise", sigma)
        fields, structures, drawn = {}, {}, {}
        for partner in PARTNERS:
            shape = getattr(sample, f"coords_ca_{partner}").shape
            if noise_mode == "per_residue":
                # One vector per residue, broadcast to all three backbone atoms, so
                # the internal geometry of the residue is untouched.
                shift = torch.randn((shape[0], 3), generator=generator,
                                    dtype=torch.float32) * float(sigma)
                noise = {atom: shift for atom in BACKBONE_ATOMS}
            else:
                noise = {
                    atom: torch.randn(shape, generator=generator, dtype=torch.float32)
                    * float(sigma)
                    for atom in BACKBONE_ATOMS
                }
            drawn[partner] = noise
            fields.update(_perturb_partner_coords(sample, partner, None, noise))
        # Drawn after every shared field so the shared noise is identical whether
        # or not this method also carries a full-chain context.
        for partner in PARTNERS:
            structure = getattr(sample, f"structure_{partner}")
            if structure is not None:
                extra = torch.randn(structure["coords"].shape, generator=generator,
                                    dtype=torch.float32) * float(sigma)
                structures[partner] = _perturb_structure(
                    structure, None, extra,
                    shared={atom: fields[f"{atom}_{partner}"] for atom in BACKBONE_ATOMS},
                )
        record["noise"] = {
            "sigma_angstrom": float(sigma),
            "noise_mode": noise_mode,
            "applied_to": ["coords_n", "coords_ca", "coords_c"],
            "preserves_bond_geometry": noise_mode == "per_residue",
            "invalid_residues_left_at_sentinel": True,
        }
    else:
        fields, structures = {}, {}
        diameter = record["diameter_angstrom"]
        transforms = {}
        if mode == "whole":
            generator = generator_for(protocol, seed, sample.abdbid, "whole", kind)
            transform = draw_rigid(kind, generator, diameter)
            transforms = {"ab": transform, "ag": transform}
        else:
            for partner in PARTNERS:
                generator = generator_for(protocol, seed, sample.abdbid,
                                          "independent", partner, kind)
                transforms[partner] = draw_rigid(kind, generator, diameter)
        for partner in PARTNERS:
            fields.update(_perturb_partner_coords(sample, partner, transforms[partner], None))
            structure = getattr(sample, f"structure_{partner}")
            if structure is not None:
                # Reconciled from the shared fields, not transformed a second time:
                # the two paths run different GEMM shapes and can differ in the last
                # bit, which validate_context_against_sample compares with torch.equal.
                structures[partner] = _perturb_structure(
                    structure, transforms[partner], None,
                    shared={atom: fields[f"{atom}_{partner}"] for atom in BACKBONE_ATOMS},
                )
        record["transforms"] = {partner: transforms[partner].describe() for partner in PARTNERS}
        record["relative_pose_destroyed"] = mode == "independent"
    if structures:
        fields["structure_ab"] = structures.get("ab", sample.structure_ab)
        fields["structure_ag"] = structures.get("ag", sample.structure_ag)
    return dataclasses.replace(sample, **fields), record


def draw_subset(abdbids: Sequence[str], *, seed: int, size: int) -> list[str]:
    """Draw a reproducible complex subset without replacement."""

    if size <= 0:
        return list(abdbids)
    if size > len(abdbids):
        raise ValueError(f"subset size {size} exceeds the {len(abdbids)} available complexes")
    generator = generator_for("subset", seed, "|".join(abdbids))
    order = torch.randperm(len(abdbids), generator=generator).tolist()
    chosen = sorted(abdbids[index] for index in order[:size])
    if len(set(chosen)) != size:
        raise AssertionError("subset draw produced duplicates")
    return chosen


def frame_orientation_shift(sample: Any, perturbed: Any) -> dict[str, float]:
    """Mean local-frame rotation angle induced by a perturbation, in degrees.

    Reported for the noise protocol so that a sigma in Angstrom can be read as
    what it actually does to the N-CA-C frame the rotary factor is built from.
    """

    from baselines.LFRA.model import build_local_frames

    angles = []
    for partner in PARTNERS:
        valid = getattr(sample, f"coord_mask_{partner}")
        before = build_local_frames(
            getattr(sample, f"coords_ca_{partner}")[valid],
            getattr(sample, f"coords_n_{partner}")[valid],
            getattr(sample, f"coords_c_{partner}")[valid],
        )
        after = build_local_frames(
            getattr(perturbed, f"coords_ca_{partner}")[valid],
            getattr(perturbed, f"coords_n_{partner}")[valid],
            getattr(perturbed, f"coords_c_{partner}")[valid],
        )
        relative = torch.einsum("nia,nib->nab", before.double(), after.double())
        trace = relative.diagonal(dim1=-2, dim2=-1).sum(-1)
        cosine = ((trace - 1.0) / 2.0).clamp(-1.0, 1.0)
        angles.append(torch.rad2deg(cosine.arccos()))
    joined = torch.cat(angles) if angles else torch.zeros(0, dtype=torch.float64)
    if joined.numel() == 0:
        return {"residues": 0, "mean_degrees": 0.0, "p95_degrees": 0.0}
    return {
        "residues": int(joined.numel()),
        "mean_degrees": round(float(joined.mean()), 4),
        "p95_degrees": round(float(joined.quantile(0.95)), 4),
    }


__all__ = [
    "RigidTransform", "complex_diameter", "draw_rigid", "draw_subset",
    "frame_orientation_shift", "generator_for", "perturb_sample",
]
