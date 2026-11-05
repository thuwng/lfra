"""Removing or replacing the antibody in an epitope prediction.

The benchmark's claim is that a prediction is conditioned on *which* antibody is
present, not only on the antigen.  This module builds the counterfactual inputs,
leaving the antigen and the label bit-identical so any change in the prediction is
attributable to the antibody alone.  Four interventions are provided, because they
answer different objections:

``canonical_antibody`` (the ``zero`` and ``mean`` variants) replaces the whole
antibody bundle with one fixed, byte-identical placeholder.  Nothing
antibody-derived survives -- not the PLM embedding, not a coordinate, not an edge,
not the token count, not the length of a DeepInteract full-chain context -- so the
blinded prediction is a pure function of the antigen.  ``zero`` uses the zero
vector; ``mean`` uses the mean training-split IgFold CDR embedding, which is closer
to the distribution the checkpoint trained on.  Their gap prices how much of the
drop is the particular constant rather than the missing information.

``mismatched_antibody`` (the ``mismatched`` and ``dispersion`` variants)
substitutes another complex's real antibody bundle: every tensor is in
distribution, only the pairing is wrong.  A model that conditions on the antibody
must lose accuracy on a wrong partner; a model that merely reads the antigen loses
nothing.  ``dispersion`` draws several such donors and reports how far the
prediction moves across them, which is antibody conditioning measured without a
threshold.

Three conventions are easy to get wrong.

*``mask_b`` stays all-true.*  An all-false memory mask makes
``nn.MultiheadAttention`` softmax over a fully masked key row and emit NaN, which
would report the ablation as a numerical failure instead of a score.

*One token is inert, and one token is the point.*  With a constant feature, no
valid coordinate and no edge, the antibody encoder emits one identical vector and
cross-attention over identical keys weights them uniformly whatever their number,
so the token count cannot leak.  Fixing it at one removes the last antibody-derived
scalar from the canonical input.

*DeepInteract is blinded through ``structure_ab`` too.*  That method ignores the
shared coordinate tensors and reads the full-chain context instead, including
``chain_id`` and ``residue_index`` for its learned endpoint embeddings.  Leaving
the context intact would leave the antibody's real sequence positions in the input.
(Only LFRA is exercised by this ablation, but the guard keeps the helper total.)
"""
from __future__ import annotations

import dataclasses
import hashlib
from typing import Any, Optional, Sequence

import torch
from torch import Tensor

from .transforms import generator_for

# The antibody side of the shared batch interface.  Everything named here is
# replaced and nothing else is touched, so the antigen tensors and the label stay
# bit-identical to the clean evaluation.
ANTIBODY_FIELDS = (
    "x_b", "coords_ca_ab", "coords_n_ab", "coords_c_ab",
    "coord_mask_ab", "mask_b", "edge_index_ab",
)
BACKBONE_FIELDS = ("coords_ca_ab", "coords_n_ab", "coords_c_ab")
CONTEXT_FIELDS = ("coords", "atom_mask", "chain_id", "residue_index", "link_mask",
                  "selected_indices", "selected_coord_mask")

CANONICAL_TOKENS = 1
CANONICAL_CONTEXT_LENGTH = 1


def blank_context() -> dict[str, Tensor]:
    """A DeepInteract full-chain antibody context that holds no residue at all.

    ``full_chain_features`` requires a nonempty chain and masks every derived
    feature by ``atom_mask`` and ``link_mask``, so one all-invalid position is
    enough to make the whole context inert.  ``chain_id`` and ``residue_index``
    are constant, which is what makes ``selected_indices`` inert as well: every
    tensor it selects from now returns the same value for any index.
    """

    length = CANONICAL_CONTEXT_LENGTH
    return {
        "coords": torch.zeros(length, 4, 3, dtype=torch.float32),
        "atom_mask": torch.zeros(length, 4, dtype=torch.bool),
        "chain_id": torch.zeros(length, dtype=torch.long),
        "residue_index": torch.zeros(length, dtype=torch.long),
        "link_mask": torch.zeros(max(length - 1, 0), dtype=torch.bool),
        "selected_indices": torch.zeros(CANONICAL_TOKENS, dtype=torch.long),
        "selected_coord_mask": torch.zeros(CANONICAL_TOKENS, dtype=torch.bool),
    }


def canonical_antibody(sample: Any, fill: Optional[Tensor] = None) -> Any:
    """Return a copy of ``sample`` whose antibody side is one fixed placeholder.

    ``fill`` is the constant antibody embedding, one value per PLM channel; it
    defaults to zero.  The result is identical for every complex of a given PLM
    width, which ``antibody_fingerprint`` exists to assert rather than assume.
    """

    width = int(sample.x_b.size(-1))
    if fill is None:
        fill = torch.zeros(width, dtype=sample.x_b.dtype)
    fill = fill.reshape(-1)
    if fill.numel() != width:
        raise ValueError(f"fill has {fill.numel()} channels, the antibody embedding has {width}")
    if not torch.isfinite(fill).all():
        raise ValueError("the antibody fill embedding is not finite")
    tokens = CANONICAL_TOKENS
    fields: dict[str, Any] = {
        "x_b": fill.to(sample.x_b.dtype).reshape(1, width).expand(tokens, width).contiguous(),
        "coord_mask_ab": torch.zeros(tokens, dtype=torch.bool),
        "mask_b": torch.ones(tokens, dtype=torch.bool),
        "edge_index_ab": torch.zeros(2, 0, dtype=sample.edge_index_ab.dtype),
    }
    for name in BACKBONE_FIELDS:
        fields[name] = torch.zeros(tokens, 3, dtype=getattr(sample, name).dtype)
    if getattr(sample, "structure_ab", None) is not None:
        fields["structure_ab"] = blank_context()
    return dataclasses.replace(sample, **fields)


def mismatched_antibody(sample: Any, donor: Any) -> Any:
    """Return ``sample`` with ``donor``'s antibody attached to its own antigen.

    Every substituted tensor is a real one taken from a real complex, so the input
    is in distribution by construction and only the pairing is wrong.  The donor's
    token count is kept: a real antibody has a real CDR length, and reproducing
    that is what makes this the in-distribution control.
    """

    if sample.abdbid == donor.abdbid:
        raise ValueError(f"{sample.abdbid} cannot be mismatched against itself")
    if int(donor.x_b.size(-1)) != int(sample.x_b.size(-1)):
        raise ValueError(
            f"{sample.abdbid}/{donor.abdbid}: antibody embedding widths differ "
            f"({sample.x_b.size(-1)} vs {donor.x_b.size(-1)})"
        )
    fields = {name: getattr(donor, name) for name in ANTIBODY_FIELDS}
    if (getattr(sample, "structure_ab", None) is None) != (getattr(donor, "structure_ab", None) is None):
        raise ValueError(f"{sample.abdbid}/{donor.abdbid}: full-chain contexts are not both present")
    if getattr(sample, "structure_ab", None) is not None:
        fields["structure_ab"] = donor.structure_ab
    return dataclasses.replace(sample, **fields)


def mean_antibody_embedding(data_list: Sequence[Any], indices: Sequence[int]) -> tuple[Tensor, int]:
    """Mean IgFold CDR embedding over the given split, and the token count behind it.

    Accumulated in float64 so the result does not depend on the summation order of a
    large split.  Callers pass training-split indices only: the constant that stands
    in for "an average antibody" must not be estimated from the split it is scored on.
    """

    total: Optional[Tensor] = None
    tokens = 0
    for index in indices:
        embedding = data_list[int(index)].x_b
        summed = embedding.double().sum(dim=0)
        total = summed if total is None else total + summed
        tokens += int(embedding.size(0))
    if total is None or tokens == 0:
        raise ValueError("no antibody tokens to average")
    return (total / tokens).float(), tokens


def draw_donors(abdbid: str, pool: Sequence[str], *, protocol: str, seed: int,
                count: int) -> list[str]:
    """Draw ``count`` distinct donor complexes for ``abdbid``, never itself.

    A pure function of ``(protocol, seed, abdbid, pool)``, so every method is shown
    the same wrong antibody for the same complex and a difference between methods
    cannot come from a difference in the donor.  Asking for one donor and asking for
    the first of several returns the same donor, which keeps the mismatched and
    dispersion variants comparable.
    """

    candidates = sorted(name for name in pool if name != abdbid)
    if count < 1:
        raise ValueError(f"donor count must be positive, got {count}")
    if len(candidates) < count:
        raise ValueError(f"{abdbid}: need {count} donors but only {len(candidates)} candidates")
    generator = generator_for(protocol, seed, abdbid, "donor")
    order = torch.randperm(len(candidates), generator=generator).tolist()
    return [candidates[position] for position in order[:count]]


def antibody_fingerprint(sample: Any) -> str:
    """Hash the antibody side of one sample, to assert it is the same for all.

    A canonical bundle that silently varied per complex would invalidate the
    "pure function of the antigen" claim without any symptom in the metrics, so the
    drivers record this hash instead of trusting the constructor.
    """

    digest = hashlib.sha256()
    for name in ANTIBODY_FIELDS:
        tensor = getattr(sample, name).detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(b"\0")
        digest.update(str(tuple(tensor.shape)).encode("utf-8"))
        digest.update(b"\0")
        digest.update(tensor.numpy().tobytes())
        digest.update(b"\0")
    structure = getattr(sample, "structure_ab", None)
    if structure is not None:
        missing = sorted(set(CONTEXT_FIELDS) - set(structure))
        if missing:
            raise ValueError(f"{sample.abdbid}: full-chain context is missing {missing}")
        for name in CONTEXT_FIELDS:
            tensor = structure[name].detach().cpu().contiguous()
            digest.update(f"structure_ab.{name}".encode("utf-8"))
            digest.update(b"\0")
            digest.update(str(tuple(tensor.shape)).encode("utf-8"))
            digest.update(b"\0")
            digest.update(tensor.numpy().tobytes())
            digest.update(b"\0")
    return digest.hexdigest()


__all__ = [
    "ANTIBODY_FIELDS", "CANONICAL_CONTEXT_LENGTH", "CANONICAL_TOKENS",
    "antibody_fingerprint", "blank_context", "canonical_antibody", "draw_donors",
    "mean_antibody_embedding", "mismatched_antibody",
]
