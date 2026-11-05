"""Supplied local-frame 3D RoPE model in the shared benchmark interface.

The attention calculation matches ``opensource_lf3drope/model.py``: pair
displacements are expressed in the query residue's N--CA--C frame and rotate
the corresponding key subspace.  The rotary factor is the only term through
which coordinates enter; the supplied companion distance-RBF and local-frame
Fourier biases are deliberately absent.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
from torch import Tensor

from ..se3bench.common import (
    AttentionStack,
    DenseSelfAttentionBase,
    GeometryPredictor,
    ResidualAttentionLayer,
)


def safe_normalize(vector: Tensor, eps: float = 1.0e-8) -> Tensor:
    return vector / vector.norm(dim=-1, keepdim=True).clamp_min(eps)


def build_local_frames(
    coords_ca: Tensor,
    coords_n: Tensor,
    coords_c: Tensor,
) -> Tensor:
    """Build the source model's residue-centered N--CA--C frames."""

    clean_ca = torch.nan_to_num(coords_ca, nan=0.0, posinf=0.0, neginf=0.0)
    clean_n = torch.nan_to_num(coords_n, nan=0.0, posinf=0.0, neginf=0.0)
    clean_c = torch.nan_to_num(coords_c, nan=0.0, posinf=0.0, neginf=0.0)
    first = safe_normalize(clean_c - clean_ca)
    second = clean_n - clean_ca
    second = second - (second * first).sum(dim=-1, keepdim=True) * first
    second = safe_normalize(second)
    third = safe_normalize(torch.cross(first, second, dim=-1))
    second = safe_normalize(torch.cross(third, first, dim=-1))
    return torch.stack((first, second, third), dim=-1)


def local_pair_vectors(
    coords: Tensor,
    frames: Tensor,
    coord_mask: Optional[Tensor] = None,
) -> Tensor:
    """Return source-model vectors ``R_i^T (x_j - x_i)``."""

    clean = torch.nan_to_num(coords, nan=0.0, posinf=0.0, neginf=0.0)
    displacement = clean[:, None, :, :] - clean[:, :, None, :]
    local = torch.einsum("bijc,bica->bija", displacement, frames)
    if coord_mask is not None:
        pair_mask = coord_mask[:, :, None] & coord_mask[:, None, :]
        local = local.masked_fill(~pair_mask[..., None], 0.0)
    return local


class LocalFrame3DRoPEAttention(DenseSelfAttentionBase):
    """Self-attention with query-frame pair vectors rotating key channels."""

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float,
        *,
        n_rope_freqs: int = 5,
        rope_min_freq: float = 0.015,
        rope_max_freq: float = 0.8,
    ) -> None:
        super().__init__(d_model, n_heads, dropout)
        self.n_rope_freqs = min(int(n_rope_freqs), self.head_dim // 6)
        if self.n_rope_freqs < 1:
            raise ValueError(
                "head dimension must contain at least one 3D RoPE frequency"
            )
        self.rope_dim = 3 * self.n_rope_freqs * 2
        self.rest_dim = self.head_dim - self.rope_dim
        self.register_buffer(
            "rope_frequencies",
            torch.logspace(
                math.log10(rope_min_freq),
                math.log10(rope_max_freq),
                steps=self.n_rope_freqs,
            ),
        )

    def rotary_logits(
        self,
        query: Tensor,
        key: Tensor,
        local_displacement: Tensor,
    ) -> Tensor:
        batch, heads, length, _ = query.shape
        query_rope = query[..., : self.rope_dim].view(
            batch,
            heads,
            length,
            3,
            self.n_rope_freqs,
            2,
        )
        key_rope = key[..., : self.rope_dim].view(
            batch,
            heads,
            length,
            3,
            self.n_rope_freqs,
            2,
        )
        query_pair = query_rope.unsqueeze(3)
        key_pair = key_rope.unsqueeze(2)
        theta = (
            local_displacement[:, None, :, :, :, None]
            * self.rope_frequencies.view(1, 1, 1, 1, 1, -1)
        )
        cosine = torch.cos(theta)
        sine = torch.sin(theta)
        key_0, key_1 = key_pair[..., 0], key_pair[..., 1]
        rotated_0 = key_0 * cosine - key_1 * sine
        rotated_1 = key_0 * sine + key_1 * cosine
        logits = (
            query_pair[..., 0] * rotated_0
            + query_pair[..., 1] * rotated_1
        ).sum(dim=(-1, -2))
        if self.rest_dim:
            logits = logits + torch.matmul(
                query[..., self.rope_dim :],
                key[..., self.rope_dim :].transpose(-2, -1),
            )
        return logits

    def forward(
        self,
        x: Tensor,
        *,
        coords_ca: Tensor,
        coords_n: Tensor,
        coords_c: Tensor,
        token_mask: Optional[Tensor] = None,
        coord_mask: Optional[Tensor] = None,
        edge_index: Optional[Tensor] = None,
    ) -> Tensor:
        del edge_index
        query, key, value = self.project_qkv(x)
        frames = build_local_frames(coords_ca, coords_n, coords_c)
        local_displacement = local_pair_vectors(
            coords_ca,
            frames,
            coord_mask,
        )
        logits = self.rotary_logits(query, key, local_displacement) * self.scale
        return self.aggregate(logits, value, token_mask)


class Model(GeometryPredictor):
    """Shared epitope predictor with supplied local-frame 3D rotary attention."""

    def __init__(
        self,
        input_ab_dim: int,
        input_ag_dim: int,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        dim_ff: int = 512,
        dropout: float = 0.1,
        n_layers_ab: int = 1,
        n_layers_ag: int = 1,
        n_layers_cross: int = 2,
        geometry_config: Optional[dict[str, Any]] = None,
    ) -> None:
        geometry_config = dict(geometry_config or {})

        def encoder_factory(n_layers: int) -> AttentionStack:
            layers = []
            for _ in range(n_layers):
                attention = LocalFrame3DRoPEAttention(
                    d_model,
                    n_heads,
                    dropout,
                    n_rope_freqs=int(
                        geometry_config.get("n_rope_freqs", 5)
                    ),
                    rope_min_freq=float(
                        geometry_config.get("rope_min_freq", 0.015)
                    ),
                    rope_max_freq=float(
                        geometry_config.get("rope_max_freq", 0.8)
                    ),
                )
                layers.append(
                    ResidualAttentionLayer(
                        attention,
                        d_model,
                        dim_ff,
                        dropout,
                    )
                )
            return AttentionStack(layers)

        super().__init__(
            input_ab_dim,
            input_ag_dim,
            encoder_factory,
            d_model=d_model,
            n_heads=n_heads,
            dim_ff=dim_ff,
            dropout=dropout,
            n_layers_ab=n_layers_ab,
            n_layers_ag=n_layers_ag,
            n_layers_cross=n_layers_cross,
        )


__all__ = [
    "LocalFrame3DRoPEAttention",
    "Model",
    "build_local_frames",
    "local_pair_vectors",
]
