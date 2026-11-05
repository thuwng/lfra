"""Global-frame 3D RoPE encoder.

The rotary factor is the only term through which coordinates enter; the companion
distance-RBF and global Fourier biases are deliberately absent, so that this
method differs from ``LFRA`` in the frame used for the displacement and in
nothing else.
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


class GlobalFrame3DRoPEAttention(DenseSelfAttentionBase):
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
            raise ValueError("head dimension must contain at least one 3D RoPE frequency")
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
        self, query: Tensor, key: Tensor, displacement: Tensor
    ) -> Tensor:
        batch, heads, length, _ = query.shape
        query_rope = query[..., : self.rope_dim].view(
            batch, heads, length, 3, self.n_rope_freqs, 2
        )
        key_rope = key[..., : self.rope_dim].view(
            batch, heads, length, 3, self.n_rope_freqs, 2
        )
        query_pair = query_rope.unsqueeze(3)
        key_pair = key_rope.unsqueeze(2)
        theta = (
            displacement[:, None, :, :, :, None]
            * self.rope_frequencies.view(1, 1, 1, 1, 1, -1)
        )
        cosine = torch.cos(theta)
        sine = torch.sin(theta)
        key_0, key_1 = key_pair[..., 0], key_pair[..., 1]
        rotated_0 = key_0 * cosine - key_1 * sine
        rotated_1 = key_0 * sine + key_1 * cosine
        logits = (
            query_pair[..., 0] * rotated_0 + query_pair[..., 1] * rotated_1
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
        del coords_n, coords_c, edge_index
        query, key, value = self.project_qkv(x)
        clean = torch.nan_to_num(coords_ca, nan=0.0, posinf=0.0, neginf=0.0)
        displacement = clean[:, None, :, :] - clean[:, :, None, :]
        pair_mask = None
        if coord_mask is not None:
            pair_mask = coord_mask[:, :, None] & coord_mask[:, None, :]
            displacement = displacement.masked_fill(~pair_mask[..., None], 0.0)

        logits = self.rotary_logits(query, key, displacement) * self.scale
        return self.aggregate(logits, value, token_mask)


class Model(GeometryPredictor):
    """Shared epitope predictor with supplied global-frame 3D rotary attention."""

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
                attention = GlobalFrame3DRoPEAttention(
                    d_model,
                    n_heads,
                    dropout,
                    n_rope_freqs=int(geometry_config.get("n_rope_freqs", 5)),
                    rope_min_freq=float(geometry_config.get("rope_min_freq", 0.015)),
                    rope_max_freq=float(geometry_config.get("rope_max_freq", 0.8)),
                )
                layers.append(
                    ResidualAttentionLayer(attention, d_model, dim_ff, dropout)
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


__all__ = ["GlobalFrame3DRoPEAttention", "Model"]
