"""Geometry-free reference: the projections feed cross-attention directly.

This baseline removes both self-attention chain encoders, so each partner's PLM
embedding is projected to ``d_model`` and handed straight to cross-attention.
No coordinate tensor reaches any computation, which makes this the ablation that
isolates the entire geometric mechanism at once rather than one part of it.
"""

from __future__ import annotations

from typing import Any, Optional

from ..se3bench.common import AttentionStack, GeometryPredictor


class Model(GeometryPredictor):
    """Shared epitope predictor with no chain encoder and therefore no geometry."""

    def __init__(
        self,
        input_ab_dim: int,
        input_ag_dim: int,
        *,
        d_model: int = 256,
        n_heads: int = 8,
        dim_ff: int = 512,
        dropout: float = 0.1,
        n_layers_ab: int = 0,
        n_layers_ag: int = 0,
        n_layers_cross: int = 2,
        geometry_config: Optional[dict[str, Any]] = None,
    ) -> None:
        unexpected = sorted(set(dict(geometry_config or {})))
        if unexpected:
            raise ValueError(
                f"this baseline injects no geometry, so it takes no geometry settings; got {unexpected}"
            )
        for name, count in (("n_layers_ab", n_layers_ab), ("n_layers_ag", n_layers_ag)):
            if int(count) != 0:
                raise ValueError(
                    f"{name} must be 0 for the geometry-free baseline, got {count!r}"
                )

        def encoder_factory(n_layers: int) -> AttentionStack:
            del n_layers
            return AttentionStack([])

        super().__init__(
            input_ab_dim,
            input_ag_dim,
            encoder_factory,
            d_model=d_model,
            n_heads=n_heads,
            dim_ff=dim_ff,
            dropout=dropout,
            n_layers_ab=0,
            n_layers_ag=0,
            n_layers_cross=n_layers_cross,
        )


__all__ = ["Model"]
