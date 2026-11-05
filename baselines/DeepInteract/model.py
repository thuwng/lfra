"""Shared epitope predictor with full-chain-context GeoT intra-chain encoders.

The shared GeometryPredictor owns projections, cross attention and the prediction
head. Full-chain structure is mandatory: selected CDR and surface nodes cannot
be treated as a contiguous physical backbone. GeoT is adapted from DeepInteract
(GPL-3.0); see layers.py for upstream provenance and LICENSE for the terms.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

from torch import Tensor, nn

from ..se3bench.common import GeometryPredictor
from .geometry import build_geometry
from .layers import GeoTEncoder


class DeepInteractEncoder(nn.Module):
    """Adapt GeoT to the shared chain interface using full-chain geometry only."""

    def __init__(
        self,
        encoder: GeoTEncoder,
        *,
        k: int,
        num_rbf: int,
        geo_nbrhd_size: int,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.k = int(k)
        self.num_rbf = int(num_rbf)
        self.geo_nbrhd_size = int(geo_nbrhd_size)

    def forward(
        self,
        h: Tensor,
        ca: Tensor,
        n: Tensor,
        c: Tensor,
        token_mask: Optional[Tensor] = None,
        coord_mask: Optional[Tensor] = None,
        edge_index: Optional[Tensor] = None,
        structure: Optional[Mapping[str, Tensor]] = None,
    ) -> Tensor:
        # Selected coordinates and graph edges are interface aliases only.
        # Each invocation builds geometry within this protein, never AB-AG edges.
        del ca, n, c, coord_mask, edge_index
        if structure is None:
            raise ValueError(
                "DeepInteract requires full-chain structure; use attach_structure "
                "and batch_context to supply structure_ab/structure_ag"
            )
        geometry = build_geometry(
            structure,
            token_mask=token_mask,
            k=self.k,
            num_rbf=self.num_rbf,
            geo_nbrhd_size=self.geo_nbrhd_size,
        )
        return self.encoder(h, geometry)


class Model(GeometryPredictor):
    """One GeoT layer per protein with the fixed shared prediction head."""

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
        config = dict(geometry_config or {})
        for key, expected in (
            ("deepinteract_frame_mode", "ca_trace"),
            ("deepinteract_relative_rotation", "corrected"),
            ("deepinteract_rbf_distance", "euclidean"),
            ("deepinteract_num_rbf", 18),
        ):
            if config.get(key, expected) != expected:
                raise ValueError(f"This documented adaptation requires {key}={expected!r}")
        knn = int(config.get("deepinteract_knn", 20))
        num_rbf = int(config.get("deepinteract_num_rbf", 18))
        geo_nbrhd_size = int(config.get("deepinteract_geo_nbrhd_size", 2))

        def encoder_factory(n_layers: int) -> DeepInteractEncoder:
            if n_layers != 1:
                raise ValueError("DeepInteract chain encoders require exactly one GeoT layer")
            return DeepInteractEncoder(
                GeoTEncoder(
                    d_model=d_model,
                    n_heads=n_heads,
                    n_layers=1,
                    dropout=dropout,
                    node_count_limit=int(config.get("deepinteract_node_count_limit", 2304)),
                    norm_to_apply=str(config.get("deepinteract_norm", "batch")),
                    checkpoint_min_tokens=int(config.get("deepinteract_checkpoint_min_tokens", 512)),
                ),
                k=knn,
                num_rbf=num_rbf,
                geo_nbrhd_size=geo_nbrhd_size,
            )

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


__all__ = ["Model", "DeepInteractEncoder"]
