"""AsEP PLM feature loading with namespace-independent tensor caches."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, fields
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from Bio.Align import PairwiseAligner
from Bio.PDB import PDBParser
from torch import Tensor

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - tqdm is optional for library use.
    tqdm = None


CACHE_SCHEMA = "epitope_prediction_pairs_v4"
# The suite has exactly one input feature source: the supplied PLM embeddings.
AB_EMBEDDING_MODEL = "igfold"
AG_EMBEDDING_MODEL = "esm2"
AA3_TO_AA1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "MSE": "M",
    "SEC": "U",
    "PYL": "O",
}
SPLIT_ALIASES = {
    "ratio": "epitope_ratio",
    "epitope_ratio": "epitope_ratio",
    "group": "epitope_group",
    "epitope_group": "epitope_group",
}


class CacheFingerprintError(ValueError):
    """Raised when a cache was built from a different dataset configuration."""


@dataclass
class PairSample:
    """One antibody-antigen complex represented by ordinary CPU tensors."""

    x_b: Tensor
    x_g: Tensor
    y_g: Tensor
    coords_ca_ab: Tensor
    coords_n_ab: Tensor
    coords_c_ab: Tensor
    coord_mask_ab: Tensor
    coords_ca_ag: Tensor
    coords_n_ag: Tensor
    coords_c_ag: Tensor
    coord_mask_ag: Tensor
    mask_b: Tensor
    mask_g: Tensor
    edge_index_ab: Tensor
    edge_index_ag: Tensor
    abdbid: str
    ag_residue_indices: Tensor
    structure_ab: Optional[Dict[str, Tensor]] = None
    structure_ag: Optional[Dict[str, Tensor]] = None

    def to(self, *args: Any, **kwargs: Any) -> "PairSample":
        """Return a copy with tensor fields and structure tensors moved."""

        values: Dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                value = value.to(*args, **kwargs)
            elif isinstance(value, dict):
                value = {key: tensor.to(*args, **kwargs) for key, tensor in value.items()}
            values[field.name] = value
        return type(self)(**values)

    def pin_memory(self) -> "PairSample":
        """Return a copy with tensor fields and structure tensors pinned."""

        values: Dict[str, Any] = {}
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, Tensor):
                value = value.pin_memory()
            elif isinstance(value, dict):
                value = {key: tensor.pin_memory() for key, tensor in value.items()}
            values[field.name] = value
        return type(self)(**values)


def _resolve_embedding_models(
    *,
    emb_model_ab: Optional[str] = None,
    emb_model_ag: Optional[str] = None,
) -> Tuple[str, str]:
    """Return the canonical PLM pair and reject explicit contradictions."""

    for name, configured, expected in (
        ("emb_model_ab", emb_model_ab, AB_EMBEDDING_MODEL),
        ("emb_model_ag", emb_model_ag, AG_EMBEDDING_MODEL),
    ):
        if configured is not None and configured != expected:
            raise ValueError(
                f"this suite embeds with {name}={expected!r}, got {configured!r}"
            )
    return AB_EMBEDDING_MODEL, AG_EMBEDDING_MODEL


def safe_torch_load(path: os.PathLike[str] | str) -> Any:
    """Load a trusted local torch artifact on CPU across torch versions."""

    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch < 2.0 has no weights_only argument.
        return torch.load(path, map_location="cpu")


def _atomic_torch_save(obj: Any, path: Path) -> None:
    """Write a torch artifact atomically using a temporary file beside it."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary_path = Path(temporary_name)
    try:
        torch.save(obj, temporary_path)
        os.replace(temporary_path, path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()


def _as_float_tensor(value: Any) -> Tensor:
    if isinstance(value, Tensor):
        return value.detach().cpu().float().contiguous()
    return torch.as_tensor(value, dtype=torch.float32).contiguous()


def _as_long_tensor(value: Any) -> Tensor:
    if isinstance(value, Tensor):
        return value.detach().cpu().long().contiguous()
    return torch.as_tensor(value, dtype=torch.long).contiguous()


def _as_bool_numpy(value: Any) -> np.ndarray:
    if isinstance(value, Tensor):
        return value.detach().cpu().numpy().astype(bool, copy=False)
    return np.asarray(value).astype(bool, copy=False)


def _canonical_path(path: os.PathLike[str] | str) -> Path:
    return Path(path).expanduser().resolve()


def read_asep_ids(id_list_path: os.PathLike[str] | str) -> List[str]:
    """Read and validate the canonical AsEP sample ordering."""

    path = _canonical_path(id_list_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open("r", encoding="utf-8") as handle:
        identifiers = [line.strip() for line in handle if line.strip()]
    if not identifiers:
        raise ValueError(f"no AsEP IDs found in {path}")
    if len(set(identifiers)) != len(identifiers):
        raise ValueError(f"duplicate AsEP IDs found in {path}")
    return identifiers


def _source_manifest_hash(
    identifiers: Sequence[str],
    id_list_path: Path,
    interim_graph_dir: Path,
    pdb_root: Path,
) -> str:
    """Hash source identities without reading gigabytes of tensor/PDB contents."""

    digest = hashlib.sha256()
    digest.update(id_list_path.read_bytes())
    for abdbid in identifiers:
        for kind, path in (
            ("graph", interim_graph_dir / f"{abdbid}.pt"),
            ("pdb", pdb_root / f"{abdbid}.pdb"),
        ):
            digest.update(kind.encode("ascii"))
            digest.update(abdbid.encode("utf-8"))
            if not path.is_file():
                digest.update(b"MISSING")
                continue
            stat = path.stat()
            digest.update(str(stat.st_size).encode("ascii"))
            digest.update(str(stat.st_mtime_ns).encode("ascii"))
    return digest.hexdigest()


def dataset_fingerprint(
    *,
    id_list_path: os.PathLike[str] | str,
    interim_graph_dir: os.PathLike[str] | str,
    pdb_root: os.PathLike[str] | str,
    emb_model_ab: Optional[str] = None,
    emb_model_ag: Optional[str] = None,
    normalize_plm: bool = False,
    strict_coords: bool = False,
) -> Tuple[str, Dict[str, Any]]:
    """Return the cache fingerprint and the canonical payload that produced it."""

    emb_model_ab, emb_model_ag = _resolve_embedding_models(
        emb_model_ab=emb_model_ab,
        emb_model_ag=emb_model_ag,
    )
    id_path = _canonical_path(id_list_path)
    graph_dir = _canonical_path(interim_graph_dir)
    pdb_dir = _canonical_path(pdb_root)
    if not graph_dir.is_dir():
        raise NotADirectoryError(graph_dir)
    if not pdb_dir.is_dir():
        raise NotADirectoryError(pdb_dir)
    identifiers = read_asep_ids(id_path)
    missing_graphs = [abdbid for abdbid in identifiers if not (graph_dir / f"{abdbid}.pt").is_file()]
    if missing_graphs:
        preview = ", ".join(missing_graphs[:5])
        raise FileNotFoundError(f"{len(missing_graphs)} interim graphs are missing from {graph_dir}: {preview}")

    payload: Dict[str, Any] = {
        "schema": CACHE_SCHEMA,
        "residue_selection": {
            "ab": "mapping.ab.seqres2cdr",
            "ag": "mapping.ag.seqres2surf",
        },
        "id_list_path": str(id_path),
        "interim_graph_dir": str(graph_dir),
        "pdb_root": str(pdb_dir),
        "emb_model_ab": emb_model_ab,
        "emb_model_ag": emb_model_ag,
        "normalize_plm": bool(normalize_plm),
        "strict_coords": bool(strict_coords),
        "source_manifest_hash": _source_manifest_hash(identifiers, id_path, graph_dir, pdb_dir),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest(), payload


def _maybe_zscore_tokens(x: Tensor, enabled: bool) -> Tensor:
    if not enabled or x.numel() == 0 or x.size(0) <= 1:
        return x
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True).clamp_min(1e-6)
    return (x - mean) / std


def _select_by_mask_or_validate(embedding: Any, mask: np.ndarray, name: str, abdbid: str) -> Tensor:
    x = _as_float_tensor(embedding)
    mask_tensor = torch.as_tensor(mask, dtype=torch.bool)
    if x.ndim != 2 or x.size(1) <= 0:
        raise ValueError(f"{abdbid}: {name} embedding must be rank 2 with positive width, got {tuple(x.shape)}")
    if x.size(0) == mask_tensor.numel():
        return x[mask_tensor]
    if x.size(0) == int(mask_tensor.sum().item()):
        return x
    raise ValueError(
        f"{abdbid}: cannot align {name} embedding length {x.size(0)} with "
        f"mask length {mask_tensor.numel()} / selected {int(mask_tensor.sum().item())}"
    )


def _load_base_features(
    interim: Mapping[str, Any],
    chain_key: str,
    embedding_model: str,
    flat_mask: np.ndarray,
    abdbid: str,
) -> Tensor:
    if (chain_key, embedding_model) not in (
        ("ab", AB_EMBEDDING_MODEL),
        ("ag", AG_EMBEDDING_MODEL),
    ):
        raise ValueError(f"{abdbid}: unsupported {chain_key} embedding model {embedding_model!r}")
    try:
        embedding = interim["embedding"][chain_key][embedding_model]
    except KeyError as error:
        available = sorted(interim.get("embedding", {}).get(chain_key, {}).keys())
        raise KeyError(
            f"{abdbid}: embedding {embedding_model!r} is unavailable for {chain_key}; available={available}"
        ) from error
    return _select_by_mask_or_validate(embedding, flat_mask, f"{chain_key}/{embedding_model}", abdbid)


def _residue_to_aa1(residue: Any) -> str:
    return AA3_TO_AA1.get(residue.get_resname().upper(), "X")


def _has_backbone(residue: Any) -> bool:
    return "N" in residue and "CA" in residue and "C" in residue


def _parse_pdb_chains(pdb_path: Path) -> Dict[str, List[Any]]:
    parser = PDBParser(QUIET=True)
    structure = parser.get_structure("complex", str(pdb_path))
    model = next(iter(structure), None)
    if model is None:
        return {}
    chains: Dict[str, List[Any]] = {}
    for chain in model:
        chains[str(chain.id)] = [
            residue
            for residue in chain
            if residue.id[0] == " " and _residue_to_aa1(residue) != "X"
        ]
    return chains


def _build_seqres_to_atom_mapping(seqres: str, atom_residues: Sequence[Any]) -> Dict[int, int]:
    sequence = str(seqres)
    atom_sequence = "".join(_residue_to_aa1(residue) for residue in atom_residues)
    if not sequence or not atom_sequence:
        return {}

    aligner = PairwiseAligner()
    aligner.mode = "global"
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -1.0
    alignment = aligner.align(sequence, atom_sequence)[0]

    mapping: Dict[int, int] = {}
    for (seq_start, seq_end), (atom_start, atom_end) in zip(alignment.aligned[0], alignment.aligned[1]):
        for offset in range(min(seq_end - seq_start, atom_end - atom_start)):
            mapping[int(seq_start + offset)] = int(atom_start + offset)
    return mapping


def _extract_chain_coords_by_mask(
    atom_residues: Sequence[Any],
    seqres: str,
    select_mask: np.ndarray,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    mapping = _build_seqres_to_atom_mapping(seqres, atom_residues)
    ca_list: List[np.ndarray] = []
    n_list: List[np.ndarray] = []
    c_list: List[np.ndarray] = []
    valid_list: List[bool] = []

    for seq_index, selected in enumerate(select_mask):
        if not selected:
            continue
        atom_index = mapping.get(seq_index)
        if atom_index is not None and atom_index < len(atom_residues) and _has_backbone(atom_residues[atom_index]):
            residue = atom_residues[atom_index]
            ca_list.append(np.asarray(residue["CA"].coord, dtype=np.float32))
            n_list.append(np.asarray(residue["N"].coord, dtype=np.float32))
            c_list.append(np.asarray(residue["C"].coord, dtype=np.float32))
            valid_list.append(True)
        else:
            ca_list.append(np.zeros(3, dtype=np.float32))
            n_list.append(np.zeros(3, dtype=np.float32))
            c_list.append(np.zeros(3, dtype=np.float32))
            valid_list.append(False)

    if not ca_list:
        empty = torch.empty(0, 3, dtype=torch.float32)
        return empty, empty.clone(), empty.clone(), torch.empty(0, dtype=torch.bool)
    return (
        torch.from_numpy(np.stack(ca_list)).float(),
        torch.from_numpy(np.stack(n_list)).float(),
        torch.from_numpy(np.stack(c_list)).float(),
        torch.as_tensor(valid_list, dtype=torch.bool),
    )


def _split_flat_mask_by_chains(
    seqres_dict: Mapping[str, str],
    flat_mask: np.ndarray,
) -> Dict[str, np.ndarray]:
    masks: Dict[str, np.ndarray] = {}
    offset = 0
    for chain_id, sequence in seqres_dict.items():
        length = len(sequence)
        masks[str(chain_id)] = np.asarray(flat_mask[offset : offset + length]).astype(bool, copy=False)
        offset += length
    if offset != len(flat_mask):
        raise ValueError(f"flat mask length {len(flat_mask)} != concatenated seqres length {offset}")
    return masks


def _extract_multichain_coords(
    pdb_chains: Mapping[str, Sequence[Any]],
    seqres_dict: Mapping[str, str],
    flat_select_mask: np.ndarray,
) -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    ca_all: List[Tensor] = []
    n_all: List[Tensor] = []
    c_all: List[Tensor] = []
    valid_all: List[Tensor] = []
    masks = _split_flat_mask_by_chains(seqres_dict, flat_select_mask)
    for chain_id, sequence in seqres_dict.items():
        ca, n, c, valid = _extract_chain_coords_by_mask(
            pdb_chains.get(str(chain_id), []),
            sequence,
            masks[str(chain_id)],
        )
        ca_all.append(ca)
        n_all.append(n)
        c_all.append(c)
        valid_all.append(valid)
    return (
        torch.cat(ca_all, dim=0),
        torch.cat(n_all, dim=0),
        torch.cat(c_all, dim=0),
        torch.cat(valid_all, dim=0),
    )


def _get_node_labels(interim: Mapping[str, Any], surface_mask: np.ndarray, ng: int, abdbid: str) -> Tensor:
    try:
        epitope_mapping = interim["mapping"]["ag"]["seqres2epitope"]
    except KeyError as error:
        raise KeyError(f"{abdbid}: missing mapping.ag.seqres2epitope labels") from error
    epitope_mask = _as_bool_numpy(epitope_mapping)
    if epitope_mask.size != surface_mask.size:
        raise ValueError(
            f"{abdbid}: epitope mask length {epitope_mask.size} != surface mask length {surface_mask.size}"
        )
    labels = torch.as_tensor(epitope_mask[surface_mask], dtype=torch.float32)
    if labels.numel() != ng:
        raise ValueError(f"{abdbid}: label length {labels.numel()} != antigen node count {ng}")
    return labels


def _get_intra_chain_edges(interim: Mapping[str, Any], chain_key: str, n_nodes: int, abdbid: str) -> Tensor:
    try:
        adjacency = interim["edges"][chain_key]
    except KeyError as error:
        raise KeyError(f"{abdbid}: missing intra-chain edge tensor for {chain_key!r}") from error

    if isinstance(adjacency, Tensor) and adjacency.layout == torch.sparse_coo:
        sparse = adjacency.coalesce()
        if tuple(sparse.size()) != (n_nodes, n_nodes):
            raise ValueError(
                f"{abdbid}: {chain_key} adjacency shape {tuple(sparse.size())} != {(n_nodes, n_nodes)}"
            )
        edge_index = sparse.indices()
    elif isinstance(adjacency, Tensor) and adjacency.ndim == 2 and adjacency.size(0) == 2:
        edge_index = adjacency
    else:
        raise TypeError(f"{abdbid}: unsupported {chain_key} edge representation {type(adjacency)!r}")

    edge_index = edge_index.detach().cpu().long().contiguous()
    if edge_index.ndim != 2 or edge_index.size(0) != 2:
        raise ValueError(f"{abdbid}: {chain_key} edge_index must have shape [2,E]")
    if edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= n_nodes):
        raise ValueError(f"{abdbid}: {chain_key} edge_index is outside [0,{n_nodes})")
    return edge_index


def load_interim_graph(abdbid: str, interim_graph_dir: os.PathLike[str] | str) -> Mapping[str, Any]:
    path = _canonical_path(interim_graph_dir) / f"{abdbid}.pt"
    if not path.is_file():
        raise FileNotFoundError(path)
    graph = safe_torch_load(path)
    if not isinstance(graph, Mapping):
        raise TypeError(f"{abdbid}: interim graph must be a mapping, got {type(graph)!r}")
    return graph


def make_pair_sample(
    *,
    abdbid: str,
    interim: Mapping[str, Any],
    pdb_root: os.PathLike[str] | str,
    emb_model_ab: Optional[str] = None,
    emb_model_ag: Optional[str] = None,
    normalize_plm: bool = False,
    strict_coords: bool = False,
) -> PairSample:
    """Build one validated pair sample from the canonical PLM embeddings.

    ``strict_coords`` requires the PDB file to exist.  Individual unresolved
    residues retain zero coordinates and a false coordinate mask, matching the
    source LF3DRoPE loader.
    """

    emb_model_ab, emb_model_ag = _resolve_embedding_models(
        emb_model_ab=emb_model_ab,
        emb_model_ag=emb_model_ag,
    )
    cdr_mask = _as_bool_numpy(interim["mapping"]["ab"]["seqres2cdr"])
    surface_mask = _as_bool_numpy(interim["mapping"]["ag"]["seqres2surf"])
    seqres_ab: Mapping[str, str] = interim["seqres"]["ab"]
    seqres_ag: Mapping[str, str] = interim["seqres"]["ag"]

    if cdr_mask.size != sum(len(sequence) for sequence in seqres_ab.values()):
        raise ValueError(f"{abdbid}: antibody sequence/CDR-mask length mismatch")
    if surface_mask.size != sum(len(sequence) for sequence in seqres_ag.values()):
        raise ValueError(f"{abdbid}: antigen sequence/surface-mask length mismatch")

    nb, ng = int(cdr_mask.sum()), int(surface_mask.sum())
    x_b = _load_base_features(interim, "ab", emb_model_ab, cdr_mask, abdbid)
    x_g = _load_base_features(interim, "ag", emb_model_ag, surface_mask, abdbid)
    x_b = _maybe_zscore_tokens(x_b, normalize_plm)
    x_g = _maybe_zscore_tokens(x_g, normalize_plm)

    y_g = _get_node_labels(interim, surface_mask, ng, abdbid)
    edge_index_ab = _get_intra_chain_edges(interim, "ab", nb, abdbid)
    edge_index_ag = _get_intra_chain_edges(interim, "ag", ng, abdbid)

    pdb_path = _canonical_path(pdb_root) / f"{abdbid}.pdb"
    if pdb_path.is_file():
        pdb_chains = _parse_pdb_chains(pdb_path)
        coords_ab = _extract_multichain_coords(pdb_chains, seqres_ab, cdr_mask)
        coords_ag = _extract_multichain_coords(pdb_chains, seqres_ag, surface_mask)
    else:
        if strict_coords:
            raise FileNotFoundError(pdb_path)
        coords_ab = (
            torch.zeros((nb, 3)),
            torch.zeros((nb, 3)),
            torch.zeros((nb, 3)),
            torch.zeros(nb, dtype=torch.bool),
        )
        coords_ag = (
            torch.zeros((ng, 3)),
            torch.zeros((ng, 3)),
            torch.zeros((ng, 3)),
            torch.zeros(ng, dtype=torch.bool),
        )

    sample = PairSample(
        x_b=x_b.float().contiguous(),
        x_g=x_g.float().contiguous(),
        y_g=y_g.float().contiguous(),
        coords_ca_ab=coords_ab[0].float().contiguous(),
        coords_n_ab=coords_ab[1].float().contiguous(),
        coords_c_ab=coords_ab[2].float().contiguous(),
        coord_mask_ab=coords_ab[3].bool().contiguous(),
        coords_ca_ag=coords_ag[0].float().contiguous(),
        coords_n_ag=coords_ag[1].float().contiguous(),
        coords_c_ag=coords_ag[2].float().contiguous(),
        coord_mask_ag=coords_ag[3].bool().contiguous(),
        mask_b=torch.ones(nb, dtype=torch.bool),
        mask_g=torch.ones(ng, dtype=torch.bool),
        edge_index_ab=edge_index_ab,
        edge_index_ag=edge_index_ag,
        abdbid=str(abdbid),
        ag_residue_indices=torch.from_numpy(np.flatnonzero(surface_mask)).long().contiguous(),
    )
    validate_pair_sample(sample)
    return sample


def validate_pair_sample(sample: PairSample) -> None:
    """Raise a descriptive error if one sample has inconsistent tensor shapes."""

    if not isinstance(sample, PairSample):
        raise TypeError(f"expected PairSample, got {type(sample)!r}")
    if sample.x_b.ndim != 2 or sample.x_g.ndim != 2:
        raise ValueError(f"{sample.abdbid}: x_b/x_g must be rank-2 tensors")
    nb, ng = sample.x_b.size(0), sample.x_g.size(0)
    if nb == 0 or ng == 0 or sample.x_b.size(1) <= 0 or sample.x_g.size(1) <= 0:
        raise ValueError(f"{sample.abdbid}: x_b/x_g require non-empty nodes and positive feature width")

    ab_vectors = (sample.coords_ca_ab, sample.coords_n_ab, sample.coords_c_ab)
    ag_vectors = (sample.coords_ca_ag, sample.coords_n_ag, sample.coords_c_ag)
    if any(tuple(tensor.shape) != (nb, 3) for tensor in ab_vectors):
        raise ValueError(f"{sample.abdbid}: antibody coordinate shape mismatch")
    if any(tuple(tensor.shape) != (ng, 3) for tensor in ag_vectors):
        raise ValueError(f"{sample.abdbid}: antigen coordinate shape mismatch")
    if tuple(sample.coord_mask_ab.shape) != (nb,) or tuple(sample.coord_mask_ag.shape) != (ng,):
        raise ValueError(f"{sample.abdbid}: coordinate-mask shape mismatch")
    if tuple(sample.mask_b.shape) != (nb,) or tuple(sample.mask_g.shape) != (ng,):
        raise ValueError(f"{sample.abdbid}: token-mask shape mismatch")
    if tuple(sample.y_g.shape) != (ng,):
        raise ValueError(f"{sample.abdbid}: label shape mismatch")
    if sample.ag_residue_indices.dtype != torch.long or tuple(sample.ag_residue_indices.shape) != (ng,):
        raise ValueError(f"{sample.abdbid}: ag_residue_indices must be long [ng]")
    if torch.any(sample.ag_residue_indices < 0) or torch.any(
        sample.ag_residue_indices[1:] <= sample.ag_residue_indices[:-1]
    ):
        raise ValueError(f"{sample.abdbid}: ag_residue_indices must be nonnegative and strictly increasing")
    if not torch.isfinite(sample.x_b).all() or not torch.isfinite(sample.x_g).all():
        raise ValueError(f"{sample.abdbid}: non-finite residue features")
    for tensor in (*ab_vectors, *ag_vectors):
        if not torch.isfinite(tensor).all():
            raise ValueError(f"{sample.abdbid}: non-finite coordinates")
    if not torch.all((sample.y_g == 0) | (sample.y_g == 1)):
        raise ValueError(f"{sample.abdbid}: labels must be binary")

    for name, edge_index, node_count in (
        ("edge_index_ab", sample.edge_index_ab, nb),
        ("edge_index_ag", sample.edge_index_ag, ng),
    ):
        if edge_index.dtype != torch.long or edge_index.ndim != 2 or edge_index.size(0) != 2:
            raise ValueError(f"{sample.abdbid}: {name} must be long [2,E]")
        if edge_index.numel() and (int(edge_index.min()) < 0 or int(edge_index.max()) >= node_count):
            raise ValueError(f"{sample.abdbid}: {name} contains an invalid node index")


def summarize_data_list(data_list: Sequence[PairSample]) -> Dict[str, Any]:
    """Validate a data list and return JSON-serializable aggregate metadata."""

    if not data_list:
        raise ValueError("data_list is empty")
    seen: set[str] = set()
    input_ab_dims: set[int] = set()
    input_ag_dims: set[int] = set()
    total_ab = total_ag = valid_ab = valid_ag = positives = 0
    edges_ab = edges_ag = 0
    samples_missing_ab = samples_missing_ag = samples_missing_any = 0
    sample_digest = hashlib.sha256()

    for sample in data_list:
        validate_pair_sample(sample)
        sample_digest.update(sample.abdbid.encode() + b"\0")
        for field in fields(sample):
            value = getattr(sample, field.name)
            if isinstance(value, Tensor):
                sample_digest.update(f"{field.name}:{value.dtype}:{tuple(value.shape)}".encode() + b"\0")
                sample_digest.update(value.detach().cpu().contiguous().numpy().tobytes())
        if sample.abdbid in seen:
            raise ValueError(f"duplicate cached sample ID {sample.abdbid}")
        seen.add(sample.abdbid)
        input_ab_dims.add(int(sample.x_b.size(1)))
        input_ag_dims.add(int(sample.x_g.size(1)))
        total_ab += int(sample.x_b.size(0))
        total_ag += int(sample.x_g.size(0))
        valid_ab += int(sample.coord_mask_ab.sum().item())
        valid_ag += int(sample.coord_mask_ag.sum().item())
        missing_ab = not bool(sample.coord_mask_ab.all())
        missing_ag = not bool(sample.coord_mask_ag.all())
        samples_missing_ab += int(missing_ab)
        samples_missing_ag += int(missing_ag)
        samples_missing_any += int(missing_ab or missing_ag)
        positives += int(sample.y_g.sum().item())
        edges_ab += int(sample.edge_index_ab.size(1))
        edges_ag += int(sample.edge_index_ag.size(1))

    if len(input_ab_dims) != 1 or len(input_ag_dims) != 1:
        raise ValueError(f"inconsistent input dimensions: antibody={input_ab_dims}, antigen={input_ag_dims}")

    return {
        "num_samples": len(data_list),
        "samples_sha256": sample_digest.hexdigest(),
        "input_ab_dim": next(iter(input_ab_dims)),
        "input_ag_dim": next(iter(input_ag_dims)),
        "total_ab_tokens": total_ab,
        "total_ag_tokens": total_ag,
        "positive_ag_tokens": positives,
        "valid_ab_coords": valid_ab,
        "valid_ag_coords": valid_ag,
        "samples_missing_ab_coords": samples_missing_ab,
        "samples_missing_ag_coords": samples_missing_ag,
        "samples_missing_any_coords": samples_missing_any,
        "ab_coord_coverage": valid_ab / max(total_ab, 1),
        "ag_coord_coverage": valid_ag / max(total_ag, 1),
        "total_ab_edges": edges_ab,
        "total_ag_edges": edges_ag,
    }


def build_pair_samples(
    *,
    id_list_path: os.PathLike[str] | str,
    interim_graph_dir: os.PathLike[str] | str,
    pdb_root: os.PathLike[str] | str,
    emb_model_ab: Optional[str] = None,
    emb_model_ag: Optional[str] = None,
    normalize_plm: bool = False,
    strict_coords: bool = False,
    verbose: bool = True,
) -> List[PairSample]:
    """Build all samples in the canonical ID-list order."""

    emb_model_ab, emb_model_ag = _resolve_embedding_models(
        emb_model_ab=emb_model_ab,
        emb_model_ag=emb_model_ag,
    )
    identifiers = read_asep_ids(id_list_path)
    graph_dir = _canonical_path(interim_graph_dir)
    pdb_dir = _canonical_path(pdb_root)
    iterator: Any = identifiers
    if verbose and tqdm is not None:
        iterator = tqdm(identifiers, desc="Building AsEP SE(3) baseline data")

    data_list: List[PairSample] = []
    for abdbid in iterator:
        data_list.append(
            make_pair_sample(
                abdbid=abdbid,
                interim=load_interim_graph(abdbid, graph_dir),
                pdb_root=pdb_dir,
                emb_model_ab=emb_model_ab,
                emb_model_ag=emb_model_ag,
                normalize_plm=normalize_plm,
                strict_coords=strict_coords,
            )
        )
    summarize_data_list(data_list)
    return data_list


def load_split_indices(
    split_path: os.PathLike[str] | str,
    split_method: str,
    *,
    num_samples: Optional[int] = None,
) -> Dict[str, Tensor]:
    """Load and validate one official AsEP split independently of the cache."""

    path = _canonical_path(split_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    method = SPLIT_ALIASES.get(str(split_method).lower())
    if method is None:
        raise ValueError(f"split_method must be one of {sorted(SPLIT_ALIASES)}, got {split_method!r}")
    split_object = safe_torch_load(path)
    if method not in split_object:
        raise KeyError(f"{path} does not contain split method {method!r}")
    raw_split = split_object[method]
    required = ("train", "val", "test")
    if any(name not in raw_split for name in required):
        raise KeyError(f"{path}:{method} must contain train, val, and test")

    split = {name: _as_long_tensor(raw_split[name]).view(-1) for name in required}
    for name, indices in split.items():
        if indices.numel() == 0:
            raise ValueError(f"{path}:{method}:{name} partition must not be empty")
        if torch.unique(indices).numel() != indices.numel():
            raise ValueError(f"{path}:{method}:{name} contains duplicate indices")
        if indices.numel() and int(indices.min()) < 0:
            raise ValueError(f"{path}:{method}:{name} contains a negative index")
        if num_samples is not None and indices.numel() and int(indices.max()) >= num_samples:
            raise ValueError(f"{path}:{method}:{name} index exceeds data-list size {num_samples}")

    sets = {name: set(indices.tolist()) for name, indices in split.items()}
    if sets["train"] & sets["val"] or sets["train"] & sets["test"] or sets["val"] & sets["test"]:
        raise ValueError(f"{path}:{method} split partitions overlap")
    if num_samples is not None:
        union = sets["train"] | sets["val"] | sets["test"]
        if union != set(range(num_samples)):
            raise ValueError(
                f"{path}:{method} covers {len(union)} indices but data_list contains {num_samples} samples"
            )
    return split


def _required_config_path(config: Mapping[str, Any], key: str) -> Path:
    value = config.get(key)
    if value is None or str(value).strip() == "":
        raise KeyError(f"dataset config requires explicit {key!r}")
    return _canonical_path(value)


def load_or_build_dataset(config: Mapping[str, Any]) -> Tuple[List[PairSample], Dict[str, Tensor], Dict[str, Any]]:
    """Load/build the PLM features, then independently load the split.

    Required path keys are ``id_list_path``, ``interim_graph_dir``, ``pdb_root``,
    and ``split_path``.  The launcher supplies any optional ``cache_path``; this
    loader never chooses a default cache path.  Explicit embedding settings must
    agree with the canonical pair, in every supported spelling.
    """

    emb_model_ab, emb_model_ag = _resolve_embedding_models()
    ab_config = config.get("ab") if isinstance(config.get("ab"), Mapping) else {}
    ag_config = config.get("ag") if isinstance(config.get("ag"), Mapping) else {}
    for name, source, key, expected in (
        ("ab_embedding_model", config, "ab_embedding_model", emb_model_ab),
        ("emb_model_ab", config, "emb_model_ab", emb_model_ab),
        ("ab.embedding_model", ab_config, "embedding_model", emb_model_ab),
        ("ag_embedding_model", config, "ag_embedding_model", emb_model_ag),
        ("emb_model_ag", config, "emb_model_ag", emb_model_ag),
        ("ag.embedding_model", ag_config, "embedding_model", emb_model_ag),
    ):
        if key in source and source[key] != expected:
            raise ValueError(
                f"this suite embeds with dataset.{name}={expected!r}, got {source[key]!r}"
            )

    id_list_path = _required_config_path(config, "id_list_path")
    interim_graph_dir = _required_config_path(config, "interim_graph_dir")
    pdb_root = _required_config_path(config, "pdb_root")
    split_path = _required_config_path(config, "split_path")
    split_method = str(config.get("split_method", "epitope_ratio"))
    normalize_plm = bool(config.get("normalize_plm", False))
    strict_coords = bool(config.get("strict_coords", False))
    verbose = bool(config.get("verbose", True))
    rebuild_cache = bool(config.get("rebuild_cache", False))

    fingerprint, fingerprint_payload = dataset_fingerprint(
        id_list_path=id_list_path,
        interim_graph_dir=interim_graph_dir,
        pdb_root=pdb_root,
        emb_model_ab=emb_model_ab,
        emb_model_ag=emb_model_ag,
        normalize_plm=normalize_plm,
        strict_coords=strict_coords,
    )

    cache_value = config.get("cache_path")
    cache_path = _canonical_path(cache_value) if cache_value else None
    loaded_from_cache = False
    if cache_path is not None and cache_path.is_file() and not rebuild_cache:
        cached = torch.load(cache_path, map_location="cpu", weights_only=True)
        if not isinstance(cached, Mapping):
            raise TypeError(f"cache {cache_path} must contain a mapping")
        actual_schema = cached.get("schema")
        actual_fingerprint = cached.get("fingerprint")
        if actual_schema != CACHE_SCHEMA or actual_fingerprint != fingerprint:
            raise CacheFingerprintError(
                f"cache fingerprint mismatch for {cache_path}; "
                f"expected schema={CACHE_SCHEMA!r}, fingerprint={fingerprint}, "
                f"found schema={actual_schema!r}, fingerprint={actual_fingerprint}. "
                "Use rebuild_cache=true to replace it."
            )
        records = cached.get("data_list")
        if not isinstance(records, list) or not all(isinstance(record, dict) for record in records):
            raise TypeError(f"cache {cache_path} must contain a list of tensor records")
        data_list = [PairSample(**record) for record in records]
        loaded_from_cache = True
    else:
        data_list = build_pair_samples(
            id_list_path=id_list_path,
            interim_graph_dir=interim_graph_dir,
            pdb_root=pdb_root,
            emb_model_ab=emb_model_ab,
            emb_model_ag=emb_model_ag,
            normalize_plm=normalize_plm,
            strict_coords=strict_coords,
            verbose=verbose,
        )
        if cache_path is not None:
            _atomic_torch_save(
                {
                    "schema": CACHE_SCHEMA,
                    "fingerprint": fingerprint,
                    "fingerprint_payload": fingerprint_payload,
                    "data_list": [
                        {field.name: getattr(sample, field.name) for field in fields(sample)}
                        for sample in data_list
                    ],
                },
                cache_path,
            )

    summary = summarize_data_list(data_list)
    for chain_key in ("ab", "ag"):
        if summary[f"input_{chain_key}_dim"] <= 0:
            raise ValueError(f"{chain_key} PLM feature width must be positive")
    identifiers = read_asep_ids(id_list_path)
    cached_ids = [sample.abdbid for sample in data_list]
    if cached_ids != identifiers:
        raise ValueError("data_list order does not exactly match id_list_path")

    split_idx = load_split_indices(split_path, split_method, num_samples=len(data_list))
    metadata: Dict[str, Any] = {
        "format": CACHE_SCHEMA,
        "fingerprint": fingerprint,
        "fingerprint_payload": fingerprint_payload,
        "loaded_from_cache": loaded_from_cache,
        "cache_path": str(cache_path) if cache_path is not None else None,
        "split_path": str(split_path),
        "split_method": SPLIT_ALIASES[str(split_method).lower()],
        "split_sizes": {name: int(indices.numel()) for name, indices in split_idx.items()},
        **summary,
    }
    return data_list, split_idx, metadata
