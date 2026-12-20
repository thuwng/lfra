"""Train and evaluate the isolated SE(3) geometric baseline suite."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import importlib
import json
import math
import os
import random
import time
from pathlib import Path
from pprint import pformat
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from sklearn.metrics import (
    average_precision_score,
    matthews_corrcoef,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch import Tensor
from torch.optim import lr_scheduler
from tqdm import tqdm

from ..runtime import resolve_config


METHODS = (
    "LFRA",
    "NoGeometry",
    "Geformer",
    "SpaceFormer",
    "DIstanceRBF",
    "LFGB",
    "IPA",
    "GVP",
    "RoFormer",
    "DeepInteract",
)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_config(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        raw = handle.read()
    # Generated JSON is valid YAML, but PyYAML treats JSON's 1e-05 as a
    # string.  Preserve JSON numeric types before falling back to YAML.
    try:
        config = json.loads(raw)
    except json.JSONDecodeError:
        config = yaml.safe_load(raw)
    if not isinstance(config, dict):
        raise ValueError(f"configuration must be a mapping: {path}")
    return resolve_config(config)


def parse_override_value(raw: str) -> Any:
    return yaml.safe_load(raw)


def apply_overrides(config: Dict[str, Any], overrides: Sequence[str]) -> Dict[str, Any]:
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got {item!r}")
        key, raw = item.split("=", 1)
        cursor = config
        parts = key.split(".")
        for part in parts[:-1]:
            child = cursor.setdefault(part, {})
            if not isinstance(child, dict):
                raise ValueError(f"cannot assign nested override below {part!r}")
            cursor = child
        cursor[parts[-1]] = parse_override_value(raw)
    return config


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(value) else None
    if isinstance(value, np.integer):
        return value.item()
    if isinstance(value, Tensor):
        return to_jsonable(value.detach().cpu().tolist())
    if isinstance(value, Path):
        return str(value)
    return value


def experiment_config_fingerprint(config: Dict[str, Any]) -> str:
    """Hash the resolved scientific protocol, excluding only placement paths."""

    payload = json.loads(json.dumps(to_jsonable(config), sort_keys=True))
    payload.pop("gpu", None)
    payload.pop("output_dir", None)
    encoded = json.dumps(
        payload, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def implementation_fingerprint(method: str) -> Tuple[str, List[str]]:
    """Hash the source files that define this benchmark implementation."""

    baseline_root = Path(__file__).resolve().parents[1]
    relative_paths = sorted(
        path.relative_to(baseline_root).as_posix()
        for path in baseline_root.rglob("*.py")
        if "validation" not in path.relative_to(baseline_root).parts
    )
    digest = hashlib.sha256()
    for relative_path in relative_paths:
        path = baseline_root / relative_path
        digest.update(relative_path.encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest(), relative_paths


@contextlib.contextmanager
def resource_lock(path: Path) -> Iterator[None]:
    directory = path.resolve().parent / ".locks"
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(str(path.resolve()).encode()).hexdigest()
    with (directory / f"{key}.lock").open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another process is using: {path}") from error
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def atomic_write_json(path: Path, value: Any) -> None:
    """Publish JSON only after a complete, flushed temporary write."""

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            json.dump(to_jsonable(value), handle, indent=2, sort_keys=True, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_torch_save(path: Path, value: Any) -> None:
    """Publish a torch artifact atomically within its destination directory."""

    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save(value, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def binary_metrics(
    probabilities: np.ndarray,
    labels: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    labels = labels.astype(np.int64)
    probabilities = probabilities.astype(np.float64)
    if labels.size == 0:
        raise ValueError("cannot compute metrics for an empty target")
    output: Dict[str, float] = {}
    if 0 < labels.sum() < labels.size:
        output["auprc"] = float(average_precision_score(labels, probabilities))
        output["auroc"] = float(roc_auc_score(labels, probabilities))
    else:
        output["auprc"] = float("nan")
        output["auroc"] = float("nan")

    predictions = (probabilities >= threshold).astype(np.int64)
    output["mcc"] = (
        float(matthews_corrcoef(labels, predictions))
        if len(np.unique(labels)) > 1
        else 0.0
    )
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    output.update(
        {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "threshold": float(threshold),
            "tp": int(((predictions == 1) & (labels == 1)).sum()),
            "tn": int(((predictions == 0) & (labels == 0)).sum()),
            "fp": int(((predictions == 1) & (labels == 0)).sum()),
            "fn": int(((predictions == 0) & (labels == 1)).sum()),
        }
    )
    return output


def _mcc_from_counts(tp: int, tn: int, fp: int, fn: int) -> float:
    denominator = (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)
    if denominator <= 0:
        return 0.0
    return (tp * tn - fp * fn) / math.sqrt(float(denominator))


def find_best_mcc_threshold(
    probabilities: np.ndarray, labels: np.ndarray
) -> Tuple[float, float]:
    """Find the exact validation MCC optimum over all unique predictions."""

    probabilities = np.asarray(probabilities, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    if probabilities.shape != labels.shape or probabilities.size == 0:
        raise ValueError("probabilities and labels must be non-empty matching vectors")
    if labels.sum() == 0 or labels.sum() == labels.size:
        return 0.5, 0.0

    order = np.argsort(-probabilities, kind="stable")
    sorted_prob = probabilities[order]
    sorted_labels = labels[order]
    tp = fp = 0
    fn = int(sorted_labels.sum())
    tn = int(sorted_labels.size - fn)
    best_threshold = float(np.nextafter(sorted_prob[0], np.inf))
    best_mcc = 0.0
    index = 0
    while index < sorted_prob.size:
        end = index + 1
        while end < sorted_prob.size and sorted_prob[end] == sorted_prob[index]:
            end += 1
        positives = int(sorted_labels[index:end].sum())
        negatives = int(end - index - positives)
        tp += positives
        fn -= positives
        fp += negatives
        tn -= negatives
        score = _mcc_from_counts(tp, tn, fp, fn)
        threshold = float(sorted_prob[index])
        if score > best_mcc + 1.0e-15:
            best_mcc = score
            best_threshold = threshold
        index = end
    return best_threshold, float(best_mcc)


def format_metrics(prefix: str, loss: float, metrics: Dict[str, float]) -> str:
    return (
        f"{prefix} loss={loss:.4f} "
        f"AUPRC={metrics['auprc']:.4f} AUROC={metrics['auroc']:.4f} "
        f"MCC={metrics['mcc']:.4f} P={metrics['precision']:.4f} "
        f"R={metrics['recall']:.4f} F1={metrics['f1']:.4f} "
        f"thr={metrics['threshold']:.6f}"
    )


class SampleLoader(Iterable[Any]):
    """Minimal batch-size-one loader that keeps variable protein sizes intact."""

    def __init__(self, samples: Sequence[Any], shuffle: bool) -> None:
        self.samples = list(samples)
        self.shuffle = bool(shuffle)

    def __len__(self) -> int:
        return len(self.samples)

    def __iter__(self) -> Iterator[Any]:
        if self.shuffle:
            indices = torch.randperm(len(self.samples)).tolist()
        else:
            indices = range(len(self.samples))
        for index in indices:
            yield self.samples[index]


def prepare_sample(sample: Any, device: torch.device) -> Dict[str, Tensor]:
    output = {
        "x_b": sample.x_b.unsqueeze(0).to(device),
        "x_g": sample.x_g.unsqueeze(0).to(device),
        "y_g": sample.y_g.unsqueeze(0).float().to(device),
        "coords_ab": sample.coords_ca_ab.unsqueeze(0).to(device),
        "coords_ag": sample.coords_ca_ag.unsqueeze(0).to(device),
        "coords_n_ab": sample.coords_n_ab.unsqueeze(0).to(device),
        "coords_c_ab": sample.coords_c_ab.unsqueeze(0).to(device),
        "coords_n_ag": sample.coords_n_ag.unsqueeze(0).to(device),
        "coords_c_ag": sample.coords_c_ag.unsqueeze(0).to(device),
        "mask_b": sample.mask_b.unsqueeze(0).bool().to(device),
        "mask_g": sample.mask_g.unsqueeze(0).bool().to(device),
        "coord_mask_ab": sample.coord_mask_ab.unsqueeze(0).bool().to(device),
        "coord_mask_ag": sample.coord_mask_ag.unsqueeze(0).bool().to(device),
        "edge_index_ab": sample.edge_index_ab.long().to(device),
        "edge_index_ag": sample.edge_index_ag.long().to(device),
    }
    if sample.structure_ab is not None:
        from ..DeepInteract.data import batch_context
        output["structure_ab"] = batch_context([sample.structure_ab], device=device)
        output["structure_ag"] = batch_context([sample.structure_ag], device=device)
    return output


def adaptive_pos_weight(
    target: Tensor, mask: Tensor, beta: float = 1.0, cap: float = 200.0
) -> Tensor:
    """pos_weight tinh RIENG cho tung phuc hop, thay vi mot hang so toan cuc."""
    valid = mask.to(target.dtype)
    n_pos = (target * valid).sum()
    n_neg = valid.sum() - n_pos
    ratio = n_neg / n_pos.clamp_min(1.0)
    if beta != 1.0:
        ratio = ratio.clamp_min(1.0).pow(beta)
    return ratio.clamp(max=cap)


def masked_bce_loss(
    logits: Tensor, target: Tensor, mask: Tensor, pos_weight: Tensor
) -> Tensor:
    loss = F.binary_cross_entropy_with_logits(
        logits, target, pos_weight=pos_weight, reduction="none"
    )
    loss = loss * mask.to(loss.dtype)
    return loss.sum() / mask.sum().clamp_min(1).to(loss.dtype)


def masked_dice_loss(
    logits: Tensor, target: Tensor, mask: Tensor, smooth: float = 1.0
) -> Tensor:
    valid = mask.to(logits.dtype)
    probability = torch.sigmoid(logits) * valid
    target = target * valid
    intersection = (probability * target).sum()
    return 1.0 - (2.0 * intersection + smooth) / (
        probability.sum() + target.sum() + smooth
    )


def masked_focal_loss(
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
    alpha: float,
    gamma: float,
) -> Tensor:
    probability = torch.sigmoid(logits)
    cross_entropy = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    )
    p_t = probability * target + (1.0 - probability) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    loss = alpha_t * (1.0 - p_t).pow(gamma) * cross_entropy
    loss = loss * mask.to(loss.dtype)
    return loss.sum() / mask.sum().clamp_min(1).to(loss.dtype)


def masked_count_loss(
    logits: Tensor, target: Tensor, mask: Tensor
) -> Tensor:
    """Khop so luong epitope du doan voi so luong that, tren tung phuc hop.

    EpiFormer goi day la 'per-graph count regularization' va trong ablation cua ho
    (Bang 10) no la thanh phan cho muc tang lon nhat: F1 .329 -> .461.

    Hai khac biet co y so voi cong thuc ||y_hat - y||_1 cua ho:

    1) Dung |sum(p) - sum(y)| chu khong phai sum|p_i - y_i|. Dang per-residue cua ho
       dap viec DU DOAN THUA, vi am ap dao duong ~12:1 nen ap luc rong la keo xuong.
       Dung cho WALLE (recall .926, precision .114). LFRA thi NGUOC LAI: tren group no
       du doan 1420 duong trong khi su that la 2867, tuc chi mot nua. Dang dem la
       HAI CHIEU o muc phuc hop nen se day len, dung huong LFRA can.

    2) Chia cho so luong that. LFRA chay batch size 1 va kich thuoc khang nguyen bien
       thien 20..1500 residue, nen sai so dem tho se bi cac khang nguyen lon lan at
       gradient. Chia cho sum(y) bien no thanh sai so dem TUONG DOI, khong thu nguyen.
    """
    valid = mask.to(logits.dtype)
    probability = torch.sigmoid(logits) * valid
    target = target * valid
    true_count = target.sum()
    diff = (probability.sum() - true_count).abs()
    return diff / true_count.clamp_min(1.0)


def compute_loss(
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
    pos_weight: Tensor,
    hparams: Dict[str, Any],
) -> Tensor:
    if str(hparams.get("pos_weight_mode", "global")).lower() == "adaptive":
        pos_weight = adaptive_pos_weight(
            target,
            mask,
            beta=float(hparams.get("pos_weight_beta", 1.0)),
            cap=float(hparams.get("pos_weight_cap", 200.0)),
        )
    loss = float(hparams.get("bce_weight", 1.0)) * masked_bce_loss(
        logits, target, mask, pos_weight
    )
    dice_weight = float(hparams.get("dice_weight", 0.0) or 0.0)
    if dice_weight:
        loss = loss + dice_weight * masked_dice_loss(
            logits,
            target,
            mask,
            smooth=float(hparams.get("dice_smooth", 1.0)),
        )
    count_weight = float(hparams.get("count_weight", 0.0) or 0.0)
    if count_weight:
        loss = loss + count_weight * masked_count_loss(logits, target, mask)
    focal_weight = float(hparams.get("focal_weight", 0.0) or 0.0)
    if focal_weight:
        loss = loss + focal_weight * masked_focal_loss(
            logits,
            target,
            mask,
            alpha=float(hparams.get("focal_alpha", 0.25)),
            gamma=float(hparams.get("focal_gamma", 2.0)),
        )
    return loss


def run_epoch(
    model: torch.nn.Module,
    loader: SampleLoader,
    device: torch.device,
    pos_weight: Tensor,
    hparams: Dict[str, Any],
    optimizer: Optional[torch.optim.Optimizer] = None,
    grad_clip: float = 1.0,
    description: str = "train",
) -> Tuple[float, Dict[str, float], np.ndarray, np.ndarray, float]:
    is_training = optimizer is not None
    model.train(is_training)
    losses: List[float] = []
    probabilities: List[Tensor] = []
    labels: List[Tensor] = []
    start = time.perf_counter()
    iterator = tqdm(
        loader,
        desc=description,
        leave=False,
        disable=not bool(hparams.get("progress", False)),
    )
    for sample in iterator:
        batch = prepare_sample(sample, device)
        if is_training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_training):
            logits = model(**{key: value for key, value in batch.items() if key != "y_g"})
            loss = compute_loss(
                logits, batch["y_g"], batch["mask_g"], pos_weight, hparams
            )
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"non-finite {description} loss for {sample.abdbid}: {loss.item()}"
                )
            if is_training:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
        losses.append(float(loss.detach().item()))
        valid = batch["mask_g"].bool()
        probabilities.append(torch.sigmoid(logits.detach())[valid].cpu())
        labels.append(batch["y_g"][valid].detach().cpu())

    elapsed = time.perf_counter() - start
    probability_array = torch.cat(probabilities).numpy()
    label_array = torch.cat(labels).numpy()
    metrics = binary_metrics(probability_array, label_array)
    mean_loss = float(np.mean(losses)) if losses else float("nan")
    return mean_loss, metrics, probability_array, label_array, elapsed


def make_loaders(
    data_list: Sequence[Any],
    split_indices: Dict[str, Tensor],
    debug_limit: int = 0,
) -> Tuple[List[Any], List[Any], List[Any], SampleLoader, SampleLoader, SampleLoader]:
    indices = {
        name: split_indices[name].tolist() for name in ("train", "val", "test")
    }
    if debug_limit > 0:
        for name in indices:
            indices[name] = indices[name][:debug_limit]
    samples = {
        name: [data_list[int(index)] for index in indices[name]]
        for name in ("train", "val", "test")
    }
    return (
        samples["train"],
        samples["val"],
        samples["test"],
        SampleLoader(samples["train"], shuffle=True),
        SampleLoader(samples["val"], shuffle=False),
        SampleLoader(samples["test"], shuffle=False),
    )


def build_model(
    method: str,
    input_ab_dim: int,
    input_ag_dim: int,
    hparams: Dict[str, Any],
    device: torch.device,
) -> torch.nn.Module:
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; expected one of {METHODS}")
    package = __package__.rsplit(".", 1)[0]
    model_class = importlib.import_module(f"{package}.{method}.model").Model
    model = model_class(
        input_ab_dim=input_ab_dim,
        input_ag_dim=input_ag_dim,
        d_model=int(hparams.get("d_model", 256)),
        n_heads=int(hparams.get("n_heads", 8)),
        dim_ff=int(hparams.get("dim_ff", 512)),
        dropout=float(hparams.get("dropout", 0.1)),
        n_layers_ab=int(hparams.get("n_layers_ab", 1)),
        n_layers_ag=int(hparams.get("n_layers_ag", 1)),
        n_layers_cross=int(hparams.get("n_layers_cross", 2)),
        geometry_config=dict(hparams.get("geometry", {}) or {}),
    ).to(device)
    return model


def _validate_experiment_config(config: Dict[str, Any]) -> None:
    method = str(config.get("method"))
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if int(config.get("gpu", 0)) < 0:
        raise ValueError("gpu must be a nonnegative visible CUDA device index")
    if not config.get("output_dir"):
        raise ValueError("output_dir must be a nonempty path")
    if config.get("monitor", "auprc") != "auprc":
        raise ValueError("checkpoints and early stopping must monitor validation AUPRC")
    dataset = config.get("dataset", {})
    hparams = config.get("hparams", {})
    if not isinstance(dataset, dict) or not isinstance(hparams, dict):
        raise ValueError("dataset and hparams must be mappings")
    for key, forbidden in (("bits", "the two-bit feature selector"),
                           ("include_aux_features", "auxiliary one-hot features"),
                           ("aux_feature_mode", "auxiliary one-hot features")):
        if key in config or key in dataset:
            raise ValueError(
                f"{key} configured {forbidden}, which this suite no longer has; "
                "inputs are the PLM embeddings alone"
            )
    removed = {"use_cdr_type", "use_global_context", "use_pair_mil", "mil_weight",
               "use_cross_attention", "augmentation", "coord_jitter_std", "coord_jitter_prob"}
    invalid = sorted(removed.intersection(hparams))
    if invalid:
        raise ValueError(f"removed framework options: {invalid}")
    # Encoder depth is a real experimental axis, but the two chain encoders must stay
    # symmetric and the cross-attention depth stays fixed, so that a depth change is the
    # only architectural difference between two compared runs.
    layers_ab = int(hparams.get("n_layers_ab", 1))
    layers_ag = int(hparams.get("n_layers_ag", 1))
    if layers_ab < 0 or layers_ag < 0:
        raise ValueError("hparams.n_layers_ab and hparams.n_layers_ag must be nonnegative; "
                         "0 removes that chain's self-attention encoder entirely")
    if layers_ab != layers_ag:
        raise ValueError("the antibody and antigen encoders must stay symmetric: "
                         f"n_layers_ab={layers_ab} != n_layers_ag={layers_ag}")
    if int(hparams.get("n_layers_cross", 2)) != 2:
        raise ValueError("the shared framework fixes hparams.n_layers_cross=2")
    if int(hparams.get("max_epochs", 100)) < 1:
        raise ValueError("hparams.max_epochs must be positive")
    scheduler = config.get("callbacks", {}).get("lr_scheduler", {})
    if scheduler.get("name") == "ReduceLROnPlateau" and scheduler.get("kwargs", {}).get("mode", "max") != "max":
        raise ValueError("validation AUPRC scheduling requires mode=max")


def train_model(
    config: Dict[str, Any],
    *,
    eval_only: bool = False,
    build_cache_only: bool = False,
) -> None:
    config = resolve_config(config)
    _validate_experiment_config(config)
    print("Config:\n" + pformat(config), flush=True)
    dataset_config = dict(config["dataset"])
    cache_paths = [Path(dataset_config["cache_path"])]
    if config["method"] == "DeepInteract":
        cache_paths.append(Path(dataset_config["deepinteract_context_cache"]))
    from .data import load_or_build_dataset
    with contextlib.ExitStack() as locks:
        for cache in sorted(set(cache_paths)):
            locks.enter_context(resource_lock(cache))
        data_list, split_indices, metadata = load_or_build_dataset(dataset_config)
        if config["method"] == "DeepInteract":
            from ..DeepInteract.data import attach_structure
            metadata["structure"] = attach_structure(data_list, dataset_config)
    if build_cache_only:
        print(f"Cache ready: samples={len(data_list)} metadata={pformat(metadata)}", flush=True)
        return

    seed = int(config.get("seed", 42))
    set_seed(seed)
    if config.get("num_threads"):
        torch.set_num_threads(int(config["num_threads"]))
    use_cuda = bool(config.get("try_gpu", True)) and torch.cuda.is_available()
    gpu = int(config.get("gpu", 0))
    device = torch.device(f"cuda:{gpu}" if use_cuda else "cpu")
    print(f"Using device: {device}", flush=True)
    hparams = config["hparams"]
    if config["method"] == "DeepInteract":
        capacity = int(hparams.get("geometry", {}).get("deepinteract_node_count_limit", 2304))
        required = metadata["structure"]["minimum_node_embedding_capacity"]
        if capacity < required:
            raise ValueError(f"DeepInteract node embedding capacity {capacity} is below required {required}")
    debug_limit = int(config.get("debug_limit", 0) or 0)
    (
        train_samples,
        val_samples,
        test_samples,
        train_loader,
        val_loader,
        test_loader,
    ) = make_loaders(data_list, split_indices, debug_limit)
    print(
        f"Dataset total={len(data_list)} train={len(train_samples)} "
        f"val={len(val_samples)} test={len(test_samples)}",
        flush=True,
    )
    print("Dataset metadata:\n" + pformat(metadata), flush=True)

    positives = int(sum(sample.y_g.sum().item() for sample in train_samples))
    total = int(sum(sample.y_g.numel() for sample in train_samples))
    negatives = total - positives
    automatic_weight = negatives / max(positives, 1)
    configured_weight = hparams.get("pos_weight")
    weight_value = (
        automatic_weight if configured_weight is None else float(configured_weight)
    )
    pos_weight = torch.tensor(weight_value, dtype=torch.float32, device=device)
    print(
        f"Train labels pos={positives} neg={negatives} "
        f"pos_weight={weight_value:.6f}",
        flush=True,
    )

    sample = train_samples[0]
    method = str(config["method"])
    model = build_model(
        method, sample.x_b.size(-1), sample.x_g.size(-1), hparams, device
    )
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Model parameters: {parameter_count:,}", flush=True)

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pt"
    history_path = output_dir / "history.jsonl"

    optimizer_config = config.get("optimizer", {})
    optimizer_class = getattr(
        torch.optim, optimizer_config.get("name", "AdamW")
    )
    optimizer = optimizer_class(
        model.parameters(),
        **optimizer_config.get(
            "params", {"lr": 1.0e-4, "weight_decay": 1.0e-5}
        ),
    )
    scheduler = None
    scheduler_config = config.get("callbacks", {}).get("lr_scheduler")
    if scheduler_config:
        scheduler_class = getattr(lr_scheduler, scheduler_config["name"])
        scheduler = scheduler_class(
            optimizer, **scheduler_config.get("kwargs", {})
        )

    max_epochs = int(hparams.get("max_epochs", 100))
    patience = int(
        config.get("callbacks", {})
        .get("early_stopping", {})
        .get("patience", 15)
    )
    monitor = str(config.get("monitor", "auprc"))
    gradient_clip = float(hparams.get("grad_clip", 1.0))
    best_epoch = -1

    if eval_only:
        if not checkpoint_path.exists():
            raise FileNotFoundError(checkpoint_path)
    else:
        best_score = -float("inf")
        patience_counter = 0
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with history_path.open("w", encoding="utf-8") as history:
            for epoch in range(1, max_epochs + 1):
                print(f"\n=== Epoch {epoch}/{max_epochs} ===", flush=True)
                (
                    train_loss,
                    train_metrics,
                    _,
                    _,
                    train_seconds,
                ) = run_epoch(
                    model,
                    train_loader,
                    device,
                    pos_weight,
                    hparams,
                    optimizer=optimizer,
                    grad_clip=gradient_clip,
                    description="train",
                )
                val_loss, val_metrics, _, _, val_seconds = run_epoch(
                    model,
                    val_loader,
                    device,
                    pos_weight,
                    hparams,
                    description="val",
                )
                print(format_metrics("Train", train_loss, train_metrics), flush=True)
                print(format_metrics("Val  ", val_loss, val_metrics), flush=True)
                score = float(val_metrics[monitor])
                if not math.isfinite(score):
                    raise FloatingPointError(
                        f"validation monitor {monitor} is non-finite at epoch {epoch}"
                    )
                if scheduler is not None:
                    if isinstance(scheduler, lr_scheduler.ReduceLROnPlateau):
                        scheduler.step(score)
                    else:
                        scheduler.step()

                row = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "train_metrics": train_metrics,
                    "val_metrics": val_metrics,
                    "train_seconds": train_seconds,
                    "val_seconds": val_seconds,
                    "learning_rate": optimizer.param_groups[0]["lr"],
                }
                history.write(
                    json.dumps(to_jsonable(row), sort_keys=True) + "\n"
                )
                history.flush()

                if score > best_score:
                    best_score = score
                    best_epoch = epoch
                    patience_counter = 0
                    atomic_torch_save(
                        checkpoint_path,
                        {
                            "model_state_dict": model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "epoch": epoch,
                            "best_score": best_score,
                            "monitor": monitor,
                            "config": config,
                            "dataset_metadata": metadata,
                            "input_ab_dim": int(sample.x_b.size(-1)),
                            "input_ag_dim": int(sample.x_g.size(-1)),
                            "parameter_count": parameter_count,
                        },
                    )
                    print(
                        f"  -> saved {checkpoint_path} "
                        f"({monitor}={best_score:.6f})",
                        flush=True,
                    )
                else:
                    patience_counter += 1
                if patience_counter >= patience:
                    print(
                        f"Early stopping at epoch {epoch}; "
                        f"best_epoch={best_epoch}, best_{monitor}={best_score:.6f}",
                        flush=True,
                    )
                    break

    checkpoint = torch.load(
        checkpoint_path, map_location=device, weights_only=True
    )
    original_metadata = checkpoint["dataset_metadata"]
    if metadata["samples_sha256"] != original_metadata["samples_sha256"]:
        raise ValueError("evaluation input tensors differ from the original checkpoint dataset")
    if method == "DeepInteract" and metadata["structure"]["coordinates_sha256"] != original_metadata["structure"]["coordinates_sha256"]:
        raise ValueError("evaluation full-chain structures differ from the original checkpoint dataset")
    model.load_state_dict(checkpoint["model_state_dict"])
    val_loss, val_metrics_05, val_probs, val_labels, val_seconds = run_epoch(
        model, val_loader, device, pos_weight, hparams, description="val-best"
    )
    best_threshold, best_val_mcc = find_best_mcc_threshold(
        val_probs, val_labels
    )
    val_metrics_tuned = binary_metrics(
        val_probs, val_labels, threshold=best_threshold
    )
    (
        test_loss,
        test_metrics_05,
        test_probs,
        test_labels,
        test_seconds,
    ) = run_epoch(
        model, test_loader, device, pos_weight, hparams, description="test"
    )
    test_metrics_tuned = binary_metrics(
        test_probs, test_labels, threshold=best_threshold
    )
    prediction_items: List[Dict[str, Any]] = []
    residue_offset = 0
    if test_probs.ndim != 1 or test_labels.shape != test_probs.shape:
        raise ValueError("test probabilities and labels must be matching vectors")
    for item_ordinal, sample in enumerate(test_samples):
        mask_g = sample.mask_g.bool()
        selected_count = int(mask_g.sum().item())
        next_offset = residue_offset + selected_count
        item_probabilities = test_probs[residue_offset:next_offset].astype(np.float64)
        item_labels = test_labels[residue_offset:next_offset].astype(np.int64)
        if item_probabilities.size != selected_count:
            raise ValueError(f"{sample.abdbid}: test prediction slice length mismatch")
        prediction_items.append(
            {
                "abdbid": sample.abdbid,
                "dataset_index": int(split_indices["test"][item_ordinal].item()),
                "antigen_token_indices": mask_g.nonzero(as_tuple=True)[0].tolist(),
                "antigen_seqres_indices": sample.ag_residue_indices[mask_g].tolist(),
                "labels": item_labels.tolist(),
                "probabilities": item_probabilities.tolist(),
                "predictions_tuned": (item_probabilities >= best_threshold).astype(np.int64).tolist(),
                "predictions_05": (item_probabilities >= 0.5).astype(np.int64).tolist(),
                "coord_mask": sample.coord_mask_ag[mask_g].bool().tolist(),
                "metrics_tuned": binary_metrics(
                    item_probabilities, item_labels, threshold=best_threshold
                ),
                "metrics_05": binary_metrics(
                    item_probabilities, item_labels, threshold=0.5
                ),
            }
        )
        residue_offset = next_offset
    if residue_offset != test_probs.size:
        raise ValueError("test prediction slices do not cover all evaluated residues")
    predictions_path = output_dir / "test_predictions.json"
    atomic_write_json(
        predictions_path,
        {
            "schema": "epitope_test_predictions_v1",
            "method": method,
            "split": config.get("split"),
            "seed": seed,
            "best_epoch": int(checkpoint["epoch"]),
            "checkpoint": checkpoint_path.name,
            "threshold_tuned": float(best_threshold),
            "threshold_default": 0.5,
            "item_count": len(prediction_items),
            "residue_count": residue_offset,
            "index_semantics": {
                "dataset_index": "Zero-based index in the complete dataset in id_list_path order.",
                "antigen_token_indices": "Zero-based indices in the sample antigen token sequence (x_g).",
                "antigen_seqres_indices": (
                    "Zero-based indices in the full antigen partner SEQRES concatenation "
                    "in interim['seqres']['ag'] insertion order; not PDB residue numbering."
                ),
            },
            "items": prediction_items,
        },
    )
    print(format_metrics("Val@0.5  ", val_loss, val_metrics_05), flush=True)
    print(format_metrics("Val@best ", val_loss, val_metrics_tuned), flush=True)
    print(format_metrics("Test@0.5 ", test_loss, test_metrics_05), flush=True)
    print(format_metrics("Test@best", test_loss, test_metrics_tuned), flush=True)

    peak_memory = (
        int(torch.cuda.max_memory_allocated(device))
        if device.type == "cuda"
        else 0
    )
    peak_reserved_memory = (
        int(torch.cuda.max_memory_reserved(device))
        if device.type == "cuda"
        else 0
    )
    code_fingerprint, implementation_files = implementation_fingerprint(method)
    result = {
        "method": method,
        "split": config.get("split"),
        "seed": seed,
        "best_epoch": int(checkpoint["epoch"]),
        "best_score": float(checkpoint["best_score"]),
        "monitor": checkpoint["monitor"],
        "best_threshold_by_val_mcc": float(best_threshold),
        "best_val_mcc": float(best_val_mcc),
        "val_metrics_05": val_metrics_05,
        "val_metrics_tuned": val_metrics_tuned,
        "test_metrics_05": test_metrics_05,
        "test_metrics_tuned": test_metrics_tuned,
        "test_prediction_artifact": {
            "file": predictions_path.name,
            "item_count": len(prediction_items),
            "residue_count": residue_offset,
            "sha256": hashlib.sha256(predictions_path.read_bytes()).hexdigest(),
        },
        "val_eval_seconds": val_seconds,
        "test_eval_seconds": test_seconds,
        "parameter_count": parameter_count,
        "peak_gpu_memory_bytes": peak_memory,
        "peak_gpu_memory_reserved_bytes": peak_reserved_memory,
        "dataset_metadata": metadata,
        "provenance": {
            "experiment_config_fingerprint": experiment_config_fingerprint(config),
            "implementation_fingerprint": code_fingerprint,
            "implementation_files": implementation_files,
        },
        "environment": {
            "python": os.sys.version,
            "python_executable": os.sys.executable,
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": str(device),
            "pytorch_cuda_alloc_conf": os.environ.get(
                "PYTORCH_CUDA_ALLOC_CONF", ""
            ),
        },
        "config": config,
    }
    atomic_torch_save(output_dir / "final_metrics.pt", result)
    atomic_write_json(output_dir / "final_metrics.json", result)
    print(f"Saved metrics to {output_dir / 'final_metrics.json'}", flush=True)


