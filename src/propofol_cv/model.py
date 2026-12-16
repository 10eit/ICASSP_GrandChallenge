"""PLE8-TabM architectures, metric-aligned losses, source weights, and training/inference routines."""
from __future__ import annotations

from argparse import Namespace
import math
from pathlib import Path
import random
import time

import joblib
import numpy as np
import pandas as pd
import rtdl_num_embeddings as rtdl
from tabm import TabM
import torch
from torch import nn
from torch.nn import functional as F

from .data import DIRECTIONS
from .official_metrics import balanced_weights, recording_weights
from .tabular import TabularPreprocessor

POSITIVE_EXTRA_SHARE = 39 / 701
DEFAULT_ZERO_EXTRA_SHARE = 0.1

DEFAULT_MODEL_CFG = dict(
    batch_size=64,
    lr=3e-4,
    scheduler="warmup_cosine",
    warmup_epochs=5,
    lr_decay_epochs=100,
    min_lr=3e-5,
    weight_decay=0.01,
    width=128,
    dropout=0.2,
    k=32,
    bins=16,
    embedding_dim=8,
    direction_loss_weight=0.5,
    patience=20,
    min_delta=0.0001,
)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def integer_prediction(raw) -> np.ndarray:
    """Clip continuous MOAA/S prediction to [1, 5] and round half-up: floor(x + 0.5)."""
    return np.floor(np.clip(np.asarray(raw, dtype=np.float64), 1.0, 5.0) + 0.5).astype(np.int64)


def class_weights(y: np.ndarray, n: int) -> torch.Tensor:
    counts = np.bincount(y, minlength=n)
    weights = np.sqrt(len(y) / np.maximum(counts, 1))
    return torch.tensor(weights / weights.mean(), dtype=torch.float32)


def learning_rate_at_step(step: int, steps_per_epoch: int, cfg: Namespace) -> float:
    """Linear warmup + cosine decay with fixed horizon (lr_decay_epochs)."""
    if cfg.scheduler == "constant":
        return float(cfg.lr)
    warmup_steps = cfg.warmup_epochs * steps_per_epoch
    decay_steps = cfg.lr_decay_epochs * steps_per_epoch
    if step < warmup_steps:
        return float(cfg.lr * (step + 1) / (warmup_steps + 1))
    if step > decay_steps:
        return float(cfg.min_lr)
    ratio = (step - warmup_steps) / (decay_steps - warmup_steps)
    return float(cfg.min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (cfg.lr - cfg.min_lr))


def source_weights(table: pd.DataFrame, allowed, original, positive_share: float, zero_share: float) -> np.ndarray:
    """Each dose stratum totals 0.5; each source component (original vs added) is recording-balanced."""
    allowed = np.asarray(allowed, bool)
    original = np.asarray(original, bool)
    dose = table.index_dose_mg.to_numpy()
    weights = np.zeros(len(table), dtype=np.float64)
    for mask, alpha in [(dose > 0, positive_share), (dose == 0, zero_share)]:
        a, b = allowed & mask & original, allowed & mask & ~original
        if not a.any():
            raise ValueError("Every dose stratum needs original training examples.")
        effective = float(alpha) if b.any() else 0.0
        weights += 0.5 * (1.0 - effective) * recording_weights(table.recording_id, a)
        if effective:
            weights += 0.5 * effective * recording_weights(table.recording_id, b)
    np.testing.assert_allclose([weights[dose > 0].sum(), weights[dose == 0].sum()], [0.5, 0.5])
    assert not weights[~allowed].any()
    return weights


def make_ple_tabm(preprocessor: TabularPreprocessor, cfg: Namespace) -> nn.Module:
    """Direct PLE8-TabM model used by recent5 (396 features, full-5004 training)."""
    embeddings = rtdl.PiecewiseLinearEmbeddings(
        preprocessor.bins, cfg.embedding_dim, activation=False, version="B"
    )
    model = TabM.make(
        n_num_features=preprocessor.n_numeric,
        cat_cardinalities=preprocessor.cardinalities,
        d_out=4,
        num_embeddings=embeddings,
        arch_type="tabm",
        k=cfg.k,
        n_blocks=3,
        d_block=cfg.width,
        dropout=cfg.dropout,
    )
    with torch.no_grad():
        model.output.bias[:, 0] = 3.0
    return model


class PLEModel(nn.Module):
    """Wrapper matching saved C_mae (288) and PAC28 (316) checkpoint state_dict keys (`network.*`)."""

    def __init__(self, prep: TabularPreprocessor, cfg: Namespace):
        super().__init__()
        embeddings = rtdl.PiecewiseLinearEmbeddings(
            prep.bins, cfg.embedding_dim, activation=False, version="B"
        )
        self.network = TabM.make(
            n_num_features=prep.n_numeric,
            cat_cardinalities=prep.cardinalities,
            d_out=4,
            num_embeddings=embeddings,
            arch_type="tabm",
            k=cfg.k,
            n_blocks=3,
            d_block=cfg.width,
            dropout=cfg.dropout,
        )
        with torch.no_grad():
            self.network.output.bias[:, 0] = 3.0

    def forward(self, numerical: torch.Tensor, categorical: torch.Tensor):
        output = self.network(numerical, categorical)
        return output[..., 0], output[..., 1:]


def regression_loss(
    raw: torch.Tensor,
    direction_logits: torch.Tensor,
    target: torch.Tensor,
    direction: torch.Tensor,
    sample_weights: torch.Tensor,
    direction_weights: torch.Tensor,
    *,
    direction_coefficient: float = 0.5,
):
    moaas = (sample_weights[:, None] * (raw - target[:, None]).abs()).mean()
    k = raw.shape[1]
    direction_loss = F.cross_entropy(
        direction_logits.flatten(0, 1), direction.repeat_interleave(k), weight=direction_weights
    )
    return moaas + direction_coefficient * direction_loss, moaas, direction_loss


def predict_ple_tabm(model: nn.Module, inputs: tuple[torch.Tensor, torch.Tensor], batch_size: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Infer raw MOAA/S (member mean) and 3-class direction probabilities (member mean) for make_ple_tabm."""
    model.eval()
    num, cat = inputs
    raws, probs = [], []
    with torch.inference_mode():
        for start in range(0, len(num), batch_size):
            out = model(num[start : start + batch_size], cat[start : start + batch_size])
            raws.append(out[..., 0].mean(1).cpu().numpy())
            probs.append(out[..., 1:].softmax(-1).mean(1).cpu().numpy())
    return np.concatenate(raws).astype(np.float64), np.concatenate(probs).astype(np.float64)


def evaluate_ple_model(model: PLEModel, inputs: tuple[torch.Tensor, torch.Tensor], batch_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Infer raw MOAA/S (member mean) and 3-class direction probabilities (member mean) for PLEModel."""
    model.eval()
    num, cat = inputs
    raws, probs = [], []
    with torch.inference_mode():
        for start in range(0, len(num), batch_size):
            y_m, d_m = model(num[start : start + batch_size], cat[start : start + batch_size])
            raws.append(y_m.mean(1).cpu().numpy())
            probs.append(d_m.softmax(-1).mean(1).cpu().numpy())
    return np.concatenate(raws).astype(np.float64), np.concatenate(probs).astype(np.float64)


def fit_recent5_model(
    table: pd.DataFrame,
    labels: pd.DataFrame,
    features: pd.DataFrame,
    train_ids: np.ndarray,
    val_ids: np.ndarray | None,
    seed: int,
    out_dir: Path,
    *,
    fixed_epochs: int | None = None,
    max_epochs: int = 200,
    fold_offset: int = 0,
    device: torch.device | None = None,
) -> tuple[int, list[dict]]:
    """Train recent5 PLE8-TabM (full-pool weights & preprocessor). Supports validation-based selection or fixed-epoch refitting."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or torch.device("cpu")
    cfg = Namespace(**DEFAULT_MODEL_CFG, seed=seed, epochs=fixed_epochs or max_epochs)
    seed_all(seed + fold_offset)

    prep = TabularPreprocessor(add_missing_indicators=False).fit(features.iloc[train_ids], cfg.bins, ple=True)
    joblib.dump(prep, out_dir / "refit_preprocessor.joblib")
    tr_num, tr_cat = prep.transform(features.iloc[train_ids])
    tr_num, tr_cat = tr_num.to(dev), tr_cat.to(dev)

    y_tr = torch.tensor(labels.iloc[train_ids].target_moaas.to_numpy(), dtype=torch.float32, device=dev)
    dir_map = dict(zip(DIRECTIONS, range(3)))
    d_tr_np = labels.iloc[train_ids].direction_of_change.map(dir_map).to_numpy(dtype=np.int64)
    d_tr = torch.tensor(d_tr_np, dtype=torch.long, device=dev)
    official_w = balanced_weights(table.iloc[train_ids].recording_id, table.iloc[train_ids].index_dose_mg)
    w_tr = torch.tensor((len(train_ids) * official_w).astype(np.float32), device=dev)
    dir_w = class_weights(d_tr_np, 3).to(dev)

    val_num = val_cat = val_y = val_w = None
    if val_ids is not None:
        vn, vc = prep.transform(features.iloc[val_ids])
        val_num, val_cat = vn.to(dev), vc.to(dev)
        val_y = labels.iloc[val_ids].target_moaas.to_numpy(dtype=np.float64)
        val_w = balanced_weights(table.iloc[val_ids].recording_id, table.iloc[val_ids].index_dose_mg)

    model = make_ple_tabm(prep, cfg).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = math.ceil(len(train_ids) / cfg.batch_size)
    best_epoch, best_score, stale, best_state = 0, float("inf"), 0, None
    history = []

    for epoch in range(1, (fixed_epochs or max_epochs) + 1):
        t0 = time.monotonic()
        model.train()
        perm = np.random.permutation(len(train_ids))
        for batch, start in enumerate(range(0, len(train_ids), cfg.batch_size)):
            ids = perm[start : start + cfg.batch_size]
            ids_t = torch.from_numpy(ids).to(dev)
            lr = learning_rate_at_step((epoch - 1) * steps + batch, steps, cfg)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            out = model(tr_num[ids_t], tr_cat[ids_t])
            loss, _, _ = regression_loss(
                out[..., 0], out[..., 1:], y_tr[ids_t], d_tr[ids_t], w_tr[ids_t], dir_w,
                direction_coefficient=cfg.direction_loss_weight,
            )
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        rec = {"epoch": epoch, "lr_last": lr, "seconds": time.monotonic() - t0}
        if val_ids is not None:
            v_raw, _ = predict_ple_tabm(model, (val_num, val_cat), cfg.batch_size)
            score = float(np.abs(val_y - integer_prediction(v_raw)) @ val_w)
            rec["inner_balanced_mae"] = score
            if score < best_score - cfg.min_delta:
                best_epoch, best_score, stale = epoch, score, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
        history.append(rec)
        if val_ids is not None and stale >= cfg.patience:
            break

    final_ep = best_epoch if val_ids is not None else int(fixed_epochs)
    state_cpu = best_state if val_ids is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(
        {"state_dict": state_cpu, "family": "recent5", "seed": seed, "epochs": final_ep, "model_args": DEFAULT_MODEL_CFG},
        out_dir / "model.pt",
    )
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    return final_ep, history


def fit_source_controlled_model(
    table: pd.DataFrame,
    labels: pd.DataFrame,
    features: pd.DataFrame,
    allowed_mask: np.ndarray,
    original_mask: np.ndarray,
    val_mask: np.ndarray | None,
    seed: int,
    out_dir: Path,
    *,
    fixed_epochs: int | None = None,
    max_epochs: int = 100,
    fold_offset: int = 0,
    positive_share: float = POSITIVE_EXTRA_SHARE,
    zero_share: float = DEFAULT_ZERO_EXTRA_SHARE,
    device: torch.device | None = None,
) -> tuple[int, list[dict]]:
    """Train source-controlled PLEModel (C_mae 288 or PAC28 316) with 1,324-anchor preprocessor & IID weighted sampling."""
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = device or torch.device("cpu")
    cfg = Namespace(**DEFAULT_MODEL_CFG, seed=seed, epochs=fixed_epochs or max_epochs)
    seed_all(seed + fold_offset)

    weights = source_weights(table, allowed_mask, original_mask, positive_share, zero_share)
    anchor = np.flatnonzero(allowed_mask & original_mask)
    prep = TabularPreprocessor(add_missing_indicators=False).fit(features.iloc[anchor], cfg.bins, ple=True)
    joblib.dump(prep, out_dir / "preprocessor.joblib")

    all_num, all_cat = prep.transform(features)
    all_num, all_cat = all_num.to(dev), all_cat.to(dev)
    y_all = torch.tensor(labels.target_moaas.to_numpy(), dtype=torch.float32, device=dev)
    dir_map = dict(zip(DIRECTIONS, range(3)))
    d_all_np = labels.direction_of_change.map(dir_map).to_numpy(dtype=np.int64)
    d_all = torch.tensor(d_all_np, dtype=torch.long, device=dev)
    cw = class_weights(d_all_np[anchor], 3).to(dev)

    model = PLEModel(prep, cfg).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps = math.ceil(len(anchor) / cfg.batch_size)
    rng = np.random.default_rng(seed + fold_offset + 100000)

    val_ids = np.flatnonzero(val_mask) if val_mask is not None else None
    val_y = labels.iloc[val_ids].target_moaas.to_numpy(dtype=np.float64) if val_ids is not None else None
    val_w = (
        balanced_weights(table.iloc[val_ids].recording_id, table.iloc[val_ids].index_dose_mg)
        if val_ids is not None
        else None
    )

    best_epoch, best_score, stale, best_state = 0, float("inf"), 0, None
    history = []

    for epoch in range(1, (fixed_epochs or max_epochs) + 1):
        t0 = time.monotonic()
        model.train()
        sampled = rng.choice(len(table), size=steps * cfg.batch_size, p=weights)
        for step in range(steps):
            ids = sampled[step * cfg.batch_size : (step + 1) * cfg.batch_size]
            ids_t = torch.from_numpy(ids).to(dev)
            lr = learning_rate_at_step((epoch - 1) * steps + step, steps, cfg)
            for pg in optimizer.param_groups:
                pg["lr"] = lr
            raw, logits = model(all_num[ids_t], all_cat[ids_t])
            primary = (raw - y_all[ids_t, None]).abs().mean()
            ce = F.cross_entropy(logits.flatten(0, 1), d_all[ids_t].repeat_interleave(cfg.k), weight=cw)
            loss = primary + cfg.direction_loss_weight * ce
            assert torch.isfinite(loss)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        rec = {"epoch": epoch, "lr_last": lr, "seconds": time.monotonic() - t0}
        if val_ids is not None:
            v_num, v_cat = all_num[val_ids], all_cat[val_ids]
            v_raw, _ = evaluate_ple_model(model, (v_num, v_cat), 128)
            score = float(np.abs(val_y - integer_prediction(v_raw)) @ val_w)
            rec["inner_balanced_mae"] = score
            if score < best_score - cfg.min_delta:
                best_epoch, best_score, stale = epoch, score, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                stale += 1
        history.append(rec)
        if val_ids is not None and stale >= cfg.patience:
            break

    final_ep = best_epoch if val_ids is not None else int(fixed_epochs)
    state_cpu = best_state if val_ids is not None else {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save(state_cpu, out_dir / "model.pt")
    pd.DataFrame(history).to_csv(out_dir / "history.csv", index=False)
    return final_ep, history
