#!/usr/bin/env python3
"""Reproduce the submitted Final prediction CSV (Cand_A 12-model ensemble, test_final bMAE = 0.6114).

Usage:
    python reproduce_final.py \
        --test-final-dir /path/to/test_final \
        --checkpoints-dir ./checkpoints \
        --output submission.csv \
        --verify
"""
from __future__ import annotations

import argparse
from argparse import Namespace
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import joblib
import numpy as np
import pandas as pd
import torch

from propofol_cv.data import DIRECTIONS, extract_base_features
from propofol_cv.features import extract_pac28_features, extract_recent5_extra
from propofol_cv.model import (
    DEFAULT_MODEL_CFG,
    PLEModel,
    evaluate_ple_model,
    integer_prediction,
    make_ple_tabm,
    predict_ple_tabm,
)

RECENT5_SEEDS = [2027, 3027, 4027]
C_MAE_SEEDS = [2027, 3027, 4027]
PAC28_SEEDS = [2027, 3027, 4027, 5027, 6027, 7027]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_test_files(test_dir: Path) -> tuple[Path, Path, Path, Path]:
    """Locate episodes, recordings_info, propofol_history, and signals HDF5 inside test_final directory."""
    candidates = [
        (
            test_dir / "episodes_test_final.csv",
            test_dir / "recordings_info_test_final.csv",
            test_dir / "propofol_history_test_final.csv",
            test_dir / "signals_test_final.h5",
        ),
        (
            test_dir / "episodes.csv",
            test_dir / "recordings_info.csv",
            test_dir / "propofol_history.csv",
            test_dir / "signals.h5",
        ),
    ]
    for paths in candidates:
        if all(p.exists() for p in paths):
            return paths
    raise FileNotFoundError(
        f"Could not find test_final files in {test_dir}. Expected episodes_test_final.csv, "
        "recordings_info_test_final.csv, propofol_history_test_final.csv, and signals_test_final.h5."
    )


def load_state_dict_clean(ckpt_path: Path) -> dict[str, torch.Tensor]:
    obj = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if isinstance(obj, dict) and "state_dict" in obj:
        return obj["state_dict"]
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the 12-model Cand_A ensemble on test_final to reproduce submission.csv."
    )
    parser.add_argument(
        "--test-final-dir",
        type=Path,
        required=True,
        help="Path to the official test_final directory containing CSVs and signals_test_final.h5.",
    )
    parser.add_argument(
        "--checkpoints-dir",
        type=Path,
        default=ROOT / "checkpoints",
        help="Directory containing feature_contract.json and recent5/, c_mae/, pac28/ checkpoints.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("submission.csv"),
        help="Output CSV path (default: submission.csv).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU threads for deterministic PyTorch inference (default: 4).",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Check the generated CSV against the original submission digest in the bundled manifest.",
    )
    parser.add_argument(
        "--verify-against",
        type=Path,
        default=None,
        help="Optional reference CSV path to assert byte-for-byte SHA-256 identity.",
    )
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    contract_path = args.checkpoints_dir / "feature_contract.json"
    if not contract_path.exists():
        contract_path = ROOT / "checkpoints" / "feature_contract.json"
    contract = json.loads(contract_path.read_text(encoding="utf-8"))
    base_feature_names: list[str] = contract["base_288_feature_names"]
    recording_columns: list[str] = contract["recording_columns"]

    ep_path, info_path, hist_path, sig_path = resolve_test_files(args.test_final_dir)
    print(f"[1/4] Loading test_final metadata from {args.test_final_dir}", flush=True)
    episodes = pd.read_csv(ep_path)
    info = pd.read_csv(info_path)
    if "asa" in info.columns and "ASA" not in info.columns:
        info = info.rename(columns={"asa": "ASA"})
    history = pd.read_csv(hist_path)

    table = episodes.merge(
        info[recording_columns],
        on="recording_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    episode_ids = episodes.episode_id.tolist()
    is_pos = episodes.index_dose_mg.to_numpy() > 0

    print("[2/4] Extracting 3-view causal features (288 base, +108 recent5, +28 gap-repaired PAC28)", flush=True)
    base_288 = extract_base_features(table, history, sig_path, feature_names=base_feature_names)
    recent5_108 = extract_recent5_extra(episode_ids, sig_path)
    pac28_28 = extract_pac28_features(episode_ids, sig_path, max_gap_samples=2.1)

    feat_288 = base_288.reset_index(drop=True)
    feat_396 = pd.concat([feat_288, recent5_108.reset_index(drop=True)], axis=1)
    feat_316 = pd.concat([feat_288, pac28_28.reset_index(drop=True)], axis=1)
    assert feat_288.shape == (len(episodes), 288)
    assert feat_396.shape == (len(episodes), 396)
    assert feat_316.shape == (len(episodes), 316)

    print("[3/4] Running 12-checkpoint PLE8-TabM inference (3 recent5 + 3 C_mae + 6 PAC28)", flush=True)
    cfg = Namespace(**DEFAULT_MODEL_CFG)

    # Family 1: recent5 (396 features, full-5004 training, 3 seeds)
    rec5_raws, rec5_probs = [], []
    for seed in RECENT5_SEEDS:
        sdir = args.checkpoints_dir / "recent5" / f"seed{seed}"
        prep = joblib.load(sdir / "refit_preprocessor.joblib")
        model = make_ple_tabm(prep, cfg)
        model.load_state_dict(load_state_dict_clean(sdir / "model.pt"))
        raw, prob = predict_ple_tabm(model, prep.transform(feat_396), batch_size=cfg.batch_size)
        rec5_raws.append(raw)
        rec5_probs.append(prob)
        print(f"  Loaded & inferred recent5/seed{seed}", flush=True)
    rec5_raw = np.mean(rec5_raws, axis=0)
    rec5_prob = np.mean(rec5_probs, axis=0)

    # Family 2: C_mae (288 features, source-controlled 10% zero-extra, 3 seeds)
    cmae_raws, cmae_probs = [], []
    for seed in C_MAE_SEEDS:
        sdir = args.checkpoints_dir / "c_mae" / f"seed{seed}"
        prep = joblib.load(sdir / "preprocessor.joblib")
        model = PLEModel(prep, cfg)
        model.load_state_dict(load_state_dict_clean(sdir / "model.pt"))
        raw, prob = evaluate_ple_model(model, prep.transform(feat_288), batch_size=128)
        cmae_raws.append(raw)
        cmae_probs.append(prob)
        print(f"  Loaded & inferred c_mae/seed{seed}", flush=True)
    cmae_raw = np.mean(cmae_raws, axis=0)
    cmae_prob = np.mean(cmae_probs, axis=0)

    # Family 3: PAC28 (316 features with 8ms single-sample gap repair, source-controlled, 6 seeds)
    pac_raws, pac_probs = [], []
    for seed in PAC28_SEEDS:
        sdir = args.checkpoints_dir / "pac28" / f"seed{seed}"
        prep = joblib.load(sdir / "preprocessor.joblib")
        model = PLEModel(prep, cfg)
        model.load_state_dict(load_state_dict_clean(sdir / "model.pt"))
        raw, prob = evaluate_ple_model(model, prep.transform(feat_316), batch_size=128)
        pac_raws.append(raw)
        pac_probs.append(prob)
        print(f"  Loaded & inferred pac28/seed{seed}", flush=True)
    pac_raw = np.mean(pac_raws, axis=0)
    pac_prob = np.mean(pac_probs, axis=0)

    # Cand_A Dose-Stratified 3-Family Ensemble:
    #   - 0 mg MOAA/S: recent5 3-seed mean
    #   - >0 mg MOAA/S: equal 1:1:1 family mean of (recent5, C_mae, PAC28)
    #   - Direction (all episodes): equal 1:1:1 family probability mean of (recent5, C_mae, PAC28)
    final_raw = np.where(is_pos, (rec5_raw + cmae_raw + pac_raw) / 3.0, rec5_raw)
    final_moaas = integer_prediction(final_raw)
    final_prob = (rec5_prob + cmae_prob + pac_prob) / 3.0
    final_dir = [DIRECTIONS[i] for i in np.argmax(final_prob, axis=1)]

    sub = pd.DataFrame(
        {
            "episode_id": episode_ids,
            "predicted_moaas": final_moaas.astype(int),
            "predicted_direction_of_change": final_dir,
        }
    )

    # Strict output validation
    assert len(sub) == len(episodes)
    assert list(sub.columns) == ["episode_id", "predicted_moaas", "predicted_direction_of_change"]
    assert sub["episode_id"].tolist() == episode_ids
    assert sub["predicted_moaas"].isin([1, 2, 3, 4, 5]).all()
    assert sub["predicted_direction_of_change"].isin(DIRECTIONS).all()
    assert not sub.isna().any().any()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    sub.to_csv(args.output, index=False, lineterminator="\n")
    out_sha = sha256_file(args.output)
    print(f"[4/4] Wrote {args.output} ({len(sub)} rows, SHA-256: {out_sha})", flush=True)
    print(
        f"  MOAA/S counts (0mg):  {sub.loc[~is_pos, 'predicted_moaas'].value_counts().sort_index().to_dict()}",
        flush=True,
    )
    print(
        f"  MOAA/S counts (>0mg): {sub.loc[is_pos, 'predicted_moaas'].value_counts().sort_index().to_dict()}",
        flush=True,
    )
    print(
        f"  Direction counts:     {sub['predicted_direction_of_change'].value_counts().to_dict()}",
        flush=True,
    )

    if args.verify:
        manifest = json.loads((ROOT / "checkpoints" / "manifest.json").read_text(encoding="utf-8"))
        expected = manifest["reference_submission_sha256"]
        if out_sha != expected:
            raise SystemExit(f"Submission SHA-256 mismatch: expected {expected}, got {out_sha}")
        print("  Verified byte-for-byte match with the original submission.", flush=True)

    if args.verify_against is not None:
        ref_sha = sha256_file(args.verify_against)
        if out_sha != ref_sha:
            ref_df = pd.read_csv(args.verify_against)
            m_diff = int((sub["predicted_moaas"] != ref_df["predicted_moaas"]).sum())
            d_diff = int((sub["predicted_direction_of_change"] != ref_df["predicted_direction_of_change"]).sum())
            raise SystemExit(
                f"VERIFICATION MISMATCH vs {args.verify_against}: "
                f"out_sha={out_sha} != ref_sha={ref_sha} (moaas_diff={m_diff}, dir_diff={d_diff})"
            )
        print(f"  VERIFIED BYTE-FOR-BYTE EXACT MATCH against {args.verify_against}!", flush=True)


if __name__ == "__main__":
    main()
