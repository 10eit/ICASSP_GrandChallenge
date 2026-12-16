#!/usr/bin/env python3
"""Train all 12 Cand_A models using the recorded per-seed epoch counts.

See README.md for the end-to-end command. Use --skip-expansion with an
existing expanded dataset, or --smoke-test for one epoch per model.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import torch

from propofol_cv.data import extract_base_features, restore_categoricals
from propofol_cv.dataset_expansion import build_expanded_dataset
from propofol_cv.features import extract_pac28_features, extract_recent5_extra
from propofol_cv.model import (
    DEFAULT_ZERO_EXTRA_SHARE,
    POSITIVE_EXTRA_SHARE,
    fit_recent5_model,
    fit_source_controlled_model,
)


def resolve_device(spec: str) -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def recorded_epochs() -> dict[str, dict[int, int]]:
    """Round each model's mean inner-validation epoch to the nearest integer."""
    manifest = json.loads((ROOT / "checkpoints" / "manifest.json").read_text(encoding="utf-8"))
    budgets = {}
    for entry in manifest["models"]:
        folds = entry["nested_cv_fold_epochs"]
        if len(folds) != 5 or math.floor(sum(folds) / 5 + 0.5) != entry["epochs"]:
            raise ValueError(f"Inconsistent epoch counts for {entry['model_path']}")
        budgets.setdefault(entry["family"], {})[entry["seed"]] = entry["epochs"]
    return budgets


def ensure_features(expanded_dir: Path, contract: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load expanded episodes/labels/info/source_manifest and extract any missing feature CSVs."""
    episodes = pd.read_csv(expanded_dir / "episodes.csv")
    labels = pd.read_csv(expanded_dir / "labels.csv")
    info = pd.read_csv(expanded_dir / "recordings_info.csv")
    manifest_path = expanded_dir / "source_manifest.csv"
    if manifest_path.exists():
        manifest = pd.read_csv(manifest_path)
    else:
        manifest = pd.DataFrame(
            {
                "episode_id": episodes.episode_id,
                "recording_id": episodes.recording_id,
                "index_dose_mg": episodes.index_dose_mg,
                "source": np.where(episodes.episode_id.str.startswith("extra_"), "public_additional", "challenge"),
            }
        )

    table = episodes.merge(
        info[contract["recording_columns"] + (["cv_fold"] if "cv_fold" in info.columns else [])],
        on="recording_id",
        how="left",
        validate="many_to_one",
        sort=False,
    )
    if not table.episode_id.equals(labels.episode_id) or not table.episode_id.equals(manifest.episode_id):
        raise ValueError("Expanded episodes, labels and source manifest must have matching episode order.")
    table["source"] = manifest["source"].to_numpy()
    if "cv_fold" not in table.columns:
        table["cv_fold"] = -1

    f288_path = expanded_dir / "features_288.csv"
    f396_path = expanded_dir / "features_396.csv"
    f316_path = expanded_dir / "features_316_pac28.csv"
    sig_path = expanded_dir / "signals.h5"

    if f288_path.exists():
        feat_288 = restore_categoricals(pd.read_csv(f288_path))[contract["base_288_feature_names"]]
    else:
        print("Extracting base 288 features from expanded signals.h5...", flush=True)
        history = pd.read_csv(expanded_dir / "propofol_history.csv")
        feat_288 = extract_base_features(
            table.drop(columns=["cv_fold", "source"], errors="ignore"),
            history,
            sig_path,
            feature_names=contract["base_288_feature_names"],
        )
        feat_288.to_csv(f288_path, index=False)

    if f396_path.exists():
        feat_396 = restore_categoricals(pd.read_csv(f396_path))
    else:
        print("Extracting recent5 108 qEEG temporal features from expanded signals.h5...", flush=True)
        extra_108 = extract_recent5_extra(episodes.episode_id.tolist(), sig_path)
        feat_396 = pd.concat([feat_288.reset_index(drop=True), extra_108.reset_index(drop=True)], axis=1)
        feat_396.to_csv(f396_path, index=False)

    if f316_path.exists():
        feat_316 = restore_categoricals(pd.read_csv(f316_path))
    else:
        print("Extracting PAC28 raw-EEG coupling features from expanded signals.h5...", flush=True)
        pac28 = extract_pac28_features(episodes.episode_id.tolist(), sig_path, max_gap_samples=2.1)
        feat_316 = pd.concat([feat_288.reset_index(drop=True), pac28.reset_index(drop=True)], axis=1)
        feat_316.to_csv(f316_path, index=False)

    assert len(table) == len(labels) == len(feat_288) == len(feat_396) == len(feat_316)
    return table, labels, manifest, feat_288, feat_396, feat_316


def main() -> None:
    parser = argparse.ArgumentParser(description="Train all 12 Cand_A PLE8-TabM checkpoints from scratch.")
    parser.add_argument(
        "--challenge-train-dir",
        type=Path,
        default=None,
        help="Official challenge training split directory (required only when running Stage 1 DOSE-I expansion).",
    )
    parser.add_argument(
        "--dose-raw-dir",
        type=Path,
        default=None,
        help="Public DOSE-I v2 Zenodo raw directory containing data.zip, pEEG.zip, static.zip (Stage 1 expansion).",
    )
    parser.add_argument(
        "--expanded-data-dir",
        type=Path,
        required=True,
        help="Directory where the expanded 5,004-window DOSE-I dataset & 3 feature views are written or read.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("retrained_checkpoints"),
        help="Output directory for trained 12 checkpoints (compatible with reproduce_final.py --checkpoints-dir).",
    )
    parser.add_argument(
        "--contract",
        type=Path,
        default=ROOT / "checkpoints" / "feature_contract.json",
        help="Feature contract JSON defining the 288 base feature names and recording columns.",
    )
    parser.add_argument(
        "--skip-expansion",
        action="store_true",
        help="Skip Stage 1 DOSE-I expansion and read directly from --expanded-data-dir.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["auto", "cpu", "cuda"],
        help="Training device (default: cpu).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=4,
        help="CPU thread count for PyTorch (default: 4).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=8,
        help="Parallel worker processes for Stage 1 DOSE-I expansion (default: 8).",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run a fast 1-epoch training smoke test across all 12 model slots to verify pipeline integrity.",
    )
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    device = resolve_device(args.device)
    contract = json.loads(args.contract.read_text(encoding="utf-8"))

    # Stage 1: Optional public DOSE-I v2 dataset expansion
    if not args.skip_expansion and args.challenge_train_dir is not None and args.dose_raw_dir is not None:
        print(f"[Stage 1] Expanding official training split with public DOSE-I v2 -> {args.expanded_data_dir}", flush=True)
        build_expanded_dataset(
            args.challenge_train_dir,
            args.dose_raw_dir,
            args.expanded_data_dir,
            contract,
            workers=args.workers,
        )
    elif not (args.expanded_data_dir / "episodes.csv").exists():
        raise FileNotFoundError(
            f"{args.expanded_data_dir / 'episodes.csv'} not found. "
            "Provide both --challenge-train-dir and --dose-raw-dir to build the expanded dataset."
        )

    print(f"[Stage 2] Loading expanded dataset and 3 feature views from {args.expanded_data_dir} (device={device})", flush=True)
    table, labels, manifest, feat_288, feat_396, feat_316 = ensure_features(args.expanded_data_dir, contract)
    original_mask = manifest["source"].eq("challenge").to_numpy()
    all_allowed = np.ones(len(table), dtype=bool)
    all_ids = np.arange(len(table), dtype=np.int64)
    print(
        f"  Loaded {len(table)} episodes ({int(original_mask.sum())} official challenge + "
        f"{int((~original_mask).sum())} public DOSE-I v2 additional), {table.recording_id.nunique()} subjects.",
        flush=True,
    )

    budgets = recorded_epochs()
    if args.smoke_test:
        budgets = {family: {seed: 1 for seed in seeds} for family, seeds in budgets.items()}
    print("[Stage 3] Epoch counts:", budgets, flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.contract, args.output_dir / "feature_contract.json")

    print(f"[Stage 4] Full-dataset training of all 12 PLE8-TabM checkpoints -> {args.output_dir}", flush=True)
    trained_records = []

    for seed, epochs in budgets["recent5"].items():
        sdir = args.output_dir / "recent5" / f"seed{seed}"
        print(f"  Training recent5/seed{seed} ({epochs} epochs, 396 features, full-pool weights)...", flush=True)
        ep_run, _ = fit_recent5_model(
            table,
            labels,
            feat_396,
            all_ids,
            val_ids=None,
            seed=seed,
            out_dir=sdir,
            fixed_epochs=epochs,
            device=device,
        )
        trained_records.append({"family": "recent5", "seed": seed, "epochs": ep_run, "features": 396})

    for seed, epochs in budgets["c_mae"].items():
        sdir = args.output_dir / "c_mae" / f"seed{seed}"
        print(f"  Training c_mae/seed{seed} ({epochs} epochs, 288 features, source-controlled 10% zero-extra)...", flush=True)
        ep_run, _ = fit_source_controlled_model(
            table,
            labels,
            feat_288,
            allowed_mask=all_allowed,
            original_mask=original_mask,
            val_mask=None,
            seed=seed,
            out_dir=sdir,
            fixed_epochs=epochs,
            positive_share=POSITIVE_EXTRA_SHARE,
            zero_share=DEFAULT_ZERO_EXTRA_SHARE,
            device=device,
        )
        trained_records.append({"family": "c_mae", "seed": seed, "epochs": ep_run, "features": 288})

    for seed, epochs in budgets["pac28"].items():
        sdir = args.output_dir / "pac28" / f"seed{seed}"
        print(f"  Training pac28/seed{seed} ({epochs} epochs, 316 features, source-controlled 10% zero-extra)...", flush=True)
        ep_run, _ = fit_source_controlled_model(
            table,
            labels,
            feat_316,
            allowed_mask=all_allowed,
            original_mask=original_mask,
            val_mask=None,
            seed=seed,
            out_dir=sdir,
            fixed_epochs=epochs,
            positive_share=POSITIVE_EXTRA_SHARE,
            zero_share=DEFAULT_ZERO_EXTRA_SHARE,
            device=device,
        )
        trained_records.append({"family": "pac28", "seed": seed, "epochs": ep_run, "features": 316})

    summary = {
        "ensemble": "Cand_A 12-model 3-family PLE8-TabM",
        "smoke_test": bool(args.smoke_test),
        "training_rows": int(len(table)),
        "training_subjects": int(table.recording_id.nunique()),
        "models": trained_records,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Done! Saved all 12 checkpoints to {args.output_dir}.", flush=True)
    print(
        f"To run inference with these checkpoints:\n"
        f"  python reproduce_final.py --test-final-dir /path/to/test_final --checkpoints-dir {args.output_dir} --output submission.csv",
        flush=True,
    )


if __name__ == "__main__":
    main()
