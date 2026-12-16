"""Parameterized public DOSE-I v2 causal window expansion (1,324 -> 5,004 episodes, 171 subjects) & PyTCI Eleveld PK reconstruction."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import zipfile

import h5py
import numpy as np
import pandas as pd

from .data import extract_base_features
from .eleveld_reconstruction import parameters
from .features import extract_pac28_features, extract_recent5_extra

NS = 10**9


def _times_ns(values) -> np.ndarray:
    return pd.DatetimeIndex(pd.to_datetime(values, format="mixed")).as_unit("ns").asi8


def _profile_one_record(payload: tuple[Path, str]):
    archive, name = payload
    with zipfile.ZipFile(archive) as z:
        d = pd.read_csv(z.open(name), usecols=["Time", "MOAAS", "Propofol"])
    rid = Path(name).stem
    events = d.loc[d.MOAAS.notna() | d.Propofol.notna()].copy()
    events.insert(0, "recording_id", rid)
    summary = dict(recording_id=rid, start=str(d.Time.iloc[0]), end=str(d.Time.iloc[-1]))
    return summary, events


def _profile_raw_events(data_zip: Path, workers: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    with zipfile.ZipFile(data_zip) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".csv"))
    summaries, frames = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_profile_one_record, (data_zip, n)) for n in names]
        for i, fut in enumerate(as_completed(futs), 1):
            s, ev = fut.result()
            summaries.append(s)
            frames.append(ev)
            if i % 30 == 0 or i == len(names):
                print(f"  Profiled raw DOSE-I events: {i}/{len(names)} recordings", flush=True)
    summary_df = pd.DataFrame(summaries).sort_values("recording_id").set_index("recording_id")
    events_df = pd.concat(frames, ignore_index=True).sort_values(["recording_id", "Time"])
    events_df["time_ns"] = _times_ns(events_df.Time)
    return summary_df, events_df


def _build_record(payload):
    raw_dir, base_dir, out_dir, rid, rows, patient, start_text, end_text, event_rows, reference = payload
    with zipfile.ZipFile(raw_dir / "data.zip") as z:
        raw = pd.read_csv(z.open(f"data/{rid}.csv"), usecols=lambda c: c == "Time" or c.startswith("Intellivue/"))
    t = _times_ns(raw.Time)
    with zipfile.ZipFile(raw_dir / "pEEG.zip") as z:
        name = next(n for n in z.namelist() if n.endswith(f"/{rid}_pEEG.csv"))
        peeg = pd.read_csv(z.open(name)).rename(columns={"Unnamed: 0": "Time"})
    tp = _times_ns(peeg.Time)
    with h5py.File(base_dir / "signals.h5", "r") as h:
        template = h["episodes"][next(iter(h["episodes"]))]
        attrs = {k: dict(template[k].attrs) for k in template}
    columns = {k: json.loads(v["columns"]) for k, v in attrs.items()}
    supports = json.loads(attrs["peeg"]["forward_support_s"])

    events = pd.DataFrame(event_rows)
    p = events[events.Propofol.notna()].sort_values("time_ns")
    pt, doses = p.time_ns.to_numpy(dtype=np.int64), p.Propofol.to_numpy()
    anchor = int(pd.Timestamp(start_text).as_unit("ns").value // NS) * NS
    n = int(np.ceil((pd.Timestamp(end_text).as_unit("ns").value - anchor) / NS)) + 5
    schedule = np.zeros(n)
    np.add.at(schedule, np.rint((pt - anchor) / NS).astype(int), doses)

    v1, transition, _ = parameters(patient["age"], patient["weight"], patient["height"], patient["sex"])
    states = np.zeros((n, 4))
    state = np.zeros(4)
    for i in range(n):
        if schedule[i]:
            state[0] += schedule[i] / v1
        else:
            state = transition @ state
        states[i] = state

    def matrices(index: int):
        result = {}
        sel = (t >= index - 30 * NS) & (t < index)
        window, wt = raw.loc[sel], t[sel]
        for mod in ["eeg", "ecg", "pleth", "resp", "numerics"]:
            src = [c.replace("Intellivue/ECG", "Intellivue/ECG_II") if c == "Intellivue/ECG" else c for c in columns[mod]]
            val = window.reindex(columns=src).to_numpy(dtype=float)
            keep = np.isfinite(val).any(axis=1)
            mt, mv = wt[keep], val[keep]
            unique, first, inverse = np.unique(mt, return_index=True, return_inverse=True)
            if len(unique) != len(mt):
                np.testing.assert_allclose(mv, mv[first][inverse], rtol=0, atol=0, equal_nan=True)
                mt, mv = unique, mv[first]
            result[mod] = ((mt - index) / NS, mv)

        entries = []
        for col in columns["peeg"]:
            shifted = tp + int(supports[col]) * NS
            sel_p = (shifted >= index - 30 * NS) & (shifted < index)
            entries.append((shifted[sel_p], peeg.loc[sel_p, col].to_numpy(dtype=float)))
        grid = np.unique(np.concatenate([x[0] for x in entries]))
        pval = np.full((len(grid), len(entries)), np.nan)
        for j, (ct, cv) in enumerate(entries):
            pval[np.searchsorted(grid, ct), j] = cv
        result["peeg"] = ((grid - index) / NS, pval)

        k = int(np.rint((index - anchor) / NS))
        begin = max(0, k - 29)
        result["eleveld"] = (np.arange(begin, k + 1, dtype=float) - k, states[begin : k + 1])
        return result

    # Verify exact Eleveld PK and signal reconstruction on an official challenge episode for this recording.
    if reference is not None:
        ref_idx = pd.Timestamp(reference["index_time"]).as_unit("ns").value
        rebuilt = matrices(ref_idx)
        with h5py.File(base_dir / "signals.h5", "r") as h:
            orig_ep = h["episodes"][reference["episode_id"]]
            for mod, (tt, vv) in rebuilt.items():
                np.testing.assert_allclose(tt, orig_ep[mod]["time_s"][:], rtol=0, atol=1e-6)
                np.testing.assert_allclose(vv, orig_ep[mod]["values"][:], rtol=1e-6, atol=1e-8, equal_nan=True)

    rec_h5 = out_dir / "records" / f"{rid}.h5"
    episodes, history = [], []
    with h5py.File(rec_h5, "w") as h:
        root = h.create_group("episodes")
        for row in rows:
            index = int(row["index_ns"])
            mat = matrices(index)
            grp = root.create_group(row["episode_id"])
            grp.attrs["recording_id"] = rid
            grp.attrs["index_dose_mg"] = row["index_dose_mg"]
            for mod, (tt, vv) in mat.items():
                g = grp.create_group(mod)
                for key, val in attrs[mod].items():
                    g.attrs[key] = val
                g.create_dataset("time_s", data=tt, compression="gzip", compression_opts=1)
                g.create_dataset("values", data=vv, compression="gzip", compression_opts=1)
            past = pt < index
            row.update(
                cumulative_prior_propofol_mg=float(doses[past].sum()),
                time_since_previous_propofol_s=float((index - pt[past][-1]) / NS) if past.any() else np.nan,
                eeg_1_available=bool(np.isfinite(mat["eeg"][1][:, 0]).any()),
                eeg_2_available=bool(np.isfinite(mat["eeg"][1][:, 1]).any()),
                eleveld_available=bool(len(mat["eleveld"][0])),
            )
            for mod in ["ecg", "pleth", "resp"]:
                row[mod + "_available"] = bool(np.isfinite(mat[mod][1]).any())
            episodes.append(row)
            for stamp, dose in zip(pt[past], doses[past]):
                history.append(dict(episode_id=row["episode_id"], time_s=(stamp - index) / NS, dose_mg=dose))
    return episodes, history


def build_expanded_dataset(
    challenge_train_dir: Path,
    dose_raw_dir: Path,
    out_dir: Path,
    feature_contract: dict,
    *,
    workers: int = 8,
) -> None:
    """Expand official challenge training split (1,324) with public DOSE-I v2 (to 5,004) and extract all 3 feature views."""
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "records").mkdir(exist_ok=True)

    summaries, events = _profile_raw_events(dose_raw_dir / "data.zip", workers=workers)
    original = pd.read_csv(challenge_train_dir / "episodes.csv")
    labels = pd.read_csv(challenge_train_dir / "labels.csv")
    original_info = pd.read_csv(challenge_train_dir / "recordings_info.csv")

    used = original.merge(labels, on="episode_id", validate="one_to_one")
    used_target = _times_ns(used.index_time) + np.rint(used.target_offset_s.to_numpy() * NS).astype(np.int64)
    used_targets = set(zip(used.recording_id, np.rint(used_target / 1e6).astype(np.int64)))
    original_indices = set(zip(original.recording_id, _times_ns(original.index_time)))

    new_rows = []
    for rid, g in events.groupby("recording_id"):
        a = g[g.MOAAS.notna()].sort_values("time_ns")
        ts, ys = a.time_ns.to_numpy(), a.MOAAS.to_numpy(dtype=int)
        p = g[g.Propofol.notna()].sort_values("time_ns")
        pt, pdoses = p.time_ns.to_numpy(), p.Propofol.to_numpy()
        start = pd.Timestamp(summaries.loc[rid, "start"]).as_unit("ns").value
        positive = []
        for k, (index, dose) in enumerate(zip(pt, pdoses)):
            q = int(np.argmin(np.abs(ts - (index + 60 * NS))))
            previous = np.searchsorted(ts, index, side="right") - 1
            if abs(ts[q] - index - 60 * NS) > 15 * NS or index - 30 * NS < start or previous < 0:
                continue
            if k + 1 < len(pt) and pt[k + 1] <= ts[q]:
                continue
            if (rid, int(index)) not in original_indices:
                positive.append((int(index), int(dose), int(ts[q]), int(ys[q]), int(np.sign(ys[previous] - ys[q]))))
        targets = used_targets | {(rid, int(np.rint(x[2] / 1e6))) for x in positive}
        zero = []
        for t_ns, y in zip(ts, ys):
            index = t_ns - 60 * NS
            previous = np.searchsorted(ts, index, side="right") - 1
            nxt = np.searchsorted(pt, index, side="left")
            if index - 30 * NS < start or previous < 0 or (nxt < len(pt) and pt[nxt] <= t_ns):
                continue
            if (rid, int(np.rint(t_ns / 1e6))) in targets:
                continue
            zero.append((int(index), 0, int(t_ns), int(y), int(np.sign(ys[previous] - y))))
        for index, dose, target, y, change in sorted(positive + zero):
            new_rows.append(
                dict(
                    recording_id=rid,
                    index_time=pd.Timestamp(index),
                    index_ns=index,
                    index_dose_mg=dose,
                    target_time=pd.Timestamp(target),
                    target_moaas=y,
                    target_offset_s=(target - index) / NS,
                    target_change=change,
                    direction_of_change={1: "less_responsive", 0: "unchanged", -1: "more_responsive"}[change],
                    source="public_additional_positive" if dose else "public_additional_zero",
                )
            )

    new_df = pd.DataFrame(new_rows)
    new_df.insert(0, "episode_id", [f"extra_{i + 1:05d}" for i in range(len(new_df))])
    with zipfile.ZipFile(dose_raw_dir / "static.zip") as z:
        static = pd.read_csv(z.open("static/DOSE-I_static_data.csv"))
    static["recording_id"] = static.ID.map(lambda i: f"10-{i:03d}")
    static["cv_fold"] = static.recording_id.map(original_info.set_index("recording_id").cv_fold).fillna(-1).astype(int)
    info = static[original_info.columns].copy()
    info = info.set_index("recording_id").loc[sorted(set(original.recording_id) | set(new_df.recording_id))].reset_index()

    payload = []
    for rid, g in new_df.groupby("recording_id", sort=True):
        ref = original[original.recording_id.eq(rid)]
        payload.append(
            (
                dose_raw_dir,
                challenge_train_dir,
                out_dir,
                rid,
                g.to_dict("records"),
                info.set_index("recording_id").loc[rid].to_dict(),
                summaries.loc[rid, "start"],
                summaries.loc[rid, "end"],
                events[events.recording_id.eq(rid)].to_dict("records"),
                ref.iloc[len(ref) // 2].to_dict() if len(ref) else None,
            )
        )

    all_rows, all_hist = [], []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(_build_record, p) for p in payload]
        for i, fut in enumerate(as_completed(futs), 1):
            r_ep, r_hist = fut.result()
            all_rows.extend(r_ep)
            all_hist.extend(r_hist)
            if i % 30 == 0 or i == len(futs):
                print(f"  Built expanded HDF5 records: {i}/{len(futs)}", flush=True)

    new_built = pd.DataFrame(all_rows).sort_values("episode_id")
    ep = pd.concat([original, new_built[original.columns]], ignore_index=True)
    lab = pd.concat([labels, new_built[labels.columns]], ignore_index=True)
    hist = pd.concat([pd.read_csv(challenge_train_dir / "propofol_history.csv"), pd.DataFrame(all_hist)], ignore_index=True)
    ep.to_csv(out_dir / "episodes.csv", index=False)
    lab.to_csv(out_dir / "labels.csv", index=False)
    info.to_csv(out_dir / "recordings_info.csv", index=False)
    hist.to_csv(out_dir / "propofol_history.csv", index=False)

    manifest = ep[["episode_id", "recording_id", "index_dose_mg"]].copy()
    manifest["source"] = ["challenge"] * len(original) + new_built.source.tolist()
    manifest.to_csv(out_dir / "source_manifest.csv", index=False)

    with h5py.File(out_dir / "signals.h5", "w") as h:
        root = h.create_group("episodes")
        rel_base = os.path.relpath(challenge_train_dir / "signals.h5", out_dir)
        for row in original.itertuples():
            root[row.episode_id] = h5py.ExternalLink(rel_base, f"/episodes/{row.episode_id}")
        for row in new_built.itertuples():
            root[row.episode_id] = h5py.ExternalLink(f"records/{row.recording_id}.h5", f"/episodes/{row.episode_id}")

    table = ep.merge(info[feature_contract["recording_columns"]], on="recording_id", how="left", validate="many_to_one", sort=False)
    base_288 = extract_base_features(table, hist, out_dir / "signals.h5", feature_names=feature_contract["base_288_feature_names"])
    recent5_108 = extract_recent5_extra(ep.episode_id.tolist(), out_dir / "signals.h5")
    pac28 = extract_pac28_features(ep.episode_id.tolist(), out_dir / "signals.h5", max_gap_samples=2.1)

    base_288.to_csv(out_dir / "features_288.csv", index=False)
    pd.concat([base_288.reset_index(drop=True), recent5_108.reset_index(drop=True)], axis=1).to_csv(out_dir / "features_396.csv", index=False)
    pd.concat([base_288.reset_index(drop=True), pac28.reset_index(drop=True)], axis=1).to_csv(out_dir / "features_316_pac28.csv", index=False)
    print(f"Expanded DOSE-I dataset ready in {out_dir}: {len(ep)} episodes, {ep.recording_id.nunique()} subjects.", flush=True)
