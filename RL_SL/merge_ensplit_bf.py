"""
merge_ensplit_bf.py — Merge brute-force EnSplit values into the base SPARL JSON.

Takes SPARL_K14_mod_*.json (has DiSNet/MoDNN/SPARL for all N, DDQN EnSplit)
and replaces EnSplit values with brute-force values from ensplit_bf_*.json,
then recomputes size_summary and step_curves for the ensplit fields.

Usage:
    python3 merge_ensplit_bf.py
"""

import json
import numpy as np
from pathlib import Path

RESULTS = Path(__file__).parent / "results"

TAGS = ["rgg", "ba", "ws", "er"]

BASE_FMT = "SPARL_K14_mod_{tag}_dynamic.json"
BF_FMT   = "ensplit_bf_{tag}_dynamic.json"
OUT_FMT  = "SPARL_K14_mod_{tag}_merged_bf.json"


def _float(x):
    return float(x) if x is not None else None


def merge_tag(tag: str) -> None:
    base_path = RESULTS / BASE_FMT.format(tag=tag)
    bf_path   = RESULTS / BF_FMT.format(tag=tag)
    out_path  = RESULTS / OUT_FMT.format(tag=tag)

    with open(base_path) as f:
        base = json.load(f)
    with open(bf_path) as f:
        bf = json.load(f)

    base_nets = base["networks"]
    bf_nets   = bf["networks"]

    # ── 1. Replace ensplit values per network ─────────────────────────────────
    for key, rec in base_nets.items():
        if key not in bf_nets:
            continue
        bf_rec = bf_nets[key]

        # Replace network-level mean
        rec["ensplit_mean_lat_ms"] = bf_rec.get("ensplit_mean_lat_ms")

        # Replace step-level ensplit_lat_ms in every sequence/step
        bf_seqs = {s["seq_idx"]: s for s in bf_rec.get("sequences", [])}
        for seq in rec.get("sequences", []):
            bf_seq = bf_seqs.get(seq["seq_idx"])
            if bf_seq is None:
                continue
            bf_steps = {s["step"]: s for s in bf_seq.get("steps", [])}
            for step in seq.get("steps", []):
                bf_step = bf_steps.get(step["step"])
                if bf_step is not None:
                    step["ensplit_lat_ms"] = bf_step.get("ensplit_lat_ms")

    # ── 2. Recompute size_summary ensplit fields ───────────────────────────────
    by_size: dict = {}
    for rec in base_nets.values():
        n = rec.get("num_nodes")
        e = rec.get("ensplit_mean_lat_ms")
        rl = rec.get("rl_mean_lat_ms")
        if n is None:
            continue
        by_size.setdefault(n, {"ensplit": [], "rl_beat_ensplit": [], "rl_beat_ensplit_conn": []})
        if e is not None:
            by_size[n]["ensplit"].append(e)
            if rl is not None:
                by_size[n]["rl_beat_ensplit"].append(1.0 if rl < e else 0.0)
            # conn version uses rl_mean_lat_ms_conn
            rl_conn = rec.get("rl_mean_lat_ms_conn")
            if rl_conn is not None:
                by_size[n]["rl_beat_ensplit_conn"].append(1.0 if rl_conn < e else 0.0)

    for n_str, ss in base["size_summary"].items():
        n = int(n_str)
        if n not in by_size:
            continue
        vals = by_size[n]["ensplit"]
        beat = by_size[n]["rl_beat_ensplit"]
        beat_conn = by_size[n]["rl_beat_ensplit_conn"]
        ss["ensplit_mean"] = _float(np.mean(vals)) if vals else None
        ss["ensplit_std"]  = _float(np.std(vals))  if vals else None
        ss["rl_beat_ensplit"]      = _float(np.mean(beat))      if beat      else None
        ss["rl_beat_ensplit_conn"] = _float(np.mean(beat_conn)) if beat_conn else None

    # ── 3. Recompute step_curves ensplit fields ────────────────────────────────
    # Collect ensplit_lat_ms per step index across all networks/sequences
    step_ensplit: dict = {}
    for rec in base_nets.values():
        for seq in rec.get("sequences", []):
            for step in seq.get("steps", []):
                t = step["step"]
                e = step.get("ensplit_lat_ms")
                if e is not None:
                    step_ensplit.setdefault(t, []).append(e)

    max_step = max(step_ensplit.keys()) + 1 if step_ensplit else 0
    base["step_curves"]["ensplit"]     = [
        _float(np.mean(step_ensplit[t])) if t in step_ensplit else None
        for t in range(max_step)
    ]
    base["step_curves"]["ensplit_std"] = [
        _float(np.std(step_ensplit[t]))  if t in step_ensplit else None
        for t in range(max_step)
    ]

    with open(out_path, "w") as f:
        json.dump(base, f)

    print(f"{tag.upper()}: merged → {out_path.name}")


if __name__ == "__main__":
    for tag in TAGS:
        merge_tag(tag)
    print("Done.")
