"""
merge_ensplit_results.py — Inject EnSplit latencies into existing result JSONs.

After running eval_SPARL_K14_mod_ensplit_only.sh, this script merges the
*_ensplit_only_* JSONs into the main *_dynamic.json files by copying every
EnSplit field (per-step, per-sequence, per-network, size_summary, step_curves).
The existing DiSNet / MoDNN values are left untouched.

Usage
-----
    cd RL_SL
    python3 merge_ensplit_results.py                        # default paths
    python3 merge_ensplit_results.py --run-id K14_mod       # same as default
    python3 merge_ensplit_results.py --no-plot              # skip paper plots
"""

import argparse
import json
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s  %(levelname)s  %(message)s",
                    datefmt="%H:%M:%S")
log = logging.getLogger("merge_ensplit")

TOPOS = ("rgg", "ba", "ws", "er")


# ── Field lists ───────────────────────────────────────────────────────────────

# Fields to copy at the per-step level
_STEP_FIELDS = ("ensplit_lat_ms",)

# Fields to copy at the per-sequence level
_SEQ_FIELDS = ("ensplit_mean_lat_ms",)

# Fields to copy at the per-network level
_NET_FIELDS = (
    "ensplit_mean_lat_ms",
    "rl_beat_ensplit_pct",
    "rl_beat_ensplit_pct_conn",
)

# Fields to copy inside each size_summary entry
_SIZE_FIELDS = (
    "ensplit_mean", "ensplit_std",
    "rl_beat_ensplit", "rl_beat_ensplit_conn",
)

# Fields to copy inside step_curves
_CURVE_FIELDS = ("ensplit", "ensplit_std")


# ── Merge logic ───────────────────────────────────────────────────────────────

def merge_one(existing: dict, ensplit_only: dict) -> dict:
    """Mutate *existing* in-place by injecting EnSplit fields from *ensplit_only*."""

    ex_nets = existing.get("networks", {})
    en_nets = ensplit_only.get("networks", {})

    n_steps_patched = 0
    n_nets_patched  = 0

    for net_name, en_rec in en_nets.items():
        if net_name not in ex_nets:
            log.warning("  network %s in ensplit_only but not in existing — skipping", net_name)
            continue

        ex_rec = ex_nets[net_name]

        # ── Per-network fields ────────────────────────────────────────────────
        for f in _NET_FIELDS:
            ex_rec[f] = en_rec.get(f)

        # ── Per-sequence + per-step fields ────────────────────────────────────
        ex_seqs = ex_rec.get("sequences", [])
        en_seqs = en_rec.get("sequences", [])

        if len(ex_seqs) != len(en_seqs):
            log.warning(
                "  %s: sequence count mismatch (existing=%d ensplit=%d) — skipping steps",
                net_name, len(ex_seqs), len(en_seqs),
            )
            continue

        for ex_seq, en_seq in zip(ex_seqs, en_seqs):
            # sequence-level
            for f in _SEQ_FIELDS:
                ex_seq[f] = en_seq.get(f)

            ex_steps = ex_seq.get("steps", [])
            en_steps = en_seq.get("steps", [])

            if len(ex_steps) != len(en_steps):
                log.warning(
                    "  %s seq %d: step count mismatch (existing=%d ensplit=%d)",
                    net_name, ex_seq.get("seq_idx", "?"), len(ex_steps), len(en_steps),
                )
                continue

            for ex_step, en_step in zip(ex_steps, en_steps):
                for f in _STEP_FIELDS:
                    ex_step[f] = en_step.get(f)
                n_steps_patched += 1

        n_nets_patched += 1

    # ── size_summary ──────────────────────────────────────────────────────────
    ex_ss = existing.get("size_summary", {})
    en_ss = ensplit_only.get("size_summary", {})
    for sz_key, en_entry in en_ss.items():
        if sz_key not in ex_ss:
            ex_ss[sz_key] = {}
        for f in _SIZE_FIELDS:
            ex_ss[sz_key][f] = en_entry.get(f)

    # ── step_curves ───────────────────────────────────────────────────────────
    ex_sc = existing.get("step_curves", {})
    en_sc = ensplit_only.get("step_curves", {})
    for f in _CURVE_FIELDS:
        if f in en_sc:
            ex_sc[f] = en_sc[f]

    log.info("  patched %d networks, %d steps", n_nets_patched, n_steps_patched)
    return existing


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Merge EnSplit results into main JSONs")
    p.add_argument("--run-id",    default="K14_mod")
    p.add_argument("--results-dir", default="results")
    p.add_argument("--no-plot",   action="store_true",
                   help="Skip plot_sparl_paper.py after merging.")
    p.add_argument("--plot-out",  default=None,
                   help="Output dir for paper plots (default: plots/paper_<run-id>).")
    p.add_argument("--lc", default=None,
                   help="Path to learning_curve.csv for the training curve plot.")
    args = p.parse_args()

    results_dir = Path(args.results_dir)
    run_id      = args.run_id

    merged_paths = {}
    all_ok = True

    for topo in TOPOS:
        ex_path = results_dir / f"SPARL_{run_id}_{topo}_dynamic.json"
        en_path = results_dir / f"SPARL_{run_id}_ensplit_only_{topo}_dynamic.json"

        if not ex_path.exists():
            log.error("Existing JSON not found: %s", ex_path)
            all_ok = False
            continue
        if not en_path.exists():
            log.error("EnSplit-only JSON not found: %s", en_path)
            all_ok = False
            continue

        log.info("Merging %s …", topo.upper())
        with open(ex_path) as f:
            existing = json.load(f)
        with open(en_path) as f:
            ensplit_only = json.load(f)

        merge_one(existing, ensplit_only)

        with open(ex_path, "w") as f:
            json.dump(existing, f, indent=2)
        log.info("  saved → %s", ex_path)
        merged_paths[topo] = str(ex_path)

    if not all_ok:
        log.error("Some files were missing — merge incomplete. Fix errors and retry.")
        raise SystemExit(1)

    log.info("All 4 topologies merged successfully.")

    if args.no_plot:
        return

    # ── Re-run paper plots on merged JSONs ────────────────────────────────────
    import subprocess, sys

    plot_out = args.plot_out or f"plots/paper_{run_id}"
    lc_arg   = args.lc or f"checkpoints/variable_networks_SPARL_K14/learning_curve.csv"

    cmd = [
        sys.executable, "plot_sparl_paper.py",
        "--rgg", merged_paths["rgg"],
        "--ba",  merged_paths["ba"],
        "--ws",  merged_paths["ws"],
        "--er",  merged_paths["er"],
        "--out", plot_out,
    ]
    if Path(lc_arg).exists():
        cmd += ["--lc", lc_arg]

    log.info("Running paper plots → %s", plot_out)
    subprocess.run(cmd, check=True)
    log.info("Done.")


if __name__ == "__main__":
    main()
