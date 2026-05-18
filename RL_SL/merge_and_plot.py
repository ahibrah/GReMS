"""
merge_and_plot.py — Merge N=20 baseline data from N20 jobs into main result
JSONs, then generate all paper plots.

Usage (run after both eval jobs complete):
    python3 merge_and_plot.py
"""
import json
from pathlib import Path

TOPOS = ["rgg", "ba", "ws", "er"]

MAIN_JSONS = {t: Path(f"results/SPARL_K14_mod_{t}_dynamic.json")    for t in TOPOS}
N20_JSONS  = {t: Path(f"results/SPARL_K14_mod_N20_{t}_dynamic.json") for t in TOPOS}
MERGED_DIR = Path("results")
PLOT_DIR   = Path("plots/paper_K14_mod")
LC_PATH    = Path("checkpoints/variable_networks_SPARL_K14/learning_curve.csv")


def merge_n20(main: dict, n20: dict) -> dict:
    """Patch N=20 size_summary and networks entries from n20 into main."""
    # size_summary
    for sz, v in n20["size_summary"].items():
        if sz not in main["size_summary"]:
            main["size_summary"][sz] = v
        else:
            # overwrite baseline fields only (keep SPARL stats from main)
            for key in ("disnet_mean", "disnet_std", "modnn_mean", "modnn_std",
                        "rl_beat_disnet", "rl_beat_modnn",
                        "rl_beat_disnet_conn", "rl_beat_modnn_conn"):
                if v.get(key) is not None:
                    main["size_summary"][sz][key] = v[key]

    # networks — add N=20 per-network records
    for net_name, rec in n20["networks"].items():
        if net_name not in main["networks"]:
            main["networks"][net_name] = rec

    return main


def main():
    import subprocess, sys

    print("Merging N=20 baseline data into main result JSONs …")
    for t in TOPOS:
        if not MAIN_JSONS[t].exists():
            print(f"  SKIP {t}: main JSON missing ({MAIN_JSONS[t]})")
            continue
        if not N20_JSONS[t].exists():
            print(f"  SKIP {t}: N20 JSON missing ({N20_JSONS[t]})")
            continue

        with open(MAIN_JSONS[t]) as f:
            main_data = json.load(f)
        with open(N20_JSONS[t]) as f:
            n20_data = json.load(f)

        merged = merge_n20(main_data, n20_data)

        out_path = MERGED_DIR / f"SPARL_K14_mod_{t}_merged.json"
        with open(out_path, "w") as f:
            json.dump(merged, f)
        print(f"  {t}: merged → {out_path}")

        # Verify N=20 now has baselines
        ss20 = merged["size_summary"].get("20", {})
        dis = f"{ss20.get('disnet_mean', 0):.0f}ms" if ss20.get("disnet_mean") else "n/a"
        mo  = f"{ss20.get('modnn_mean',  0):.0f}ms" if ss20.get("modnn_mean")  else "n/a"
        print(f"    N=20 check: DiSNet={dis}  MoDNN={mo}")

    print("\nGenerating paper plots …")
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    merged_files = {t: MERGED_DIR / f"SPARL_K14_mod_{t}_merged.json" for t in TOPOS}
    missing = [t for t, p in merged_files.items() if not p.exists()]
    if missing:
        print(f"  Missing merged JSONs for: {missing} — run after all eval jobs finish.")
        return

    cmd = [
        sys.executable, "plot_sparl_paper.py",
        "--rgg", str(merged_files["rgg"]),
        "--ba",  str(merged_files["ba"]),
        "--ws",  str(merged_files["ws"]),
        "--er",  str(merged_files["er"]),
        "--out", str(PLOT_DIR),
        "--lc",  str(LC_PATH),
    ]
    print("  Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)
    print(f"\nDone. Plots in {PLOT_DIR}/")


if __name__ == "__main__":
    main()
