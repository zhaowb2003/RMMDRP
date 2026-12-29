"""Collect per-run estimates and manuscript deltas without any model forwards."""

from pathlib import Path
from datetime import datetime

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "output_dir"
METRICS = ["rmse", "mae", "r2", "pcc"]
# Manuscript reference values. Figure 2 uses the chart labels.
REFERENCE = {
    "GDSC": ("Table 3", .9042, .6701, .8941, .9457),
    "PRISM": ("Table 4", .5247, .3628, .7217, .8488),
    "CCLE": ("Table 5", 1.4031, 1.1182, .4342, .7399),
    "cellcoldstart": ("Figure 4", 1.3353, None, .7725, .8828),
    "drugcoldstart": ("Figure 4", None, None, None, None),
    "drugcellcoldstart": ("Figure 4", 2.4484, None, None, None),
    "pubchem": ("Table 6 PF", .9051, .6699, .8939, .9455),
    "raw_expression": ("Table 6 GE", .9066, .6706, .8935, .9455),
    "concat": ("Table 6 CF", .9509, .7077, .8829, .9401),
    "ge_only": ("Table 6 GE-only", .9428, .7030, .8848, .9408),
    "ge_deterministic": ("Table 6 GE-only w/o distribution", .9510, .7005, .8828, .9420),
    "missing_omics/ge": ("Figure 2", .9428, None, None, .9408),
    "missing_omics/mut": ("Figure 2", .9357, None, None, .9417),
    "missing_omics/meth": ("Figure 2", .9327, None, None, .9421),
}


def main():
    frames, rows = [], []
    for task in [*dict.fromkeys(k.split("/")[0] for k in REFERENCE),
                 "gaussian_all", "deterministic_all", "deterministic_random", "breast_holdout"]:
        # Exclude the interrupted run directory and any in-progress timestamp.
        for report in sorted((OUTPUT / task).glob("*/*summary.csv")):
            if report.name not in ("summary.csv", "full_modality_summary.csv"):
                continue
            run = report.parent
            parts = sorted(run.glob("seed_*/metrics.csv"))
            if not parts:
                continue
            frame = pd.concat([pd.read_csv(path) for path in parts], ignore_index=True)
            if "combo" not in frame:
                frame["combo"] = "all"
            frame["run"] = str(run.relative_to(ROOT))
            frame["task"] = task
            frames.append(frame)
            for combo, sub in frame.groupby("combo", sort=False):
                key = f"{task}/{combo}" if task == "missing_omics" else task
                label, *paper = REFERENCE.get(key, ("", None, None, None, None))
                item = dict(source=label, task=task, combo=combo, run=frame.run.iloc[0], n=len(sub))
                for name, ref in zip(METRICS, paper):
                    item[name] = sub[name].mean()
                    item[name + "_std"] = sub[name].std(ddof=0)
                    item[name + "_paper"] = ref
                    item[name + "_delta"] = item[name] - ref if ref is not None else None
                rows.append(item)
    if not frames:
        raise SystemExit("No completed runs found in output_dir/.")
    dest = OUTPUT / "comparison" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(dest / "comparison.csv", index=False)
    pd.concat(frames, ignore_index=True).to_csv(dest / "per_seed.csv", index=False)
    print(dest)


if __name__ == "__main__":
    main()
