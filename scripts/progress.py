"""Show the latest run of each protocol from persisted logs and results."""

import re
from datetime import datetime
from pathlib import Path

root = Path(__file__).resolve().parents[1]
print(datetime.now().strftime("%Y-%m-%d %H:%M:%S"), "   RMMDRP")
print(f"{'Experiment':24s} {'Completed':10s} Last recorded epoch (seed=epoch/total)")
for task in sorted((root / "output_dir").glob("*"), key=lambda p: p.stat().st_mtime):
    if not task.is_dir() or task.name == "comparison":
        continue
    run = max((p for p in task.iterdir() if p.is_dir()), default=None)
    if run is None:
        continue
    if task.name == "TCGA":
        print(f"{task.name:24s} {'done' if (run/'tcga_metrics.csv').exists() else 'pending'}")
        continue
    finished = (run / "summary.csv").exists() or (run / "full_modality_summary.csv").exists()
    if finished:
        source = run / "source.txt"
        note = f"  source={source.read_text().strip()}" if source.exists() else ""
        print(f"{task.name:24s} done{note}")
        continue
    logs = sorted((root / "log" / task.name / run.name).glob("seed_*.log"))
    done = len(list(run.glob("seed_*/metrics.csv")))
    config = next(run.glob("seed_*/config.yml"), None)
    seeds = re.findall(r"^  - (\d+)$", config.read_text().split("  seeds:")[-1], re.M) if config else []
    count = len(seeds) or len(logs)
    states = []
    for log in logs:
        if (run / log.stem / "metrics.csv").exists():
            continue
        lines = [s for s in log.read_text().splitlines() if " epoch=" in s]
        epoch = lines[-1].split(" epoch=")[1].split()[0] if lines else "starting"
        age = (datetime.now().timestamp() - log.stat().st_mtime) / 60
        stale = f"({age:.0f} min since log)" if age > 5 else ""
        states.append(f"{log.stem[5:]}={epoch}{stale}")
    print(f"{task.name:24s} {str(done)+'/'+str(count):10s} {'  '.join(states)}")
