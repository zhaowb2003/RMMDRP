"""Seed scheduling, shared checkpoints and publication-level aggregation."""

from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context

import pandas as pd
import torch

from ..config import ABLATIONS, FACTORIAL, ROOT, experiment_config, get_cfg_defaults
from ..utils.metrics import METRICS
from .breast import summarize_breast
from .trainer import run_experiment

RESULTS = ROOT / get_cfg_defaults().path.savedir


def _completed(name, seeds, pinned=None):
    candidates = [ROOT / pinned] if pinned else sorted((RESULTS / name).glob("*"), reverse=True)
    for path in candidates:
        if path.parent.resolve() != (RESULTS / name).resolve():
            raise ValueError(f"Expected a run in {RESULTS / name}")
        if (
            not (path / "full_modality_summary.csv").exists()
            and not (path / "summary.csv").exists()
        ):
            continue
        if all((path / f"seed_{s}" / "metrics.csv").exists() for s in seeds):
            return path.resolve()
    raise FileNotFoundError(f"Run {name} for seeds {seeds} first. Looked in {RESULTS / name}")


def _new_run(name):
    folder = RESULTS / name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True)
    print(f"Results: {folder}", flush=True)
    return folder


def _summarize(folder, frame, group, full=False):
    scores = frame[list(METRICS)]
    if full:
        frame.to_csv(folder / "full_modality_per_seed.csv", index=False)
        summary = pd.DataFrame({"mean": scores.mean(), "std": scores.std(ddof=0)})
        summary.to_csv(folder / "full_modality_summary.csv", index_label="metric")
    else:
        frame.to_csv(folder / "per_seed.csv", index=False)
        grouped = frame.groupby(group, sort=False)[list(METRICS)]
        summary = pd.concat(
            [grouped.mean().add_suffix("_mean"), grouped.std(ddof=0).add_suffix("_std")], axis=1
        )
        summary.to_csv(folder / "summary.csv")
    print(summary.to_string(float_format="{:.6f}".format), flush=True)


def _one(name, seeds, jobs, source=None):
    cfg = experiment_config(name, seeds)
    if name == "CCLE" and source.parent.name == "GDSC":
        # Reproduce the archived direct transfer only with an explicit Table 3 run.
        print("Warning: original GDSC/CCLE files use inconsistent embeddings for shared CIDs.")
        cfg.data.drug = "independent_drug_unimol.pkl"
    folder = _new_run(name)
    if source:
        (folder / "source.txt").write_text(str(source.relative_to(ROOT)) + "\n")
    gpus = torch.cuda.device_count()
    workers = min(len(seeds), jobs or (3 * gpus if gpus > 1 else 1))
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        futures = []
        for i, seed in enumerate(seeds):
            device = f"cuda:{i % gpus}" if gpus else "cpu"
            futures.append(
                pool.submit(run_experiment, cfg, folder.relative_to(RESULTS), seed, device, source)
            )
        frame = pd.DataFrame([row for future in futures for row in future.result()])
    if name == "GDSC_for_CCLE":
        frame.to_csv(folder / "summary.csv", index=False)
        return folder
    if name == "breast_holdout":
        print(summarize_breast(folder, seeds))
    if name == "missing_omics":
        _latent_summary(folder, seeds)
    _summarize(folder, frame, ["combo"], full=name in ("GDSC", "PRISM", "CCLE"))
    return folder


def _latent_summary(folder, seeds):
    rows = []
    for seed in seeds:
        folder_seed = folder / f"seed_{seed}"

        def read(combo):
            return pd.read_csv(
                folder_seed / f"predictions_{combo}.csv", index_col="sample_id"
            ).std_mean

        full = read("all")
        for combo in ("ge", "mut", "meth"):
            single = read(combo)
            diff = single - full
            rows.append(
                dict(
                    seed=seed,
                    combo=combo,
                    n=diff.count(),
                    all_mean=full.mean(),
                    single_mean=single.mean(),
                    mean_delta=diff.mean(),
                    median_delta=diff.median(),
                )
            )
    pd.DataFrame(rows).to_csv(folder / "latent_std.csv", index=False)


def run(task, seeds, jobs=None, gdsc_run=None):
    source = None
    if task == "CCLE" and gdsc_run and gdsc_run.parent.name == "GDSC":
        source = _completed("GDSC", seeds, gdsc_run)
    elif task == "CCLE":
        # Default to the aligned all_h source, trained exclusively on GDSC.
        try:
            source = _completed("GDSC_for_CCLE", seeds, gdsc_run)
        except FileNotFoundError:
            if gdsc_run:
                raise
            source = _one("GDSC_for_CCLE", seeds, jobs)
    if task in ("ablation", "factorial"):
        source = _completed("GDSC", seeds, gdsc_run)
    if task not in ("ablation", "factorial", "single_omics"):
        return _one(task, seeds, jobs, source)

    # Table 6, the seven-mask experiment and the 2x2 design share trained models.
    paths = {}
    if task in ("single_omics", "factorial"):
        try:
            paths["missing_omics"] = _completed("missing_omics", seeds)
        except FileNotFoundError:
            paths["missing_omics"] = _one("missing_omics", seeds, jobs)
    if task == "ablation":
        paths["GDSC"] = source
        for name in ABLATIONS:
            paths[name] = _one(name, seeds, jobs)
    if task == "factorial":
        for name in FACTORIAL:
            if name not in paths:
                paths[name] = _one(name, seeds, jobs, source if name == "gaussian_all" else None)

    folder = _new_run(task)
    rows = []
    for name, path in paths.items():
        for seed in seeds:
            metrics = pd.read_csv(path / f"seed_{seed}" / "metrics.csv")
            if "combo" not in metrics:
                metrics["combo"] = "all"
            if task == "single_omics":
                metrics = metrics[metrics.combo.isin(["ge", "mut", "meth"])]
            rows.append(metrics.assign(experiment=name, run=str(path.relative_to(ROOT))))
    _summarize(folder, pd.concat(rows, ignore_index=True), ["experiment", "combo"])
    return folder
