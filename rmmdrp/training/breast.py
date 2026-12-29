"""Breast cell holdout for Figures 5–6 and Table 7. Drug IDs are PubChem CIDs."""

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from scipy.stats import pearsonr

from ..config import ROOT

DATA = ROOT / "data" / "breast_holdout"
MASKS = ("all", "ge")


def load_cells():
    """Return DepMap IDs in the order shown in both manuscript heatmaps."""
    return pd.read_csv(DATA / "cells.csv").cell_id.tolist()


def _grid(path, seed, cells, drugs):
    # The two loaders can shuffle independently. Pair by identity, including
    # combinations with no measured IC50, before calculating concordance.
    rows = pd.read_csv(path, usecols=["cell_id", "drug_id", "seed", "prediction"])
    if len(rows) != len(cells) * len(drugs) or not rows.seed.eq(seed).all():
        raise ValueError(f"Unexpected breast grid size or seed in {path}")
    grid = rows.pivot(index="cell_id", columns="drug_id", values="prediction")
    values = grid.loc[cells, drugs].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Incomplete or non-finite breast predictions in {path}")
    return values


def _plot(path, values, names, title, limit):
    fig = Figure(figsize=(13, 8), layout="constrained")
    ax = fig.subplots()
    image = ax.pcolormesh(values, cmap="RdBu_r", vmin=-limit, vmax=limit,
                          edgecolors="white", linewidth=0.2)
    ax.invert_yaxis()
    ax.set_yticks(np.arange(len(names)) + 0.5, labels=names)
    ax.set(xticks=[], xlabel="Drug", ylabel="Cell line", title=title)
    fig.colorbar(image, ax=ax, label="Predicted ln(IC50)")
    fig.savefig(path, dpi=180)


def _summarize(folder, grids, cells, drugs):
    ranks = drugs.copy()
    for mask, values in grids.items():
        pd.DataFrame(values, index=cells.index, columns=drugs.index).to_csv(
            folder / f"matrix_{mask}.csv")
        means = values.mean(axis=0)
        ranks[f"mean_{mask}"] = means
        # Stable ties follow the GDSC matrix column order.
        ranks[f"rank_{mask}"] = ranks[f"mean_{mask}"].rank(method="first").astype(int)
        ranks[f"delta_{mask}_vs_table7"] = means - ranks.table7_ln_ic50
    ranks["in_both_top20"] = (ranks.rank_all <= 20) & (ranks.rank_ge <= 20)
    ranks.sort_values("rank_all", inplace=True)
    ranks.to_csv(folder / "drug_rankings.csv")
    for mask in MASKS:
        ranks.nsmallest(20, f"rank_{mask}").to_csv(folder / f"top20_{mask}.csv")
    shared = ranks[ranks.in_both_top20]
    shared.to_csv(folder / "top20_intersection.csv")
    ranks[ranks.table7_ln_ic50.notna()].sort_values("table7_ln_ic50").to_csv(
        folder / "table7_comparison.csv")
    # The paper does not specify whether PCC was computed before or after
    # averaging over the twelve cell lines. Report both without mixing them.
    return dict(pcc_pairs=pearsonr(grids["all"].ravel(), grids["ge"].ravel())[0],
                pcc_drug_means=pearsonr(ranks.mean_all, ranks.mean_ge)[0],
                top20_overlap=len(shared),
                shared_in_table7=shared.table7_ln_ic50.notna().sum())


def summarize_breast(output, seeds):
    """Write per-seed and seed-averaged grids, ranks and concordance."""
    cells = pd.read_csv(DATA / "cells.csv", index_col="cell_id")
    drugs = pd.read_csv(DATA / "drugs.csv", index_col="drug_id")
    grids, summaries = [], []
    for seed in seeds:
        folder = output / f"seed_{seed}"
        grid = {m: _grid(folder / f"predictions_{m}.csv", seed, cells.index, drugs.index)
                for m in MASKS}
        grids.append(grid)
        summaries.append(dict(seed=seed, **_summarize(folder, grid, cells, drugs)))

    # Rank the averaged predictions, not the average of per-seed ranks.
    mean = {m: np.mean([g[m] for g in grids], axis=0) for m in MASKS}
    folder = output / "mean"
    folder.mkdir(exist_ok=True)
    summaries.append(dict(seed="mean_predictions", **_summarize(folder, mean, cells, drugs)))
    summary = pd.DataFrame(summaries)
    summary.to_csv(output / "breast_summary.csv", index=False)
    limit = max(np.abs(x).max() for x in mean.values())
    _plot(output / "Figure5.png", mean["all"], cells.cell_name,
          "Predicted breast cancer drug response with all three omics", limit)
    _plot(output / "Figure6.png", mean["ge"], cells.cell_name,
          "Predicted breast cancer drug response with gene expression only", limit)
    return summary
