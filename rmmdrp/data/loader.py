"""Load observed responses in the author's row-major order, before sorting feature IDs."""

import pickle
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch

from ..config import ROOT


class ResponseData(NamedTuple):
    pairs: pd.DataFrame
    drug: torch.Tensor
    expression: torch.Tensor
    mutation: torch.Tensor
    methylation: torch.Tensor
    cell_idx: torch.Tensor
    drug_idx: torch.Tensor


def load_data(cfg):
    root = ROOT / cfg.path.data
    response = pd.read_csv(root / cfg.data.response, index_col=0)
    # sample_id is the position among non-missing (cell, drug) pairs.
    pairs = response.stack().rename_axis(["cell_id", "drug_id"]).reset_index(name="label")
    if cfg.data.split == "breast_holdout":
        from ..training.breast import load_cells

        # Retain sample IDs for measured responses. Append only the missing grid entries.
        grid = response.loc[load_cells()].stack(dropna=False)
        missing = grid[grid.isna()].rename_axis(["cell_id", "drug_id"]).reset_index(name="label")
        pairs = pd.concat([pairs, missing], ignore_index=True)
    if cfg.data.split == "independent":
        gdsc = pd.read_csv(ROOT / cfg.data.omics / "gdsc2_matrix.csv", index_col=0)
        if len(response.stack().index.intersection(gdsc.stack().index)):
            raise ValueError("External test contains GDSC response pairs")
    pairs.index.name = "sample_id"
    cells, drugs = response.index.sort_values(), response.columns.sort_values()

    def omics(filename):
        rows = pd.read_csv(ROOT / cfg.data.omics / filename, index_col=0).loc[cells]
        return torch.from_numpy(rows.to_numpy(dtype="float32")).contiguous()

    with (root / cfg.data.drug).open("rb") as f:
        vectors = pickle.load(f)
    if cfg.data.drug == "ccle_all_h.pkl":
        with (root / "gdsc_all_h.pkl").open("rb") as f:
            training = pickle.load(f)
        if any(not np.array_equal(training[i], vectors[i]) for i in training.keys() & vectors.keys()):
            raise ValueError("Different representations for the same drug in GDSC and CCLE")
    drug = torch.tensor(np.array([vectors[int(d)] for d in drugs]), dtype=torch.float32)
    if drug.shape != (len(drugs), cfg.drug.drug_in_dim):
        raise ValueError(f"Unexpected drug input shape {drug.shape} for {cfg.data.drug}")
    return ResponseData(
        pairs,
        drug,
        omics(cfg.data.expression),
        omics(cfg.data.mutation),
        omics(cfg.data.methylation),
        torch.from_numpy(cells.get_indexer(pairs.cell_id)),
        torch.from_numpy(drugs.get_indexer(pairs.drug_id)),
    )
