"""Pair-level warm-start splits and batches with explicit sample IDs."""

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset


class PairDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.indices[index]


def make_collate_fn(data):
    labels = torch.tensor(data.pairs.label.values, dtype=torch.float32)

    def collate_fn(batch):
        ids = torch.tensor(batch, dtype=torch.long)
        cells = data.cell_idx[ids]
        drugs = data.drug_idx[ids]
        return (
            data.drug[drugs],
            data.expression[cells],
            data.mutation[cells],
            data.methylation[cells],
            labels[ids],
            ids,
        )

    return collate_fn


def _split(n):
    # Use the same NumPy stream for both splits, seeded once by set_seed.
    train, rest = train_test_split(range(n), test_size=0.2)
    val, test = train_test_split(rest, test_size=0.5)
    return train, val, test


def split_indices(data, method):
    parts = ("train", "val", "test")
    if method == "warmstart":
        return dict(zip(parts, _split(len(data.pairs))))
    if method == "independent":
        return {"test": range(len(data.pairs))}
    if method == "breast_holdout":
        from ..training.breast import load_cells

        held = data.pairs.cell_id.isin(load_cells()).to_numpy()
        train, val = train_test_split(np.flatnonzero(~held), test_size=0.1)
        return dict(train=train, val=val, test=np.flatnonzero(held))

    # The original split routine draws cells first, then drugs on the same stream.
    keep = np.ones((3, len(data.pairs)), dtype=bool)
    if method in ("cellcoldstart", "drugcellcoldstart"):
        for mask, ids in zip(keep, _split(len(data.expression))):
            mask &= np.isin(data.cell_idx.numpy(), ids)
    if method in ("drugcoldstart", "drugcellcoldstart"):
        for mask, ids in zip(keep, _split(len(data.drug))):
            mask &= np.isin(data.drug_idx.numpy(), ids)
    if method not in ("cellcoldstart", "drugcoldstart", "drugcellcoldstart"):
        raise ValueError(method)
    return {part: np.flatnonzero(mask) for part, mask in zip(parts, keep)}


def build_dataloaders(data, cfg):
    indices = split_indices(data, cfg.data.split)
    collate = make_collate_fn(data)
    # Validation and test are also shuffled in the original training loop. This matters to the RNG.
    return {
        part: DataLoader(
            PairDataset(selected),
            batch_size=cfg.train.batch_size,
            shuffle=True,
            num_workers=0,
            drop_last=False,
            collate_fn=collate,
        )
        for part, selected in indices.items()
    }
