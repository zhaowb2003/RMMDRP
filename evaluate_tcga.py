"""Evaluate archived RMMDRP classifiers on the prepared TCGA clinical cohort."""

import argparse
import csv
import os
import pickle
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from rmmdrp.config import ROOT
from rmmdrp.models.tcga import TCGAClassifier

DATA = ROOT / "data" / "tcga"
GDSC = DATA / "gdsc_preprocessed"
DRUG_LIST = [
    "Doxorubicin",
    "Vinblastine",
    "Etoposide",
    "Gemcitabine",
    "Temozolomide",
    "Bicalutamide",
    "5-Fluorouracil",
    "Bleomycin",
    "Docetaxel",
    "Paclitaxel",
    "Sorafenib",
    "Tamoxifen",
]
RESPONSE_POSITIVE = {"Response": 1, "Non-response": 0}


def read_omics(filename, training_file):
    """Read only genes used by the classifier, preserving the training column order."""
    genes = pd.read_csv(GDSC / training_file, index_col=0, nrows=0).columns
    with (DATA / filename).open(newline="") as f:
        fields = next(csv.reader(f))
    wanted = set(genes)
    columns = [i for i, name in enumerate(fields) if i == 0 or name in wanted]
    if len(columns) == 1:
        raise ValueError(f"{filename} has no genes in common with {training_file}")
    values = pd.read_csv(DATA / filename, index_col=0, usecols=columns)
    values = values.apply(pd.to_numeric, errors="coerce")
    if filename == "TCGA_EXP.csv":
        # Same per-gene convention as the original evaluator, before patient selection.
        values = (values - values.mean(axis=0)) / (values.std(axis=0) + 1e-8)
    else:
        values = values.fillna(0)
    print(f"{filename} matched {len(values.columns)}/{len(genes)} genes")
    return values.reindex(columns=genes, fill_value=0.0)


def load_drug_fps():
    """Use stored 2048-bit Morgan fingerprints with the original fallback for Vinblastine."""
    with (GDSC / "morgan_encoding.pkl").open("rb") as f:
        morgan = pickle.load(f)
    smiles = pd.read_csv(DATA / "drug_smiles.csv")
    name2smi = dict(zip(smiles["name"], smiles["CanonicalSMILES"]))
    name2cid = dict(zip(smiles["name"], smiles["CID"]))
    fps = {}
    for drug in DRUG_LIST:
        cid = name2cid[drug]
        if cid in morgan:
            fps[drug] = np.asarray(morgan[cid], dtype=np.float32)
        elif drug == "Vinblastine":
            from rdkit import Chem
            from rdkit.Chem import AllChem

            mol = Chem.MolFromSmiles(name2smi[drug])
            fp = AllChem.GetMorganGenerator(radius=2).GetFingerprintAsNumPy(mol)
            fps[drug] = fp.astype(np.float32)
        else:
            raise KeyError(f"Missing stored Morgan fingerprint for {drug}")
    return fps


def load_tcga_bundles():
    exp = read_omics("TCGA_EXP.csv", "geo_expression_cosmic.csv")
    mut = read_omics("TCGA_MUT.csv", "geo_mutation_cosmic.csv")
    meth_dim = pd.read_csv(GDSC / "geo_methylation_cosmic.csv", index_col=0, nrows=0).shape[1]
    fps = load_drug_fps()
    # Preserve duplicate patient-drug records and their original clinical row numbers.
    dr = pd.read_csv(DATA / "TCGA_DR.csv")
    dr = dr[dr["response_RS"].isin(RESPONSE_POSITIVE) & dr["patient.arr"].isin(exp.index)]
    dr = dr.rename(columns={"patient.arr": "patient", "drug.name": "drug"})
    dr.index.name = "sample_id"
    dr["y_true"] = dr["response_RS"].map(RESPONSE_POSITIVE)
    bundles = []
    for drug in DRUG_LIST:
        records = dr.loc[dr.drug == drug, ["drug", "patient", "y_true"]]
        if records.empty:
            raise ValueError(f"Missing clinical records for {drug}")
        inputs = (
            torch.from_numpy(fps[drug]).unsqueeze(0).repeat(len(records), 1),
            torch.from_numpy(exp.loc[records.patient].to_numpy(dtype="float32")),
            torch.from_numpy(
                mut.reindex(index=records.patient, fill_value=0.0).to_numpy(dtype="float32")
            ),
            torch.zeros(len(records), meth_dim),
        )
        bundles.append((records, inputs))
    return bundles


@torch.no_grad()
def predict(model, bundles, device, seed):
    model.eval()
    rows = []
    for records, inputs in bundles:
        logits = model(*(tensor.to(device) for tensor in inputs))
        scores = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
        rows.append(records.assign(seed=seed, score_sensitive=scores))
    return pd.concat(rows).reset_index()


def plot_roc_pr(y, score, seed, out_dir, all_roc=None, all_pr=None):
    """保存单个 seed 的 ROC / PR 曲线，并把曲线追加到汇总列表。"""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y, score)
    auc = roc_auc_score(y, score)
    prec, rec, _ = precision_recall_curve(y, score)
    ap = average_precision_score(y, score)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, "b-", lw=2, label=f"AUC = {auc:.3f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(f"TCGA ROC (seed {seed}, n={len(y)})")
    ax.legend(loc="lower right", frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    roc_path = os.path.join(out_dir, f"tcga_roc_seed_{seed}.png")
    fig.savefig(roc_path, dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(rec, prec, "r-", lw=2, label=f"AP = {ap:.3f}")
    ax.axhline(y.mean(), color="k", ls="--", lw=1, alpha=0.5, label=f"baseline = {y.mean():.2f}")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title(f"TCGA PR (seed {seed}, n={len(y)})")
    ax.legend(loc="upper right", frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    pr_path = os.path.join(out_dir, f"tcga_pr_seed_{seed}.png")
    fig.savefig(pr_path, dpi=150)
    plt.close(fig)

    if all_roc is not None:
        all_roc.append((seed, fpr, tpr, auc))
        all_pr.append((seed, rec, prec, ap))
    print(f"[seed {seed}] pooled n={len(y)} AUROC={auc:.4f} AP={ap:.4f}")
    return auc, ap


def plot_all_seeds(all_roc, all_pr, out_dir):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    for seed, fpr, tpr, auc in all_roc:
        ax.plot(fpr, tpr, lw=2, label=f"seed {seed} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("TCGA ROC (all seeds)")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tcga_roc_all_seeds.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 6))
    for seed, rec, prec, ap in all_pr:
        ax.plot(rec, prec, lw=2, label=f"seed {seed} (AP={ap:.3f})")
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("TCGA Precision-Recall (all seeds)")
    ax.legend(loc="upper right", frameon=False, fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "tcga_pr_all_seeds.png"), dpi=150)
    plt.close(fig)


def _mean_pr_at_grid(rec, prec, grid):
    """把一条 PR 曲线插值到统一 recall 网格。

    sklearn 返回的 recall 是降序且含重复值：先按 recall 升序排序，再做标准
    插值包络（后缀最大值，使 precision 随 recall 单调），最后去重后 np.interp。
    """
    order = np.argsort(rec)
    rec = rec[order]
    prec = prec[order]
    # 标准 PR 插值包络：precision[i] = max(precision[i:])，保证单调递减
    prec = np.maximum.accumulate(prec[::-1])[::-1]
    # 同一 recall 保留首个（即包络最大值）
    uniq_rec, idx = np.unique(rec, return_index=True)
    return np.interp(grid, uniq_rec, prec[idx])


def save_tcga_coords(all_roc, all_pr, pooled_rows, out_dir):
    """输出 R 绘图所需的坐标与指标 CSV（seed 曲线 + 垂直平均 mean 曲线）。"""
    grid = np.linspace(0, 1, 501)

    roc_rows, pr_rows = [], []
    roc_mean_tpr, pr_mean_prec = [], []
    for seed, fpr, tpr, _ in all_roc:
        for x, y in zip(fpr, tpr):
            roc_rows.append({"curve": f"seed_{seed}", "FPR": x, "TPR": y})
        roc_mean_tpr.append(np.interp(grid, fpr, tpr))
    for seed, rec, prec, _ in all_pr:
        for x, y in zip(rec, prec):
            pr_rows.append({"curve": f"seed_{seed}", "Recall": x, "Precision": y})
        pr_mean_prec.append(_mean_pr_at_grid(rec, prec, grid))

    for x, y in zip(grid, np.mean(roc_mean_tpr, axis=0)):
        roc_rows.append({"curve": "mean", "FPR": x, "TPR": y})
    for x, y in zip(grid, np.mean(pr_mean_prec, axis=0)):
        pr_rows.append({"curve": "mean", "Recall": x, "Precision": y})

    pd.DataFrame(roc_rows).to_csv(os.path.join(out_dir, "tcga_roc_coords.csv"), index=False)
    pd.DataFrame(pr_rows).to_csv(os.path.join(out_dir, "tcga_pr_coords.csv"), index=False)

    pool = pd.DataFrame(pooled_rows)
    summary = pd.DataFrame(
        {
            "seed": pool["seed"],
            "auc": pool["auc"],
            "pr_auc": pool["pr_auc"],
            "pos_rate": pool["n_pos"] / pool["n"],
        }
    )
    summary.to_csv(os.path.join(out_dir, "tcga_auc_summary.csv"), index=False)
    print(
        f"[R] coords saved to {out_dir} (tcga_roc_coords.csv, tcga_pr_coords.csv, tcga_auc_summary.csv)"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 67, 114, 514, 1919])
    parser.add_argument("--models-dir", type=Path, default=ROOT / "weights" / "tcga")
    parser.add_argument("--out", type=Path, default=ROOT / "output_dir" / "TCGA")
    parser.add_argument("--cuda", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if len(args.seeds) != len(set(args.seeds)):
        parser.error("Use distinct checkpoint seeds.")
    device = torch.device(args.cuda)
    out = args.out / f"{datetime.now():%Y%m%d_%H%M%S_%f}"
    out.mkdir(parents=True)
    print(f"Results: {out}", flush=True)
    bundles = load_tcga_bundles()
    model = TCGAClassifier().to(device)
    all_roc, all_pr, metrics, pooled_rows, predictions = [], [], [], [], []
    for seed in args.seeds:
        ckpt = torch.load(args.models_dir / f"best_model_seed_{seed}.pth", map_location="cpu")
        model.load_state_dict(ckpt["model"])
        frame = predict(model, bundles, device, seed)
        predictions.append(frame)
        y, score = frame.y_true.to_numpy(), frame.score_sensitive.to_numpy()
        auc, ap = plot_roc_pr(y, score, seed, out, all_roc, all_pr)
        pooled_rows.append(
            dict(seed=seed, drug="POOLED", n=len(y), n_pos=int(y.sum()), auc=auc, pr_auc=ap)
        )
        for drug, sub in frame.groupby("drug", sort=False):
            yy, ss = sub.y_true, sub.score_sensitive
            has_both_classes = yy.nunique() == 2
            metrics.append(
                dict(
                    seed=seed,
                    drug=drug,
                    n=len(sub),
                    n_pos=int(yy.sum()),
                    auc=roc_auc_score(yy, ss) if has_both_classes else np.nan,
                    pr_auc=average_precision_score(yy, ss) if has_both_classes else np.nan,
                )
            )
    pd.concat(predictions).to_csv(out / "tcga_patient_level_predictions.csv", index=False)
    pd.DataFrame(metrics + pooled_rows).to_csv(out / "tcga_metrics.csv", index=False)
    plot_all_seeds(all_roc, all_pr, out)
    save_tcga_coords(all_roc, all_pr, pooled_rows, out)
    summary = pd.DataFrame(pooled_rows)[["auc", "pr_auc"]].agg(["mean", "std"]).T
    summary.to_csv(out / "tcga_summary.csv", index_label="metric")
    print(summary.to_string(float_format="{:.6f}".format))


if __name__ == "__main__":
    main()
