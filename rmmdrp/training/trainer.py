"""RMMDRP training with per-sample outputs."""

import csv
from shutil import copyfile

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..config import ROOT, MASKS
from ..data.dataset import build_dataloaders
from ..data.loader import load_data
from ..models.model import RMMDRP
from ..utils.logging import setup_logger
from ..utils.metrics import METRICS, regression_metrics, set_seed
from ..utils.plotting import plot_results


class Trainer:
    def __init__(self, model, cfg, device):
        self.model = model.to(device)
        self.device = device
        self.mask = cfg.data.mask
        self.params = cfg.train
        self.optimizer = torch.optim.SGD(
            model.parameters(),
            lr=cfg.train.lr,
            momentum=cfg.train.momentum,
            weight_decay=cfg.train.weight_decay,
        )
        self.scheduler = torch.optim.lr_scheduler.StepLR(
            self.optimizer, cfg.train.lr_decay_step, cfg.train.lr_decay_ratio
        )

    def _forward(self, batch, mask):
        drug, exp, mut, meth, labels = (x.to(self.device) for x in batch[:-1])
        out, mu, std, mask = self.model(drug, [exp, mut, meth], mask=mask)
        return out.reshape(-1), labels, mu, std, mask.squeeze(-1)

    def train_epoch(self, loader, epoch):
        self.model.train()
        loss_sum = kl_sum = 0.0
        counts = torch.zeros(3, device=self.device)
        for batch in loader:
            self.optimizer.zero_grad()
            pred, labels, mu, std, mask = self._forward(batch, self.mask)
            counts += mask.sum(dim=0)
            variance = (std**2).view(std.shape[0], -1)
            mu = mu.view(mu.shape[0], -1)
            mse = nn.functional.mse_loss(pred, labels)
            kl = torch.sum((variance + mu**2 - torch.log(variance) - 1) * 0.5, dim=1).mean()
            if self.mask == "Random" and epoch > 5:
                # The original loss_mut term uses the Exp+Meth combination.
                exp, mut, meth = mask.unbind(dim=1)
                errors = nn.functional.mse_loss(pred, labels, reduction="none")
                loss_exp = torch.sum(errors * (exp * (1 - mut) * (1 - meth))) / len(labels)
                loss_mut = torch.sum(errors * (exp * (1 - mut) * meth)) / len(labels)
                loss_meth = torch.sum(errors * (meth * (1 - exp) * (1 - mut))) / len(labels)
                mse = mse + self.params.beta * (loss_exp + loss_mut + loss_meth)
            loss = (
                mse if self.model.cell_fusion_module.deterministic else mse + self.params.alpha * kl
            )
            loss.backward()
            self.optimizer.step()
            loss_sum += loss.item()
            kl_sum += kl.item()

        self.scheduler.step()
        n_exp, n_mut, n_meth = counts.int().tolist()
        total = 3 * len(loader.dataset)
        return dict(
            train_loss=loss_sum / len(loader),
            train_kl=kl_sum / len(loader),
            n_exp=n_exp,
            n_mut=n_mut,
            n_meth=n_meth,
            missing_pct=(total - n_exp - n_mut - n_meth) / total * 100,
        )

    @torch.no_grad()
    def evaluate(self, loader, mask, latent=False):
        self.model.eval()
        mse_sum = mae_sum = 0.0
        ids, labels, predictions, latent_std = [], [], [], []
        for batch in loader:
            pred, target, _, std, _ = self._forward(batch, mask)
            ids.append(batch[-1].numpy())
            labels.append(target.cpu().numpy())
            predictions.append(pred.cpu().numpy())
            if latent:
                latent_std.append(std.mean(dim=1).cpu().numpy())
            # Breast case study includes unmeasured pairs in the prediction grid.
            if torch.isnan(batch[4]).any():
                keep = ~torch.isnan(target)
                pred, target = pred[keep], target[keep]
                if target.numel() == 0:
                    continue
            mse_sum += nn.functional.mse_loss(pred, target).item() * target.size(0)
            mae_sum += nn.functional.l1_loss(pred, target).item() * target.size(0)
        y, y_hat = np.concatenate(labels), np.concatenate(predictions)
        measured = ~np.isnan(y)
        n = int(measured.sum())
        metrics = regression_metrics(y[measured], y_hat[measured], mse_sum / n, mae_sum / n)
        raw = dict(sample_id=np.concatenate(ids), label=y, prediction=y_hat)
        if latent:
            raw["std_mean"] = np.concatenate(latent_std)
        return metrics, raw

    def fit(self, loaders, job, seed, logger):
        best_mse = float("inf")
        checkpoint = job / f"best_model_seed_{seed}"
        (job / "validation").mkdir()
        with (job / "history.csv").open("w", newline="") as stream:
            for epoch in range(self.params.epochs):
                lr = self.optimizer.param_groups[0]["lr"]
                stats = self.train_epoch(loaders["train"], epoch)
                val, raw = self.evaluate(
                    loaders["val"], "None" if self.mask == "Random" else self.mask
                )
                np.savez(job / "validation" / f"epoch_{epoch:03d}.npz", **raw)
                # Preserve the original zero-based epoch > 0 condition.
                improved = epoch > 0 and val["mse"] < best_mse
                if improved:
                    best_mse = val["mse"]
                    torch.save(
                        dict(
                            epoch=epoch,
                            model=self.model.state_dict(),
                            optimizer=self.optimizer.state_dict(),
                            scheduler=self.scheduler.state_dict(),
                            metrics=dict(**val, labels=raw["label"], predictions=raw["prediction"]),
                        ),
                        checkpoint,
                    )

                row = dict(
                    epoch_0based=epoch,
                    lr=lr,
                    **stats,
                    **{f"val_{k}": v for k, v in val.items()},
                    new_best=int(improved),
                )
                if epoch == 0:
                    writer = csv.DictWriter(stream, fieldnames=row.keys())
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                logger.info(
                    "seed=%d epoch=%d/%d loss=%.6f val_mse=%.6f best=%.6f",
                    seed,
                    epoch + 1,
                    self.params.epochs,
                    stats["train_loss"],
                    val["mse"],
                    best_mse,
                )

        return self.load(checkpoint)

    def load(self, checkpoint):
        state = torch.load(checkpoint, map_location=self.device)
        self.model.load_state_dict(state["model"])
        return state["epoch"]


def save_predictions(pairs, raw, part, seed, path):
    frame = pairs.loc[raw["sample_id"]].copy()
    if not np.array_equal(frame.label.to_numpy(dtype="float32"), raw["label"], equal_nan=True):
        raise ValueError(f"Sample IDs and {part} labels disagree")
    frame.insert(0, "part", part)
    frame["seed"] = seed
    frame["prediction"] = raw["prediction"]
    if "std_mean" in raw:
        frame["std_mean"] = raw["std_mean"]
    frame.to_csv(path)


def run_experiment(cfg, run_id, seed, device, source=None):
    job = ROOT / cfg.path.savedir / run_id / f"seed_{seed}"
    job.mkdir()
    logger = setup_logger(ROOT / cfg.path.log / run_id, filename=f"seed_{seed}.log")
    (job / "config.yml").write_text(cfg.dump(), encoding="utf-8")
    torch.set_num_threads(2)
    if device.startswith("cuda"):
        torch.cuda.set_device(device)
    set_seed(seed)
    data = load_data(cfg)
    loaders = build_dataloaders(data, cfg)
    split = pd.concat(
        {part: data.pairs.loc[loader.dataset.indices] for part, loader in loaders.items()},
        names=["part"],
    )
    if cfg.data.split == "drugcellcoldstart":
        excluded = data.pairs.index.difference(split.index.get_level_values("sample_id"))
        data.pairs.loc[excluded].to_csv(job / "excluded_pairs.csv")
        logger.info("seed=%d cross-partition pairs excluded=%d", seed, len(excluded))
    split.to_csv(job / "split_manifest.csv")
    logger.info(
        "seed=%d device=%s %s cells=%d drugs=%d pairs=%d train/val/test=%s mask=%s",
        seed,
        device,
        cfg.data.dataset,
        len(data.expression),
        len(data.drug),
        len(data.pairs),
        [len(x.dataset) for x in loaders.values()],
        cfg.data.mask,
    )
    model = RMMDRP(
        cell_exp_dim=data.expression.shape[1],
        cell_mut_dim=data.mutation.shape[1],
        cell_meth_dim=data.methylation.shape[1],
        **cfg,
    )
    trainer = Trainer(model, cfg, device)
    if source is not None:
        original = source / job.name
        best_epoch = trainer.load(original / f"best_model_seed_{seed}")
        logger.info("seed=%d GDSC source=%s", seed, original.relative_to(ROOT))
    else:
        best_epoch = trainer.fit(loaders, job, seed, logger)
        with np.load(job / "validation" / f"epoch_{best_epoch:03d}.npz") as validation:
            save_predictions(data.pairs, validation, "val", seed, job / "validation_best.csv")
        history = pd.read_csv(job / "history.csv")
        plot_results(history, job / "training_curves.png")
        if cfg.experiment == "GDSC_for_CCLE":
            # The source model is selected on GDSC validation only. Test on CCLE.
            row = dict(seed=seed, best_epoch=best_epoch, val_mse=history.val_mse.iloc[best_epoch])
            pd.DataFrame([row]).to_csv(job / "metrics.csv", index=False)
            logger.info("seed=%d CCLE source ready, best_epoch_0based=%d", seed, best_epoch)
            return [row]

    rows = []
    for combo in cfg.data.test_masks:
        filename = f"predictions_{combo}.csv"
        if cfg.experiment == "gaussian_all" and combo == "all":
            # This condition was evaluated in Table 3. Reuse it without a second test pass.
            old_split = pd.read_csv(
                original / "split_manifest.csv",
                dtype={"drug_id": str},
                float_precision="round_trip",
            )
            if not old_split.equals(split.reset_index()):
                raise ValueError("Table 3 split differs from factorial split")
            old = pd.read_csv(original / "metrics.csv").iloc[0]
            metrics = {k: old[k] for k in METRICS}
            n = int(old.n_test)
            copyfile(original / filename, job / filename)
        else:
            metrics, test = trainer.evaluate(
                loaders["test"], MASKS[combo], latent=cfg.experiment == "missing_omics"
            )
            save_predictions(data.pairs, test, "test", seed, job / filename)
            n = int(np.isfinite(test["label"]).sum())
            if len(cfg.data.test_masks) == 1:
                torch.save(
                    dict(
                        metrics=dict(
                            **metrics, labels=test["label"], predictions=test["prediction"]
                        ),
                        labels=test["label"],
                        predictions=test["prediction"],
                        sample_id=test["sample_id"],
                    ),
                    job / f"test_results_seed_{seed}.pth",
                )
        rows.append(dict(seed=seed, best_epoch=best_epoch, n_test=n, combo=combo, **metrics))
        logger.info(
            "seed=%d best_epoch_0based=%d test=%s %s",
            seed,
            best_epoch,
            combo,
            " ".join(f"{k}={metrics[k]:.6f}" for k in METRICS),
        )
    pd.DataFrame(rows).to_csv(job / "metrics.csv", index=False)
    return rows
