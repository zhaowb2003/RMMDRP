import random

import numpy as np
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import r2_score

METRICS = ("mse", "rmse", "mae", "r2", "pcc", "scc")


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def regression_metrics(labels, predictions, mse, mae):
    """Use the measured responses for the total sum of squares in R²."""
    return dict(
        mse=mse,
        rmse=np.sqrt(mse),
        mae=mae,
        r2=r2_score(labels, predictions),
        pcc=pearsonr(labels, predictions)[0],
        scc=spearmanr(labels, predictions)[0],
    )
