"""Training and validation curves for the full-modality experiment."""

from matplotlib.figure import Figure


def plot_results(history, path):
    fig = Figure(figsize=(10, 6))
    ax = fig.subplots()
    ax.plot(history.epoch_0based, history.train_loss, label="Training loss")
    ax.plot(history.epoch_0based, history.val_mse, label="Validation MSE")
    ax.set(xlabel="Epoch (zero-based)", ylabel="Loss / MSE")
    ax.grid(True)
    ax.legend()
    fig.savefig(path, dpi=150)
