import numpy as np
import matplotlib.pyplot as plt
from config import ROOT

def plot_loss_curves(experiment_dir, output_path):
    experiment_name = experiment_dir.name
    with np.load(experiment_dir / "recon_loss.npz") as data:
        recon = data["train"]
    with np.load(experiment_dir / "kl_loss.npz") as data:
        kl = data["train"]

    train_total, val_total = [], []
    with (experiment_dir / f"{experiment_name}.log").open(encoding="utf-8") as log:
        for line in log:
            if line.startswith("train_loss = "):
                train_value, val_value = line.removeprefix("train_loss = ").split(" val_loss = ")
                train_total.append(float(train_value))
                val_total.append(float(val_value))

    fig, (ax_recon, ax_kl, ax_total) = plt.subplots(1, 3, figsize=(12, 4), sharex=True,
                                                     constrained_layout=True)
    fig.suptitle(experiment_name)
    ax_recon.plot(np.arange(1, len(recon) + 1), recon)
    ax_recon.set_title("Training reconstruction loss")
    ax_kl.plot(np.arange(1, len(kl) + 1), kl)
    ax_kl.set_title("Training KL divergence")

    epochs = np.arange(1, len(train_total) + 1)
    ax_total.plot(epochs, train_total, label="Train")
    ax_total.plot(epochs, val_total, label="Validation")
    ax_total.set_title("Total loss (reconstruction + KL)")
    ax_total.legend()

    for ax in (ax_recon, ax_kl, ax_total):
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss per image")

    fig.savefig(output_path, dpi=180)
    return fig


def main():
    experiment_dir = ROOT / "checkpoints" / "vae_baseline"
    plot_loss_curves(experiment_dir, ROOT / "result_table" / experiment_dir.name / "figures/loss_curves.png")
    plt.show()


if __name__ == "__main__":
    main()
