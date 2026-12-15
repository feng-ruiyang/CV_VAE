"""Evaluate the validation-selected VAE and save the report figures."""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

import dataprocess as dp
from draw import plot_loss_curves
from filters import apply_filter, gaussian_kernel, sobel_gradients
from model import VAE
from config import ROOT, load_config


def image_grid(path, rows, row_names, column_names, title, vmax=1.0):
    height, width = len(rows), len(column_names)
    fig, axes = plt.subplots(height, width, squeeze=False, layout="constrained",
                             figsize=(1.18 * width + 1.15, 1.15 * height + 0.75))
    fig.suptitle(title, fontsize=14)
    for i, row in enumerate(rows):
        for j, pixels in enumerate(row):
            ax = axes[i, j]
            ax.imshow(pixels, cmap="gray", vmin=0, vmax=vmax, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i == 0:
                ax.set_title(column_names[j], fontsize=9)
            if j == 0:
                ax.set_ylabel(row_names[i], rotation=0, ha="right", va="center")
    fig.savefig(path, dpi=200)
    plt.close(fig)


@torch.inference_mode()
def reconstruct(model, images, batch_size):
    outputs = []
    for batch in torch.from_numpy(images).unsqueeze(1).split(batch_size):
        mu, _ = model.encode(batch)
        outputs.append(model.decode(mu)[:, 0].numpy())
    return np.concatenate(outputs)


def save_mse_table(experiment_dir, figures, records):
    with (experiment_dir / "test_mse.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["noise_sigma", "route", "mse"])
        writer.writerows(records)

    fig, ax = plt.subplots(figsize=(5, 3.5), layout="constrained")
    ax.axis("off")
    ax.set_title("Mean squared error on 1,000 test images")
    table = ax.table(cellText=[[f"{sigma:.2f}", route, f"{mse:.6f}"] for sigma, route, mse in records],
                     colLabels=["Noise σ", "Route", "MSE"], cellLoc="center", loc="center")
    table.scale(1, 1.4)
    fig.savefig(figures / "test_mse.png", dpi=200)
    plt.close(fig)


def compare_routes(model, clean, source_ids, experiment_dir, figures, examples, batch_size):
    kernel = gaussian_kernel(3, 0.8)
    ids = [f"ID {source_ids[i]}" for i in examples]
    records = []
    for sigma, key in ((0.15, "sigma15"), (0.30, "sigma30")):
        noisy, _, noisy_ids = dp.load_noise(ROOT / "data" / experiment_dir.name / "noisy_test.npz", key)
        if not np.array_equal(noisy_ids, source_ids):
            raise ValueError("Clean and noisy test source IDs are out of order")
        smoothed = np.stack([apply_filter(image, kernel) for image in noisy])
        routes = {"y": noisy, "G(y)": smoothed, "V(y)": reconstruct(model, noisy, batch_size),
                  "V(G(y))": reconstruct(model, smoothed, batch_size)}
        for route, images in routes.items():
            mse = np.mean((images - clean) ** 2, dtype=np.float64)
            records.append((sigma, route, float(mse)))

        outputs = {"Clean": clean, **routes}
        image_grid(figures / f"comparison_{key}.png", [x[examples] for x in outputs.values()],
                   list(outputs), ids, f"Test reconstructions at noise σ = {sigma:.2f}")

        if sigma == 0.30:
            edges = [[sobel_gradients(images[i])[2] for images in outputs.values()]
                     for i in examples[:2]]
            maximum = float(np.max(edges))
            image_grid(figures / "sobel.png", edges, ids[:2], list(outputs),
                       f"Sobel magnitude at σ = 0.30 (shared scale 0–{maximum:.2f})", vmax=maximum)

            # Illustrate the largest combined-route error within the eight fixed examples.
            errors = ((routes["V(G(y))"][examples] - clean[examples]) ** 2).mean(axis=(1, 2))
            index = examples[int(np.argmax(errors))]
            captions = ["Clean"] + [f"{name}\nMSE {np.mean((x[index]-clean[index])**2):.4f}"
                                    for name, x in routes.items()]
            image_grid(figures / "failure_case.png", [[x[index] for x in outputs.values()]],
                       [""], captions, f"Highest combined-route MSE among the eight examples\n"
                       f"Test ID {source_ids[index]} at σ = 0.30")
    save_mse_table(experiment_dir, figures, records)


@torch.inference_mode()
def generate_and_interpolate(model, clean, source_ids, figures, examples, seed):
    generator = torch.Generator().manual_seed(seed + 1)
    z = torch.randn(16, 8, generator=generator)
    samples = model.decode(z)[:, 0].numpy().reshape(4, 4, 28, 28)
    image_grid(figures / "prior_samples.png", samples, [""] * 4, [""] * 4,
               "Prior samples: 16 decoder probability images")

    first, last = examples[:2]
    endpoints = torch.from_numpy(clean[[first, last]]).unsqueeze(1)
    mu, _ = model.encode(endpoints)
    alpha = torch.linspace(0, 1, 7).unsqueeze(1)
    pixels = model.decode(torch.lerp(mu[0], mu[1], alpha))[:, 0].numpy()
    image_grid(figures / "interpolation.png", [pixels], [""],
               [f"α = {x:.2f}" for x in alpha.flatten().tolist()],
               f"Latent-mean interpolation: test ID {source_ids[first]} to {source_ids[last]}\n"
               "Decoder probability images")


def prepare_noise(run_name, seed):
    np.random.seed(seed)
    dp.add_noise(dp.PATH, output_dir=ROOT / "data" / run_name)


def test_examples(ids):
    clean, _, source_ids = dp.load_split(dp.PATH, "test")
    positions = {source_id: i for i, source_id in enumerate(source_ids)}
    if len(ids) != 8 or len(set(ids)) != 8 or not all(i in positions for i in ids):
        raise ValueError("source_id must contain eight distinct test source IDs")
    examples = [positions[i] for i in ids]
    return clean, source_ids, examples


def evaluate(run_name, training, test_data):
    checkpoint_dir = ROOT / "checkpoints" / run_name
    result_dir = ROOT / "result_table" / run_name
    figures = result_dir / "figures"
    clean, source_ids, examples = test_data
    seed = training["seed"]
    figures.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(checkpoint_dir / "best.pt", map_location="cpu", weights_only=True)
    model = VAE()
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Evaluating validation-selected epoch {checkpoint['epoch']} and saving figures", flush=True)
    plt.close(plot_loss_curves(checkpoint_dir, figures / "loss_curves.png"))
    compare_routes(model, clean, source_ids, result_dir, figures, examples, training["batch_size"])
    generate_and_interpolate(model, clean, source_ids, figures, examples, seed)
    settings = dict(run_name=run_name, seed=seed, prior_seed=seed + 1, epochs=training["epochs"],
                    batch_size=training["batch_size"], initial_lr=training["lr"],
                    optimizer="Adam", lr_patience=10, lr_factor=0.5, beta=1,
                    latent_dim=8, best_epoch=checkpoint["epoch"], noise_sigmas=[0.15, 0.30],
                    gaussian_size=3, gaussian_sigma=0.8, input_file=str(dp.PATH.relative_to(ROOT)),
                    test_indices=examples, test_source_ids=source_ids[examples].tolist())
    (result_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    print(f"Results: {result_dir}", flush=True)


def main():
    config = load_config("pipeline.json")
    run_name = config["RUN_NAME"]
    test_data = test_examples(config["source_id"])
    training = json.loads((ROOT / "checkpoints" / run_name / "training.json").read_text())
    torch.set_num_threads(2)
    prepare_noise(run_name, training["seed"])
    evaluate(run_name, training, test_data)


if __name__ == "__main__":
    main()
