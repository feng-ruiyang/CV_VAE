import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

from config import ROOT

PATH = ROOT / "data/mnist_binary_subset.npz"
#['x_train', 'y_train', 'source_ids_train', 
# 'x_val', 'y_val', 'source_ids_val', 
# 'x_test', 'y_test', 'source_ids_test']

def load_split(path, split):
    with np.load(path, allow_pickle=False) as data:
        images = data[f"x_{split}"].astype(np.float32)
        labels = data[f"y_{split}"]
        source_ids = data[f"source_ids_{split}"]
    
    return images, labels, source_ids

def load_noise(path, sigma): #sigma = "sigma15" or "sigma30"
    with np.load(path, allow_pickle=False) as data:
            images = data[sigma]
            source_ids = data[f"source_ids"]
            labels = data["labels"]
        
    return images, labels ,source_ids

def add_noise(path, output_dir=ROOT / "data"):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for splits in ("train", "val", "test"):
        images, labels, source_ids = load_split(path, splits)
    
        noised_images_15 = np.empty_like(images)
        noised_images_30 = np.empty_like(images)
        i = 0
        
        for image in images:
            noise_15 = np.random.normal(loc=0, scale=0.15, size=image.shape).astype(np.float32)
            noise_30 = np.random.normal(loc=0, scale=0.3, size=image.shape).astype(np.float32)

            noised_images_15[i] = np.clip(noise_15 + image, 0, 1)
            noised_images_30[i] = np.clip(noise_30 + image, 0, 1)

            i += 1
        
        i = 0

        np.savez_compressed(
            output_dir / f"noisy_{splits}.npz",
            source_ids = source_ids,
            labels = labels,
            sigma15 = noised_images_15,
            sigma30 = noised_images_30,
        )

def visualize(image, source_id, label, method = "unprocessed"):
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.imshow(image, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f")
    
    ax.set_title(f"Source ID {source_id}\n{method}\n{timestamp}")
    ax.set_axis_off()
    
    output_dir = ROOT / "result_table/figures" / method
    output_dir.mkdir(parents=True, exist_ok=True)

    filename = f"{source_id}_{label}.png"
    fig.savefig(output_dir / filename, dpi=150, bbox_inches="tight")

def main():
    add_noise(PATH)

    images, labels, source_ids = load_split(PATH, "train")
    visualize(images[0], source_ids[0], labels[0])

    images, labels, source_ids = load_noise(ROOT / "data/noisy_train.npz", "sigma15")
    visualize(images[0], source_ids[0], labels[0], "sigma15")


if __name__ == "__main__":
    main()
