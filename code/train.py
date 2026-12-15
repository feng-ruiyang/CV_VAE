import dataprocess as dp
from model import VAE
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
import json
from config import ROOT, load_config

def make_loader(split, batch_size, shuffle):
    images, labels, source_ids = dp.load_split(dp.PATH, split)
    
    images = torch.from_numpy(images).unsqueeze(1)
    labels = torch.from_numpy(labels)
    source_ids = torch.from_numpy(source_ids)

    dataset = TensorDataset(images, labels, source_ids)
    return DataLoader(dataset, batch_size = batch_size, shuffle = shuffle)

def batch_loss(model, images):
    mu, logvar = model.encode(images)
    z = model.reparameterize(mu, logvar)
    reconstruction = model.decode(z)
    pixel_loss = torch.nn.functional.binary_cross_entropy(reconstruction, images, reduction="none")
    recon_loss = pixel_loss.flatten(1).sum(dim = 1)

    kl_per_dim = 0.5 * (mu.square() + logvar.exp() - 1 - logvar)
    kl_loss = kl_per_dim.sum(dim = 1)
    return recon_loss.mean(), kl_loss.mean()

def train_one_epoch(model, train_loader, optimizer, log_file):
    model.train()
    total_recon = 0.0
    total_kl = 0.0
    num_images = 0
    for batch, (images, labels, source_ids) in enumerate(train_loader, start = 1):
        recon_loss, kl_loss = batch_loss(model, images)
        loss = recon_loss + kl_loss

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        batch_size = images.size(0)
        total_recon += recon_loss.item() * batch_size
        total_kl += kl_loss.item() * batch_size
        num_images += batch_size

        lr = optimizer.param_groups[0]["lr"]
        print(
            f"batch = {batch} image = {num_images}/{len(train_loader.dataset)} "
            f"lr = {lr:g} loss = {loss.item():.4f}",
            file=log_file, flush=True,
        )


    return total_recon / num_images, total_kl / num_images

@torch.no_grad()
def validate_one_epoch(model, val_loader):
    model.eval()
    total_loss = 0.0
    num_images = 0
    for images, labels, source_ids in val_loader:
        recon_loss, kl_loss = batch_loss(model, images)
        batch_size = images.size(0)
        total_loss += (recon_loss + kl_loss).item() * batch_size
        num_images += batch_size

    return total_loss / num_images

def save_checkpoint(checkpoint, path):
    temp_path = path.with_suffix(".tmp")
    torch.save(checkpoint, temp_path)
    temp_path.replace(path)

@torch.no_grad()
def test_checkpoints(experiment_dir, batch_size, seed):
    test_loader = make_loader("test", batch_size=batch_size, shuffle=False)
    model = VAE()
    model.eval()
    log_path = experiment_dir / f"{experiment_dir.name}.log"
    with log_path.open("a", encoding="utf-8") as log_file:
        for name in ("best.pt", "last.pt"):
            checkpoint = torch.load(experiment_dir / name, map_location="cpu", weights_only=True)
            model.load_state_dict(checkpoint["model_state_dict"])

            # Use the same latent noise for both checkpoints when comparing loss.
            torch.manual_seed(seed)
            test_loss = validate_one_epoch(model, test_loader)

            squared_error = 0.0
            num_pixels = 0
            for images, _, _ in test_loader:
                mu, _ = model.encode(images)
                reconstruction = model.decode(mu)
                squared_error += (reconstruction - images).square().sum().item()
                num_pixels += images.numel()
            test_mse = squared_error / num_pixels

            result = (f"test checkpoint = {name} epoch = {checkpoint['epoch']} "
                      f"test_loss = {test_loss:.6f} test_mse = {test_mse:.8f}")
            print(result)
            print(result, file=log_file, flush=True)

def train_epoch(model, train_loader, val_loader, optimizer, num_epochs, experiment_name, seed):
    experiment_dir = ROOT / "checkpoints" / experiment_name
    experiment_dir.mkdir(parents = True, exist_ok = True)
    log_path = experiment_dir / f"{experiment_name}.log"
    best_val_loss = float("inf")
    bad_epochs = 0
    recon_history = np.zeros(num_epochs)
    kl_history = np.zeros(num_epochs)

    with log_path.open("w", encoding="utf-8") as log_file:
        for epoch in range(1, num_epochs + 1):
            print(f"epoch = {epoch}", file=log_file, flush=True)
            train_recon, train_kl = train_one_epoch(model, train_loader, optimizer, log_file)
            train_loss = train_recon + train_kl
            val_loss = validate_one_epoch(model, val_loader)
            recon_history[epoch - 1] = train_recon
            kl_history[epoch - 1] = train_kl
            np.savez(experiment_dir / "recon_loss.npz", train=recon_history[:epoch])
            np.savez(experiment_dir / "kl_loss.npz", train=kl_history[:epoch])
            print(f"train_loss = {train_loss:.4f} val_loss = {val_loss:.4f}", file=log_file, flush=True)

            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                bad_epochs = 0
            else:
                bad_epochs += 1

            if bad_epochs == 10:
                for group in optimizer.param_groups:
                    group["lr"] *= 0.5
                bad_epochs = 0
                lr = optimizer.param_groups[0]["lr"]
                print(f"next lr = {lr:g}", file=log_file, flush=True)

            checkpoint = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "train_loss": train_loss,
                "val_loss": val_loss,
                "best_val_loss": best_val_loss,
                "bad_epochs": bad_epochs,
            }
            if improved:
                save_checkpoint(checkpoint, experiment_dir / "best.pt")
            save_checkpoint(checkpoint, experiment_dir / "last.pt")

    test_checkpoints(experiment_dir, train_loader.batch_size, seed)


def main(run_name = None):
    config = load_config("training.json")
    if run_name is not None:
        config["run_name"] = run_name

    experiment_dir = ROOT / "checkpoints" / config["run_name"]
    experiment_dir.mkdir(parents = True, exist_ok = False)
    (experiment_dir / "training.json").write_text(json.dumps(config, indent=4) + "\n")

    torch.set_num_threads(2)
    torch.manual_seed(config["seed"])
    np.random.seed(config["seed"])
    batch_size = config["batch_size"]
    train_loader = make_loader("train", batch_size=batch_size, shuffle=True)
    val_loader = make_loader("val", batch_size=batch_size, shuffle=False)

    model = VAE()
    optimizer = torch.optim.Adam(model.parameters(), lr = config["lr"])
    train_epoch(model, train_loader, val_loader, optimizer, num_epochs = config["epochs"],
                experiment_name = config["run_name"], seed = config["seed"])
    return config


if __name__ == "__main__":
    main()
