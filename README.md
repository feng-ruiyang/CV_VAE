# CS4186 Binary MNIST VAE

This project tests whether Gaussian smoothing helps a variational autoencoder (VAE) reconstruct noisy MNIST digits. It also uses the same trained model to generate new images and interpolate between two digits.

## Run the full experiment

Place the original Tutorial 08 dataset at `data/mnist_binary_subset.npz`. The pipeline preserves the supplied split of 5,000 training images, 1,000 validation images, and 1,000 test images.

Run these commands from the project root to install NumPy, PyTorch, and Matplotlib and start the experiment.

```bash
python -m pip install -r requirements.txt
python code/pipeline.py
```

The pipeline creates all output directories, trains a randomly initialized VAE on clean images, and selects the checkpoint with the lowest validation loss. It then generates noisy data, evaluates the model, and saves the results table and figures. No existing checkpoints or preprocessed data are required.

## Configuration

- [pipeline.json](configuration/pipeline.json) sets `RUN_NAME` and `source_id`. List eight distinct test source IDs in display order. The first two images are also used for the Sobel comparison and latent interpolation.
- [training.json](configuration/training.json) sets `lr`, `batch_size`, `seed`, `epochs`, and the standalone training name `run_name`. Training defaults to 50 epochs. The full pipeline uses `RUN_NAME` for training and leaves both configuration files unchanged.

Choose a new name for each training run. Training stops if the checkpoint directory already exists to protect previous runs.

## Outputs

| Path | Contents |
| --- | --- |
| `data/<RUN_NAME>/` | Noisy training, validation, and test sets generated with the saved seed |
| `checkpoints/<RUN_NAME>/` | Effective training settings in `training.json`, training log, reconstruction and KL loss histories, `best.pt`, and `last.pt` |
| `result_table/<RUN_NAME>/test_mse.csv` | Eight rows of mean squared error (MSE) across all 1,000 test images |
| `result_table/<RUN_NAME>/settings.json` | Experiment settings and selected test source IDs |
| `result_table/<RUN_NAME>/figures/` | Loss curves, two reconstruction grids, Sobel magnitudes, a failure case, 16 prior samples shown as probability images, a seven-step interpolation, and the MSE table |

At each noise level (σ = 0.15 and 0.30), the experiment compares the noisy input `y`, Gaussian smoothing `G(y)`, VAE reconstruction `V(y)`, and reconstruction after smoothing `V(G(y))`. All four methods use the same noisy inputs at each level. Both VAE methods use the same validation-selected checkpoint across noise levels.

## Train separately

Set `run_name` in [training.json](configuration/training.json), then run

```bash
python code/train.py
```

## Regenerate figures and results from a checkpoint

Set `RUN_NAME` in [pipeline.json](configuration/pipeline.json) to the name of an existing run under `checkpoints/`. For a model trained separately, use the same `run_name` you chose for training. To show different examples, update `source_id` before running the command.

```bash
python code/evaluate.py
```

Evaluation uses the saved `training.json`, `best.pt`, training log, and loss histories. It regenerates the noisy data and replaces the results and figures for that run without retraining the model.
