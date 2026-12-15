import numpy as np
import dataprocess as dp
import torch
from collections.abc import Mapping
from os import PathLike
from model import VAE

def gaussian_kernel(size, sigma):
    kernel = np.zeros((size, size), np.float32)
    center = size // 2
    for row in range(size):
        for col in range(size):
            d_square = (row - center) ** 2 + (col - center) ** 2
            kernel[row, col] = np.exp(-d_square / (2 * sigma ** 2))

    return kernel / kernel.sum()

@torch.inference_mode()
def reconstruct_image(weights, image):
    if isinstance(weights, (str, PathLike)):
        weights = torch.load(weights, map_location="cpu", weights_only=True)
    model = VAE()
    model.load_state_dict(weights.get("model_state_dict", weights))
    model.eval()

    image = torch.as_tensor(image, dtype=torch.float32, device="cpu")
    if image.shape != (28, 28):
        raise ValueError("Expected one image with shape (28, 28)")
    mu, _ = model.encode(image[None, None])
    return model.decode(mu)[0, 0].numpy()

def apply_filter(image, kernel):
    weight_types = (str, PathLike, Mapping)
    if isinstance(image, weight_types):
        return reconstruct_image(image, kernel)
    if isinstance(kernel, weight_types):
        return reconstruct_image(kernel, image)

    padded = np.pad(image, pad_width = 1, mode = "reflect")
    output = np.empty_like(image, dtype = np.float32)

    height, width = image.shape
    for i in range(height):
        for j in range(width):
            window = padded[i:3+i, j:3+j]
            output[i, j] = np.sum(window * kernel)

    return output

def sobel_gradients(image):
    XSobel = np.array([[1, 0, -1], [2, 0 , -2], [1, 0, -1]], dtype = np.float32)
    YSobel = XSobel.T

    XGradient = apply_filter(image, XSobel)
    YGradient = apply_filter(image, YSobel)

    Gradient = np.empty_like(image)

    Gradient = np.sqrt(XGradient**2 + YGradient**2)

    return XGradient, YGradient, Gradient

def save_filter_figures(image, source_id, label, sigma):
    """Save the noisy image, its Gaussian smoothing, and both sets of Sobel maps."""
    smoothed = apply_filter(image, gaussian_kernel(3, 0.8))
    for pixels, method in ((image, sigma), (smoothed, f"gaussian_{sigma}")):
        dp.visualize(pixels, source_id, label, method)
        gx, gy, magnitude = sobel_gradients(pixels)
        dp.visualize(gx, source_id, label, f"XSobel_{method}")
        dp.visualize(gy, source_id, label, f"YSobel_{method}")
        dp.visualize(magnitude, source_id, label, f"Gradient_{method}")


def main():
    dp.add_noise(dp.PATH)
    path = dp.ROOT / "data/noisy_train.npz"
    for sigma in ("sigma15", "sigma30"):
        images, labels, source_ids = dp.load_noise(path, sigma)
        save_filter_figures(images[0], source_ids[0], labels[0], sigma)


if __name__ == "__main__":
    main()
