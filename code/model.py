import torch
from torch import nn


class VAE(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size = 3, stride = 1, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size = 3, stride = 1, padding = 1),
            nn.ReLU(),
            nn.MaxPool2d(2),   
        )

        self.fc_params = nn.Linear(32 * 7 * 7, 16)

        self.fc_decode = nn.Linear(8, 32 * 7 * 7)

        self.decoder = nn.Sequential(
            nn.Upsample(scale_factor = 2, mode = "nearest"),
            nn.Conv2d(32, 16, kernel_size = 3, padding = 1),
            nn.ReLU(),

            nn.Upsample(scale_factor = 2, mode = "nearest"),
            nn.Conv2d(16, 1, kernel_size = 3, padding = 1),
            nn.Sigmoid()
        )


    def encode(self, x):
        features = self.encoder(x)
        features = features.flatten(1)
        params = self.fc_params(features)
        mu, logvar = params.chunk(2, dim = 1)
        return mu, logvar

    def decode(self, z):
        features = self.fc_decode(z)
        features = features.reshape(z.size(0), 32, 7, 7)
        return self.decoder(features)                

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        noise = torch.randn_like(mu)
        z = mu + std * noise
        return z

if __name__ == "__main__":
    model = VAE()
    images = torch.rand(4, 1, 28, 28)
    mu, logvar = model.encode(images)
    z = model.reparameterize(mu, logvar)
    print(z.shape, model.decode(z).shape)
    reconstruction = model.decode(z)
    print(reconstruction.shape)
    print(reconstruction.min().item(), reconstruction.max().item())

