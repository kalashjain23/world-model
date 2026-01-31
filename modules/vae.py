from torch import nn, Tensor
import torch


class VAE(nn.Module):
    def __init__(self):
        super().__init__()
        
        self.encoder_nn = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=32, kernel_size=4, stride=2), # 31 x 31 x 32
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=5, stride=2), # 14 x 14 x 64
            nn.ReLU(),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=4, stride=2), # 6 x 6 x 128
            nn.ReLU(),
            nn.Conv2d(in_channels=128, out_channels=256, kernel_size=4, stride=2), # 2 x 2 x 256
            nn.ReLU()
        )
        
        self.mean_dense = nn.Linear(in_features=1024, out_features=32)
        self.variance_dense = nn.Linear(in_features=1024, out_features=32)
        self.latent_dense = nn.Linear(in_features=32, out_features=1024)
        
        self.decoder_nn = nn.Sequential(
            nn.ConvTranspose2d(in_channels=1024, out_channels=128, kernel_size=5, stride=2), # 5 x 5 x 128
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=128, out_channels=64, kernel_size=5, stride=2), # 13 x 13 x 64
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=64, out_channels=32, kernel_size=6, stride=2), # 30 x 30 x 32
            nn.ReLU(),
            nn.ConvTranspose2d(in_channels=32, out_channels=3, kernel_size=6, stride=2), # 64 x 64 x 3
            nn.Sigmoid()
        )
        
    def forward(self, x: Tensor):
        # x is a tensor of size B x C x H x W
        x = self.encoder_nn(x)
        
        # x (B x 256 x 2 x 2)
        x = x.flatten(start_dim=1)
        
        # x (B x 1024)
        # mean, variance (B x 32)
        mean = self.mean_dense(x)
        log_variance = self.variance_dense(x)
        
        # epsilon: gaussian noise N(0, 1) {B x 32}
        epsilon = torch.randn(x.shape[0], 32)
        std = torch.exp(0.5 * log_variance)
        
        # z (B x 32)
        z: Tensor = mean + std * epsilon
        
        # latent (B x 1024)
        latent = self.latent_dense(z)
        latent = torch.reshape(latent, shape=(x.shape[0], latent.shape[-1], 1, 1))
        
        # reconstruction (B x C x H x W)
        reconstruction = self.decoder_nn(latent)
        
        return mean, log_variance, z, reconstruction
    