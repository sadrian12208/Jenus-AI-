"""
Jenus AI — Custom Image Generation Model
A simple VAE (Variational Autoencoder) for generating small images.
"""
import torch
import torch.nn as nn

class ImageDecoder(nn.Module):
    def __init__(self, latent_dim, channels=3, size=64):
        super().__init__()
        self.size = size
        
        self.fc = nn.Linear(latent_dim, 128 * (size // 8) * (size // 8))
        
        self.conv = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.ConvTranspose2d(64, 32, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.ConvTranspose2d(32, channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh() # Output in range [-1, 1]
        )
        
    def forward(self, x):
        x = self.fc(x)
        x = x.view(-1, 128, self.size // 8, self.size // 8)
        x = self.conv(x)
        return x

class JenusImageModel(nn.Module):
    """
    Custom image generator.
    Baby state: outputs random colored noise
    Trained: generates actual images from text prompts
    """
    def __init__(self, text_dim=256, latent_dim=128, image_size=64):
        super().__init__()
        self.text_encoder = nn.Sequential(
            nn.Linear(text_dim, 256),
            nn.ReLU(),
            nn.Linear(256, latent_dim)
        )
        self.decoder = ImageDecoder(latent_dim, size=image_size)
    
    def forward(self, text_embedding):
        z = self.text_encoder(text_embedding)
        image = self.decoder(z)
        return image
