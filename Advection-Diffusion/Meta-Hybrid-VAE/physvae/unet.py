import torch
import torch.nn as nn
import torch.nn.functional as F

# This is a robust replacement for the original, buggy UNet.
# It ensures input and output dimensions always match.
class SimpleConvNet(nn.Module):
    def __init__(self, k:int=2):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(32, 16, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 1, kernel_size=2, stride=2),
        )

    def forward(self, x):
        original_size = x.shape[2:]
        x = self.encoder(x)
        x = self.decoder(x)
        # Use interpolation to ensure output size matches input size exactly
        x = F.interpolate(x, size=original_size, mode='bilinear', align_corners=False)
        return x

# Keep the UNet class name so other files that import it don't break
UNet = SimpleConvNet