import torch
import torch.nn as nn
from torchvision import transforms

class NormalizationWrapper(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))
        self.resize = transforms.Resize((224, 224), antialias=True)

    def forward(self, x):
        return self.model((self.resize(x) - self.mean) / self.std)