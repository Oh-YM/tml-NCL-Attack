import torch
from .base import BaseFusion

class SimpleAvg(BaseFusion):
    def get_aggregated_grad(self, x, y, attack_instance):
        grads = [attack_instance.get_grad_from_model(m, x, y) for m in self.models]
        return torch.mean(torch.stack(grads), dim=0)