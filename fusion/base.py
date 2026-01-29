import torch

class FusionBase:
    def __init__(self, models=None, device=None):
        """
        Fusion Strategy Base Class
        - models: List of source models (Optional)
        - device: Computation device
        """
        self.models = models if models is not None else []
        self.device = device if device is not None else ('cuda' if torch.cuda.is_available() else 'cpu')

    def get_aggregated_grad(self, x, y, attack_instance):
        """
        x: Input Image
        y: True Label
        attack_instance: Helper object to call get_grad_from_model
        """
        raise NotImplementedError

# [호환성 유지] 기존 코드(GCRA)가 BaseFusion을 찾아도 문제 없게 별칭(Alias) 설정
BaseFusion = FusionBase