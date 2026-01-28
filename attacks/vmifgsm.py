import torch
import torch.nn.functional as F
from .mifgsm import MIFGSM

class VMIFGSM(MIFGSM):
    def __init__(self, fusion, **kwargs):
        super().__init__(fusion, **kwargs)
        self.vmi_samples = 5
        self.vmi_beta = 1.5
    
    # ★ Override: VMI는 Gradient 구하는 방식 자체가 다름
    def get_grad_from_model(self, model, x, y):
        # 1. DPA Check
        backup = None
        if self.use_dpa: backup = self._augment_parameters(model)
        
        # 2. Variance Tuning Loop
        grad_acc = torch.zeros_like(x)
        for _ in range(self.vmi_samples):
            # 주변 이웃 샘플링
            noise = torch.randn_like(x) * (self.eps * self.vmi_beta)
            x_neighbor = (x + noise).detach(); x_neighbor.requires_grad = True
            
            output = model(x_neighbor) # VMI는 보통 DI 안 씀
            loss = F.cross_entropy(output, y)
            grad_acc += torch.autograd.grad(loss, x_neighbor)[0]
            
        grad = grad_acc / self.vmi_samples

        # 3. DPA Restore
        if self.use_dpa: self._restore_parameters(model, backup)
            
        return grad