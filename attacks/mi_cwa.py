import torch
import torch.nn.functional as F
from .base import AttackBase

class MICWA(AttackBase):
    """
    MI-CWA: Momentum Iterative with Carlini-Wagner Loss
    특징: CrossEntropy 대신 Logit Margin을 최대화하는 Loss 사용
    """
    def __init__(self, model, eps=16/255, alpha=1.6/255, steps=10, decay=1.0, kappa=0):
        super().__init__(model, eps, alpha, steps, decay)
        self.kappa = kappa

    def cw_loss(self, logits, labels):
        # Target Logits
        target_logits = logits.gather(1, labels.view(-1, 1)).squeeze(1)
        
        # Max of Other Logits
        # 정답 클래스를 제외하고 가장 큰 값 찾기
        one_hot = torch.zeros_like(logits).scatter(1, labels.view(-1, 1), 1)
        other_logits = logits - 1e10 * one_hot
        max_others = other_logits.max(dim=1)[0]
        
        # Untargeted Attack: Maximize (max_others - target)
        # 즉, 정답 확률은 낮추고 다른 확률은 높임
        loss = torch.clamp(max_others - target_logits, min=-self.kappa)
        return loss.mean()

    def forward(self, images, labels):
        images = images.clone().detach().to(self.device)
        labels = labels.clone().detach().to(self.device)
        x = images.clone().detach()
        momentum = torch.zeros_like(x)

        for _ in range(self.steps):
            x.requires_grad = True
            
            # Ensemble Logits
            logits_list = [m(x) for m in self.model]
            avg_logits = torch.mean(torch.stack(logits_list), dim=0)
            
            # Calculate CW Loss
            loss = self.cw_loss(avg_logits, labels)
            
            grad = torch.autograd.grad(loss, x)[0]
            
            # Normalize
            grad = grad / (torch.mean(torch.abs(grad), dim=(1,2,3), keepdim=True) + 1e-12)
            
            # Momentum
            momentum = self.decay * momentum + grad
            
            # Update
            x = x.detach() + self.alpha * momentum.sign()
            delta = torch.clamp(x - images, -self.eps, self.eps)
            x = torch.clamp(images + delta, 0, 1).detach()
            
        return x