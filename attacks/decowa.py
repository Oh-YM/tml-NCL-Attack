import torch
import torch.nn.functional as F
from .base import BaseAttack

# --- TPS Helper Classes (Provided in decowa.py) ---
def K_matrix(X, Y):
    eps = 1e-9
    D2 = torch.pow(X[:, :, None, :] - Y[:, None, :, :], 2).sum(-1)
    K = D2 * torch.log(D2 + eps)
    return K

def P_matrix(X):
    n, k = X.shape[:2]
    device = X.device
    P = torch.ones(n, k, 3, device=device)
    P[:, :, 1:] = X
    return P

class TPS_coeffs(torch.nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, X, Y):
        n, k = X.shape[:2]
        device = X.device
        Z = torch.zeros(1, k + 3, 2, device=device)
        P = torch.ones(n, k, 3, device=device)
        L = torch.zeros(n, k + 3, k + 3, device=device)
        K = K_matrix(X, X)
        P[:, :, 1:] = X
        Z[:, :k, :] = Y
        L[:, :k, :k] = K
        L[:, :k, k:] = P
        L[:, k:, :k] = P.permute(0, 2, 1)
        Q = torch.linalg.solve(L, Z)
        return Q[:, :k], Q[:, k:]

class TPS(torch.nn.Module):
    def __init__(self, size=(224, 224), device=None): # ImageNet Size
        super().__init__()
        h, w = size
        self.size = size
        self.device = device
        self.tps = TPS_coeffs()
        grid = torch.ones(1, h, w, 2, device=device)
        grid[:, :, :, 0] = torch.linspace(-1, 1, w)
        grid[:, :, :, 1] = torch.linspace(-1, 1, h)[..., None]
        self.grid = grid.view(-1, h * w, 2)
        self.method = 'DECOWA'

    def forward(self, X, Y):
        h, w = self.size
        W, A = self.tps(X, Y)
        U = K_matrix(self.grid, X)
        P = P_matrix(self.grid)
        grid = P @ A + U @ W
        return grid.view(-1, h, w, 2)

def grid_points_2d(width, height, device):
    xx, yy = torch.meshgrid(
        [torch.linspace(-1.0, 1.0, height, device=device),
         torch.linspace(-1.0, 1.0, width, device=device)], indexing='ij')
    return torch.stack([yy, xx], dim=-1).contiguous().view(-1, 2)

def noisy_grid(width, height, noise_map, device):
    grid = grid_points_2d(width, height, device)
    mod = torch.zeros([height, width, 2], device=device)
    mod[1:height - 1, 1:width - 1, :] = noise_map
    return grid + mod.reshape(-1, 2)

# --- Main Attack Class ---
class DeCowA(BaseAttack):
    def __init__(self, fusion, eps=16/255, alpha=1.6/255, steps=10, decay=1.0, 
                 mesh_width=3, mesh_height=3, rho=0.01, num_warping=20, noise_scale=2, **kwargs):
        super().__init__(fusion, eps=eps, alpha=alpha, steps=steps, decay=decay)
        self.mesh_width = mesh_width
        self.mesh_height = mesh_height
        self.rho = rho
        self.num_warping = num_warping
        self.noise_scale = noise_scale

    def vwt(self, x, noise_map):
        n, c, h, w = x.size() # (Batch, C, H, W)
        X = grid_points_2d(self.mesh_width, self.mesh_height, self.device)
        Y = noisy_grid(self.mesh_width, self.mesh_height, noise_map, self.device)
        # TPS 사이즈는 현재 이미지 크기에 맞춤
        tpsb = TPS(size=(h, w), device=self.device) 
        warped_grid_b = tpsb(X[None, ...], Y[None, ...])
        warped_grid_b = warped_grid_b.repeat(x.shape[0], 1, 1, 1)
        vwt_x = torch.grid_sampler(x, warped_grid_b, align_corners=False)
        return vwt_x

    def update_noise_map(self, x, label, model):
        # Noise Map 최적화 (모델별로 다를 수 있으나, 여기선 현재 모델 기준)
        noise_map = (torch.rand([self.mesh_height - 2, self.mesh_width - 2, 2], device=self.device) - 0.5) * self.noise_scale
        noise_map.requires_grad = True
        
        # 1-step update
        vwt_x = self.vwt(x, noise_map)
        output = model(vwt_x)
        loss = F.cross_entropy(output, label)
        grad = torch.autograd.grad(loss, noise_map)[0]
        noise_map = noise_map.detach() - self.rho * grad
        return noise_map

    def get_grad_from_model(self, model, x, y):
        # 1. DPA
        backup = None
        if self.use_dpa: backup = self._augment_parameters(model)

        # 2. DeCowA Gradient Aggregation
        grad_acc = torch.zeros_like(x)
        
        # Warping Loop
        for _ in range(self.num_warping):
            x_curr = x.detach().clone()
            
            # Learn Noise Map specific to this model & input
            noise_map = self.update_noise_map(x_curr, y, model)
            
            # Apply Warping
            x_curr.requires_grad = True
            vwt_x = self.vwt(x_curr, noise_map)
            
            output = model(vwt_x)
            loss = F.cross_entropy(output, y)
            
            grad_acc += torch.autograd.grad(loss, x_curr)[0]

        grad = grad_acc / self.num_warping

        # 3. DPA Restore
        if self.use_dpa: self._restore_parameters(model, backup)
        return grad

    def run(self, x, y):
        # Standard loop with custom gradient
        x_adv = x.clone().detach()
        momentum = torch.zeros_like(x)
        for _ in range(self.steps):
            grad = self.fusion.get_aggregated_grad(x_adv, y, self)
            grad = grad / (grad.abs().mean(dim=(1,2,3), keepdim=True) + 1e-12)
            momentum = self.decay * momentum + grad
            x_adv = x_adv + self.alpha * momentum.sign()
            x_adv = torch.clamp(x_adv, x - self.eps, x + self.eps)
            x_adv = torch.clamp(x_adv, 0, 1)
        return x_adv