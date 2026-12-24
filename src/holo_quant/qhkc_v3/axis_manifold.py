"""AxisManifold: the project owner's neuron layer, designated on 2026-12-25 as the Vectron architecture to be
evaluated in stage E. The class below is the owner's code VERBATIM (only this docstring and the imports
are added). Analysis tool only: the physics packages must never import it.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

# =====================================================================
# ВЫСОКОСКОРОСТНОЙ 3-ОСЕВОЙ ГЕОМЕТРИЧЕСКИЙ СЛОЙ (AXIS-MANIFOLD 3D)
# =====================================================================
class AxisManifold(nn.Module):
    def __init__(self, in_features: int, out_features: int, name: str = "axis_manifold"):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.name = name
        
        bound = 1.0 / math.sqrt(in_features)
        
        self.P0 = nn.Parameter(torch.Tensor(out_features, in_features))
        self.P1 = nn.Parameter(torch.Tensor(out_features, in_features))
        self.P2 = nn.Parameter(torch.Tensor(out_features, in_features))
        
        self.w_long = nn.Parameter(torch.Tensor(out_features, in_features))
        self.b_long = nn.Parameter(torch.Tensor(out_features))
        
        self.n_base = nn.Parameter(torch.Tensor(out_features, in_features))
        self.n_aux = nn.ParameterList([
            nn.Parameter(torch.Tensor(out_features, in_features)) for _ in range(2)
        ])
        
        self.w_routers = nn.ParameterList([
            nn.Parameter(torch.Tensor(out_features, in_features)) for _ in range(2)
        ])
        self.b_routers = nn.ParameterList([
            nn.Parameter(torch.Tensor(out_features)) for _ in range(2)
        ])
        
        self.gain = nn.Parameter(torch.Tensor(out_features))
        self.bias = nn.Parameter(torch.Tensor(out_features))
        
        self.reset_parameters(bound)

    def reset_parameters(self, bound: float):
        scale = 0.20 * bound
        nn.init.uniform_(self.P0, -scale, scale)
        nn.init.uniform_(self.P1, -scale, scale)
        nn.init.uniform_(self.P2, -scale, scale)
        nn.init.uniform_(self.w_long, -scale, scale)
        nn.init.constant_(self.b_long, 0.0)
        
        nn.init.uniform_(self.n_base, -bound, bound)
        for aux in self.n_aux:
            nn.init.uniform_(aux, -bound, bound)
            
        for w_r, b_r in zip(self.w_routers, self.b_routers):
            nn.init.uniform_(w_r, -scale, scale)
            nn.init.constant_(b_r, 0.0)
            
        nn.init.constant_(self.gain, 1.0)
        nn.init.constant_(self.bias, 0.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n0 = self.n_base / (torch.norm(self.n_base, p=2, dim=-1, keepdim=True) + 1e-8)
        axes = [n0]
        current_basis = [n0]
        for idx, aux in enumerate(self.n_aux, 1):
            aux_proj = aux
            for base_axis in current_basis:
                dot = torch.sum(aux_proj * base_axis, dim=-1, keepdim=True)
                aux_proj = aux_proj - dot * base_axis
            ni = aux_proj / (torch.norm(aux_proj, p=2, dim=-1, keepdim=True) + 1e-8)
            current_basis.append(ni)
            axes.append(ni)
            
        proj_t = F.linear(x, self.w_long, self.b_long)
        t = torch.sigmoid(proj_t)
        
        thetas = [torch.tanh(F.linear(x, w_r, b_r)) * math.pi for w_r, b_r in zip(self.w_routers, self.b_routers)]
        cos_s = [torch.cos(th) for th in thetas]
        sin_s = [torch.sin(th) for th in thetas]
        
        proj_axes = [F.linear(x, ax) for ax in axes]
        
        prod_cos = 1.0
        for c in cos_s:
            prod_cos = prod_cos * c
            
        proj_x = proj_axes[0] * prod_cos
        for i in range(1, 3):
            term_factor = sin_s[i-1]
            for j in range(i, 2):
                term_factor = term_factor * cos_s[j]
            proj_x = proj_x + proj_axes[i] * term_factor
            
        A = self.P0 - 2.0 * self.P1 + self.P2
        B_coeff = 2.0 * (self.P1 - self.P0)
        C = self.P0
        
        K_A = torch.sum(A * n0, dim=-1)
        K_B = torch.sum(B_coeff * n0, dim=-1)
        K_C = torch.sum(C * n0, dim=-1)
        
        proj_B = (t ** 2) * K_A + t * K_B + K_C
        side = proj_x - proj_B
        activated_side = torch.tanh(side)
        
        total_energy = activated_side * self.gain + self.bias
        return total_energy
