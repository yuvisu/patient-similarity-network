import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def _clones(module, N):
    return nn.ModuleList([copy.deepcopy(module) for _ in range(N)])

class ModalitySpecificGraphConstructor(nn.Module):
    def __init__(self, input_dim, num_heads, dropout = 0.0):
        super().__init__()
        assert input_dim % num_heads == 0, f"input_dim {input_dim} not divisible by num_heads {num_heads}"

        self.num_heads = num_heads
        self.input_dim = input_dim
        self.d_k = input_dim // num_heads
        self.q_proj, self.k_proj = _clones(nn.Linear(input_dim, input_dim, bias=True), 2)
        self.Watt = nn.Linear(self.num_heads, 1, bias=False)
        self.dropout = nn.Dropout(p=dropout) if dropout and dropout > 0.0 else None

    @staticmethod
    def pairwise_overlap_mask(feature_mask):
        # Overlapping valid features between all pairs
        overlap_counts = feature_mask.float() @ feature_mask.float().T
        return (overlap_counts > 0).float()

    def forward(self, h, feature_mask):
        B, D = h.shape
        if feature_mask is None:
            feature_mask = torch.ones(B, D, dtype=torch.bool, device=h.device)
        Q = self.q_proj(h).view(B, self.num_heads, self.d_k)
        K = self.k_proj(h).view(B, self.num_heads, self.d_k)
        head_scores = []
        scale = 1.0 / math.sqrt(self.d_k)
        for i in range(self.num_heads):
            Qi = Q[:, i, :]
            Ki = K[:, i, :]
            Si = (Qi @ Ki.T) * scale
            head_scores.append(Si)
        scores = torch.stack(head_scores, dim=-1)

        pairwise_mask = self.pairwise_overlap_mask(feature_mask)
        scores = scores.masked_fill(pairwise_mask.unsqueeze(-1) == 0, float('-inf'))
        head_att = F.softmax(scores, dim=1)
        if torch.isnan(head_att).any():
            uniform = torch.full_like(head_att, 1.0 / B)
            head_att = torch.where(torch.isnan(head_att), uniform, head_att)

        if self.dropout is not None:
            head_att = self.dropout(head_att)
        sim = self.Watt(head_att).squeeze(-1)
        diag = torch.eye(B, device=h.device)
        sim = sim * (1.0 - diag)

        return sim


class MultiModalGraphConstructor(nn.Module):
    def __init__(self, modality_dims, num_heads = 4, dropout = 0.0):
        super().__init__()
        self.modality_dims = modality_dims
        def divisible_heads(d, max_heads):
            for h in range(min(max_heads, d), 0, -1):
                if d % h == 0:
                    return h
            return 1
        m1_heads = divisible_heads(modality_dims['m1_dim'], num_heads)
        m2_heads = divisible_heads(modality_dims['m2_dim'], num_heads)
        m3_heads = divisible_heads(modality_dims['m3_dim'], num_heads)
        m4_heads = divisible_heads(modality_dims['m4_dim'], num_heads)
        self.m1_constructor = ModalitySpecificGraphConstructor(modality_dims['m1_dim'], m1_heads, dropout)
        self.m2_constructor = ModalitySpecificGraphConstructor(modality_dims['m2_dim'], m2_heads, dropout)
        self.m3_constructor = ModalitySpecificGraphConstructor(modality_dims['m3_dim'], m3_heads, dropout)
        self.m4_constructor = ModalitySpecificGraphConstructor(modality_dims['m4_dim'], m4_heads, dropout)

    @staticmethod
    def pairwise_overlap_mask(feature_mask):
        overlap_counts = feature_mask.float() @ feature_mask.float().T
        return (overlap_counts > 0).float()

    def forward(self, h_m1, h_m2, h_m3, h_m4, mask_m1 = None, mask_m2 = None, mask_m3 = None, mask_m4 = None):
        B = h_m1.size(0)
        device = h_m1.device
        if mask_m1 is None: mask_m1 = torch.ones(B, self.modality_dims['m1_dim'], dtype=torch.bool, device=device)
        if mask_m2 is None: mask_m2 = torch.ones(B, self.modality_dims['m2_dim'], dtype=torch.bool, device=device)
        if mask_m3 is None: mask_m3 = torch.ones(B, self.modality_dims['m3_dim'], dtype=torch.bool, device=device)
        if mask_m4 is None: mask_m4 = torch.ones(B, self.modality_dims['m4_dim'], dtype=torch.bool, device=device)

        # Modality-specific graphs/similarities
        sim_m1 = self.m1_constructor(h_m1, mask_m1)
        sim_m2 = self.m2_constructor(h_m2, mask_m2)
        sim_m3 = self.m3_constructor(h_m3, mask_m3)
        sim_m4 = self.m4_constructor(h_m4, mask_m4)

        # Pairwise overlap masks
        M1 = self.pairwise_overlap_mask(mask_m1)
        M2 = self.pairwise_overlap_mask(mask_m2)
        M3 = self.pairwise_overlap_mask(mask_m3)
        M4 = self.pairwise_overlap_mask(mask_m4)

        # Mask similarities
        sim_m1 = sim_m1 * M1
        sim_m2 = sim_m2 * M2
        sim_m3 = sim_m3 * M3
        sim_m4 = sim_m4 * M4

        numerator = sim_m1 + sim_m2 + sim_m3 + sim_m4
        eps = 1e-8
        denominator = M1 + M2 + M3 + M4 + eps
        combined_similarity = numerator / denominator
        I = torch.eye(B, device=device)
        combined_similarity = combined_similarity * (1.0 - I)
        modality_info = {
            'm1_sim': sim_m1, 'm2_sim': sim_m2, 'm3_sim': sim_m3, 'm4_sim': sim_m4, 
            'm1_mask': M1, 'm2_mask': M2, 'm3_mask': M3, 'm4_mask': M4,
        }

        return combined_similarity, modality_info