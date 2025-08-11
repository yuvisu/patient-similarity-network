from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
from multimodal_graph_constructor import MultiModalGraphConstructor
from data_augmentation import multimodal_data_augmentation, final_contrastive_loss

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


class PatientSimilarityModel(nn.Module):
    def __init__(
        self, modality_dims, gcn_dim=64, mlp_dim=32, graph_heads=4,
        prob_m1=0.05, prob_m2=0.08, prob_m3=0.03, prob_m4=0.08, prob_edge=0.15,
        tau=0.5, alpha=0.5, beta=0.4, dropout=0.4, theta=0.5
    ):
        super().__init__()
        self.modality_dims = modality_dims
        self.prob_m1 = prob_m1
        self.prob_m2 = prob_m2
        self.prob_m3 = prob_m3
        self.prob_m4 = prob_m4
        self.prob_edge = prob_edge
        self.tau = tau
        self.alpha = alpha
        self.beta = beta
        self.gcn_dim = gcn_dim
        self.theta = theta

        self.modality_transforms = nn.ModuleDict({
                "m1_transform": nn.Linear(modality_dims["m1_dim"], gcn_dim), "m2_transform": nn.Linear(modality_dims["m2_dim"], gcn_dim),
                "m3_transform": nn.Linear(modality_dims["m3_dim"], gcn_dim), "m4_transform": nn.Linear(modality_dims["m4_dim"], gcn_dim),
        })

        self.graph_constructor = MultiModalGraphConstructor(
            modality_dims={"m1_dim": gcn_dim, "m2_dim": gcn_dim, "m3_dim": gcn_dim, "m4_dim": gcn_dim}, num_heads=graph_heads, dropout=dropout,
        )

        self.modality_gcns = nn.ModuleDict({
                "m1_gcn": GCNConv(gcn_dim, gcn_dim), "m2_gcn": GCNConv(gcn_dim, gcn_dim), "m3_gcn": GCNConv(gcn_dim, gcn_dim), "m4_gcn": GCNConv(gcn_dim, gcn_dim),
        })

        self.fusion_alpha = nn.ModuleDict({
                "m1_alpha": nn.Linear(gcn_dim, 1), "m2_alpha": nn.Linear(gcn_dim, 1), "m3_alpha": nn.Linear(gcn_dim, 1), "m4_alpha": nn.Linear(gcn_dim, 1),
        })
        self.fusion_beta = nn.ModuleDict({
                "m1_beta": nn.Linear(gcn_dim, 1), "m2_beta": nn.Linear(gcn_dim, 1), "m3_beta": nn.Linear(gcn_dim, 1), "m4_beta": nn.Linear(gcn_dim, 1),
        })
        self.total_representation_dim = gcn_dim * 4
        self.mlp_projection = nn.Linear(self.total_representation_dim, mlp_dim)
        self.impute_m1 = nn.Linear(gcn_dim, modality_dims["m1_dim"])  
        self.impute_m2 = nn.Linear(gcn_dim, modality_dims["m2_dim"])  
        self.impute_m3 = nn.Linear(gcn_dim, modality_dims["m3_dim"])  
        self.impute_m4 = nn.Linear(gcn_dim, modality_dims["m4_dim"])  

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, m1, m2, m3, m4):  
        B = m1.size(0)

        mask_m1 = ~torch.isnan(m1)
        mask_m2 = ~torch.isnan(m2)
        mask_m3 = ~torch.isnan(m3)
        mask_m4 = ~torch.isnan(m4)

        m1 = self.dropout(m1)
        m2 = self.dropout(m2)
        m3 = self.dropout(m3)
        m4 = self.dropout(m4)

        m3_safe = torch.where(torch.isnan(m3), torch.zeros_like(m3), m3)
        h_m1 = F.relu(self.modality_transforms["m1_transform"](m1))
        h_m2 = F.relu(self.modality_transforms["m2_transform"](m2))
        h_m3 = F.relu(self.modality_transforms["m3_transform"](m3_safe))
        h_m4 = F.relu(self.modality_transforms["m4_transform"](m4))

        combined_similarity, modality_adjs = self.graph_constructor(
            h_m1, h_m2, h_m3, h_m4,
            mask_m1=mask_m1, mask_m2=mask_m2, mask_m3=mask_m3, mask_m4=mask_m4,
        )

        A = (combined_similarity >= self.theta).float()
        A = A - torch.diag_embed(A.diag())
        edge_index = A.nonzero(as_tuple=False).t().contiguous()
        m1_aug, m2_aug, m3_aug, m4_aug, A_aug, training_masks = multimodal_data_augmentation(
            m1, m2, m3, m4, A, self.prob_m1, self.prob_m2, self.prob_m3, self.prob_m4, self.prob_edge
        )

        m3_aug_safe = torch.where(torch.isnan(m3_aug), torch.zeros_like(m3_aug), m3_aug)
        h_m1_aug = F.relu(self.modality_transforms["m1_transform"](m1_aug))
        h_m2_aug = F.relu(self.modality_transforms["m2_transform"](m2_aug))
        h_m3_aug = F.relu(self.modality_transforms["m3_transform"](m3_aug_safe))
        h_m4_aug = F.relu(self.modality_transforms["m4_transform"](m4_aug))
        edge_index_aug = A_aug.nonzero(as_tuple=False).t().contiguous()
        h_hat_m1, h_hat_m2, h_hat_m3, h_hat_m4 = self.apply_gcn_layers(h_m1, h_m2, h_m3, h_m4, edge_index)
        h_hat_m1_aug, h_hat_m2_aug, h_hat_m3_aug, h_hat_m4_aug = self.apply_gcn_layers(
            h_m1_aug, h_m2_aug, h_m3_aug, h_m4_aug, edge_index_aug
        )

        final_m1, final_m2, final_m3, final_m4 = self.adaptive_fusion(
            h_m1, h_m2, h_m3, h_m4, h_hat_m1, h_hat_m2, h_hat_m3, h_hat_m4, m1, m2, m3, m4
        )
        final_m1_aug, final_m2_aug, final_m3_aug, final_m4_aug = self.adaptive_fusion(
            h_m1_aug, h_m2_aug, h_m3_aug, h_m4_aug, h_hat_m1_aug, h_hat_m2_aug, h_hat_m3_aug, h_hat_m4_aug, m1_aug, m2_aug, m3_aug, m4_aug
        )
        patient_repr_orig = torch.cat([final_m1, final_m2, final_m3, final_m4], dim=1)
        patient_repr_aug = torch.cat([final_m1_aug, final_m2_aug, final_m3_aug, final_m4_aug], dim=1)
        z_proj_orig = self.mlp_projection(patient_repr_orig)
        z_proj_aug = self.mlp_projection(patient_repr_aug)

        loss_cl = final_contrastive_loss(
            self.alpha, self.beta, z_proj_orig, z_proj_aug, A, A_aug, self.tau, hidden_norm=True
        )
        imputed_modalities = {
            "m1": self.impute_m1(final_m1), "m2": self.impute_m2(final_m2), "m3": self.impute_m3(final_m3), "m4": self.impute_m4(final_m4),
        }
        return patient_repr_orig, imputed_modalities, loss_cl, training_masks

    def apply_gcn_layers(self, h_m1, h_m2, h_m3, h_m4, edge_index):
        if edge_index.numel() > 0:
            h_hat_m1 = self.modality_gcns["m1_gcn"](h_m1, edge_index)
            h_hat_m2 = self.modality_gcns["m2_gcn"](h_m2, edge_index)
            h_hat_m3 = self.modality_gcns["m3_gcn"](h_m3, edge_index)
            h_hat_m4 = self.modality_gcns["m4_gcn"](h_m4, edge_index)
        else: h_hat_m1, h_hat_m2, h_hat_m3, h_hat_m4 = h_m1, h_m2, h_m3, h_m4
        return h_hat_m1, h_hat_m2, h_hat_m3, h_hat_m4

    def adaptive_fusion(
        self, h_m1, h_m2, h_m3, h_m4, h_hat_m1, h_hat_m2, h_hat_m3, h_hat_m4, orig_m1, orig_m2, orig_m3, orig_m4,
    ):
        alpha_m1 = torch.sigmoid(self.fusion_alpha["m1_alpha"](h_m1))
        alpha_m2 = torch.sigmoid(self.fusion_alpha["m2_alpha"](h_m2))
        alpha_m3 = torch.sigmoid(self.fusion_alpha["m3_alpha"](h_m3))
        alpha_m4 = torch.sigmoid(self.fusion_alpha["m4_alpha"](h_m4))

        beta_m1 = torch.sigmoid(self.fusion_beta["m1_beta"](h_hat_m1))
        beta_m2 = torch.sigmoid(self.fusion_beta["m2_beta"](h_hat_m2))
        beta_m3 = torch.sigmoid(self.fusion_beta["m3_beta"](h_hat_m3))
        beta_m4 = torch.sigmoid(self.fusion_beta["m4_beta"](h_hat_m4))

        m1_has = ~torch.isnan(orig_m1).all(dim=1, keepdim=True)
        m2_has = ~torch.isnan(orig_m2).all(dim=1, keepdim=True)
        m3_has = ~torch.isnan(orig_m3).all(dim=1, keepdim=True)
        m4_has = ~torch.isnan(orig_m4).all(dim=1, keepdim=True)

        final_m1 = torch.where(m1_has, alpha_m1 * h_m1 + beta_m1 * h_hat_m1, h_hat_m1)
        final_m2 = torch.where(m2_has, alpha_m2 * h_m2 + beta_m2 * h_hat_m2, h_hat_m2)
        final_m3 = torch.where(m3_has, alpha_m3 * h_m3 + beta_m3 * h_hat_m3, h_hat_m3)
        final_m4 = torch.where(m4_has, alpha_m4 * h_m4 + beta_m4 * h_hat_m4, h_hat_m4)

        return final_m1, final_m2, final_m3, final_m4


def compute_imputation_loss(original_modalities, imputed_modalities, training_masks):
    N = original_modalities["m1"].size(0)
    total_loss = 0.0
    total_masked_elements = 0
    
    for modality in ['m1', 'm2', 'm3', 'm4']:
        x_orig = original_modalities[modality]
        x_imputed = imputed_modalities[modality]
        R_mask = training_masks[f'{modality}_mask']
        if modality in ['m2', 'm4']:
            x_imputed = torch.sigmoid(x_imputed)
        valid_mask = ~torch.isnan(x_orig)
        R_mask = R_mask * valid_mask.float()
        masked_count = R_mask.sum().item()
        total_masked_elements += masked_count
        if masked_count == 0: continue
        x_orig_safe = torch.where(torch.isnan(x_orig), torch.zeros_like(x_orig), x_orig)   # Replace NaNs in original with zeros
        masked_orig = x_orig_safe * R_mask
        masked_imputed = x_imputed * R_mask
        loss = torch.abs(masked_imputed - masked_orig).sum()
        total_loss += loss

    if total_masked_elements == 0:
        return torch.tensor(0.0, device=original_modalities["m1"].device, requires_grad=True)    
    total_loss = total_loss / N
    return total_loss


def joint_loss(imputation_loss, contrastive_loss, lambda_imp=0.8):
    return contrastive_loss + lambda_imp * imputation_loss