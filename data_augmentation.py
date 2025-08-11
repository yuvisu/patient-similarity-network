import torch
import torch.nn.functional as F


def multimodal_data_augmentation(m1, m2, m3, m4, adj, prob_m1=0.1, prob_m2=0.1, prob_m3=0.1, prob_m4=0.1, prob_edge=0.5):
    device = m1.device

    m1_mask = torch.bernoulli(torch.ones_like(m1) * (1 - prob_m1))
    m1_aug = m1 * m1_mask
    mask_m2 = torch.bernoulli(torch.ones_like(m2) * (1 - prob_m2))
    m2_aug = m2 * mask_m2

    # M3 (Labs): Only valid values are eligible for masking
    valid_m3 = ~torch.isnan(m3)
    mask_m3_candidate = torch.bernoulli(torch.ones_like(m3) * (1 - prob_m3))
    mask_m3 = torch.where(valid_m3, mask_m3_candidate, torch.ones_like(m3))
    m3_aug = m3 * mask_m3
    # Represent newly hidden lab values as NaN
    m3_aug = torch.where(mask_m3 == 0, torch.tensor(float("nan"), device=device), m3_aug)

    mask_m4 = torch.bernoulli(torch.ones_like(m4) * (1 - prob_m4))
    m4_aug = m4 * mask_m4

    # Build R^m masks (1 = hidden) expected by the imputation loss
    R_m1 = 1 - m1_mask
    R_m2 = 1 - mask_m2
    R_m3 = 1 - mask_m3  # remains 0 on original NaNs
    R_m4 = 1 - mask_m4

    mask_edges = torch.bernoulli(torch.ones_like(adj) * (1 - prob_edge))
    mask_edges = torch.triu(mask_edges, diagonal=1)
    mask_edges = mask_edges + mask_edges.transpose(0, 1)
    adj_aug = (adj * mask_edges).clamp_max(1.0)
    adj_aug = adj_aug - torch.diag_embed(adj_aug.diag())
    augmentation_masks = {"m1_mask": R_m1, "m2_mask": R_m2, "m3_mask": R_m3, "m4_mask": R_m4, "edge_mask": mask_edges,}

    return m1_aug, m2_aug, m3_aug, m4_aug, adj_aug, augmentation_masks


def contrastive_similarity(z1, z2, hidden_norm=True):
    if hidden_norm:
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)
    return torch.mm(z1, z2.transpose(0, 1))


def contrastive_loss(z_orig, z_aug, adj_orig, adj_aug, tau=0.5, hidden_norm=True):
    eps = 1e-8
    f = lambda x: torch.exp(x / tau)
    S_oo = f(contrastive_similarity(z_orig, z_orig, hidden_norm))  # intra-view (Original-Original)
    S_oa = f(contrastive_similarity(z_orig, z_aug, hidden_norm))   # cross-view (Original-Augmented)

    if torch.isnan(S_oo).any() or torch.isnan(S_oa).any():
        return torch.tensor(0.0, device=z_orig.device, requires_grad=True)

    # Positives per anchor
    pos_self = S_oa.diag()                             # same node across views
    pos_neigh_oo = (S_oo * adj_orig).sum(dim=1)        # neighbors in original
    pos_neigh_oa = (S_oa * adj_aug).sum(dim=1)         # neighbors in augmented
    pos_sum = pos_self + pos_neigh_oo + pos_neigh_oa

    denom = S_oo.sum(dim=1) + S_oa.sum(dim=1) - S_oo.diag()
    pos_sum = torch.clamp(pos_sum + eps, min=eps)
    denom = torch.clamp(denom + eps, min=eps)
    ratio = torch.clamp(pos_sum / denom, min=eps, max=1.0)
    num_pos = 1 + adj_orig.sum(dim=1) + adj_aug.sum(dim=1)
    num_pos = torch.clamp(num_pos, min=1.0)
    log_term = torch.log(ratio) / num_pos
    if torch.isnan(log_term).any():
        return torch.tensor(0.0, device=z_orig.device, requires_grad=True)

    return -log_term.mean()


def final_contrastive_loss(alpha, beta, z_orig, z_aug, adj_orig, adj_aug, tau=0.5, hidden_norm=True):
    L_oa = contrastive_loss(z_orig, z_aug, adj_orig, adj_aug, tau, hidden_norm)
    L_ao = contrastive_loss(z_aug, z_orig, adj_aug, adj_orig, tau, hidden_norm)
    return alpha * L_oa + beta * L_ao