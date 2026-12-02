"""Multi-task objectives for lane segmentation, instance learning and defogging."""

import torch
from torch.nn import functional as F

from ..models.layers import resize


def binary_terms(logits, truth, positive_weight=1.0):
    logits, truth = logits.float(), truth.float()
    bce = F.binary_cross_entropy_with_logits(
        logits, truth, pos_weight=logits.new_tensor(positive_weight)
    )
    probability = logits.sigmoid()
    axes = (-2, -1)
    intersection = (probability * truth).sum(dim=axes)
    total = probability.sum(dim=axes) + truth.sum(dim=axes)
    dice = (1 - (2 * intersection + 1e-5) / (total + 1e-5)).mean()
    iou = (1 - (intersection + 1e-5) / (total - intersection + 1e-5)).mean()
    return bce + dice, iou


def discriminative(embeddings, ids, delta_near=0.4, delta_far=1.25):
    terms = []
    for features, labels in zip(embeddings.float(), ids):
        foreground = labels > 0
        if not foreground.any():
            continue
        values = features[:, foreground].T
        unique, index, counts = labels[foreground].unique(return_inverse=True, return_counts=True)
        labels_one_hot = F.one_hot(index, len(unique)).to(values.dtype)
        means = labels_one_hot.T @ values / counts.unsqueeze(-1)
        radii = torch.linalg.vector_norm(values - means[index], dim=-1)
        compact = (labels_one_hot.T @ (radii - delta_near).clamp_min(0).square() / counts).mean()
        if len(unique) > 1:
            left, right = torch.triu_indices(
                len(unique), len(unique), offset=1, device=means.device
            )
            distances = torch.linalg.vector_norm(means[left] - means[right], dim=-1)
            separation = (2 * delta_far - distances).clamp_min(0).square().mean()
        else:
            separation = values.sum() * 0
        regularizer = torch.linalg.vector_norm(means, dim=-1).mean()
        terms.append(compact + separation + 0.001 * regularizer)
    return torch.stack(terms).mean() if terms else embeddings.sum() * 0


def restoration(outputs, batch):
    image = batch["image"].float()
    enhanced = outputs["enhanced"].float()
    t, airlight = outputs["transmission"].float(), outputs["airlight"].float()
    reprojected = outputs["recovered"].float() * t + airlight * (1 - t)
    reprojection = F.l1_loss(reprojected, image)
    smoothness = (t[..., 1:, :] - t[..., :-1, :]).abs().mean()
    smoothness = smoothness + (t[..., :, 1:] - t[..., :, :-1]).abs().mean()
    paired = batch["paired"]
    synthetic = batch["synthetic"]
    loss = 0.05 * reprojection + 0.025 * smoothness
    if paired.any():
        clean = batch["clean"][paired].float()
        estimated = enhanced[paired]
        loss = loss + F.l1_loss(estimated, clean)
        loss = loss + 0.25 * F.l1_loss(
            estimated[..., 1:, :] - estimated[..., :-1, :], clean[..., 1:, :] - clean[..., :-1, :]
        )
    if synthetic.any():
        target_t = batch["transmission"][synthetic].float()
        loss = loss + 0.3 * F.l1_loss(t[synthetic], target_t)
        loss = loss + 0.1 * F.l1_loss(airlight[synthetic], batch["airlight"][synthetic].float())
        loss = loss + 0.1 * F.l1_loss(outputs["fog_gate"][synthetic].float(), 1 - target_t)
    return loss


def criterion(outputs, batch, config):
    fields = {}
    if config.phase == "joint":
        ids = batch["instances"]
        truth = (ids > 0).unsqueeze(1)
        shape = truth.shape[-2:]
        seg, iou = binary_terms(
            resize(outputs["logits"], shape), truth, config.foreground_positive_weight
        )
        center, _ = binary_terms(
            resize(outputs["center_logits"], shape), batch["center"].unsqueeze(1)
        )
        embedding_shape = outputs["embeddings"].shape[-2:]
        embed_ids = F.adaptive_max_pool2d(ids.float().unsqueeze(1), embedding_shape)[:, 0].long()
        emb = discriminative(outputs["embeddings"], embed_ids)
        fields = {
            "segmentation": config.detection_weight * (seg + 0.25 * center),
            "instance": config.embedding_weight * emb,
            "iou": config.iou_weight * iou,
        }
        if "lane_priors" in outputs:
            foreground = resize(outputs["lane_priors"].amax(dim=1, keepdim=True), shape)
            fields["proposal"] = 0.15 * F.binary_cross_entropy(
                foreground.float().clamp(1e-5, 1 - 1e-5), truth.float()
            )
        if "structure" in outputs:
            fields["structure"] = 0.05 * outputs["structure"]
    if "transmission" in outputs:
        weight = 1.0 if config.phase == "defog" else config.restoration_weight
        fields["restoration"] = weight * restoration(outputs, batch)
    if not fields:
        raise ValueError("The configured phase has no trainable objective")
    return sum(fields.values()), fields
