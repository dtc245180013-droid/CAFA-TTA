"""EATA: Efficient Test-Time Model Adaptation without Forgetting (Niu et al., ICML 2022).

Adapted to match CAFA-TTA's BatchNorm-affine adaptation interface.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class EATAAdapter:
    """Reliable + non-redundant sample selection with weight-drift regularization."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        entropy_margin: float = 0.4,
        d_margin: float = 0.05,
        fisher_alpha: float = 1.0,
    ):
        self.model = model
        self.entropy_margin = entropy_margin
        self.d_margin = d_margin
        self.fisher_alpha = fisher_alpha
        self.current_model_probs: torch.Tensor | None = None

        self.model.requires_grad_(False)
        self.model.train()

        params = []
        for module in self.model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.track_running_stats = False
                module.running_mean = None
                module.running_var = None
                if module.affine:
                    module.weight.requires_grad_(True)
                    module.bias.requires_grad_(True)
                    params.extend([module.weight, module.bias])

        if not params:
            raise RuntimeError("No BatchNorm affine parameters found for EATA")

        self.params = params
        self.initial_params = [p.detach().clone() for p in params]
        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        self.model.train()
        out = self.model(images)
        return out[1] if isinstance(out, tuple) else out

    def adapt(self, images: torch.Tensor) -> dict:
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)

        out = self.model(images)
        logits = out[1] if isinstance(out, tuple) else out
        num_classes = logits.shape[1]
        probs = F.softmax(logits, dim=1)
        log_probs = F.log_softmax(logits, dim=1)
        ent = -(probs * log_probs).sum(dim=1) / math.log(num_classes)

        # 1. Reliability filter
        reliable_mask = ent < self.entropy_margin

        # 2. Non-redundancy filter via cosine similarity to EMA probability vector
        if self.current_model_probs is not None and reliable_mask.any():
            cos_sim = F.cosine_similarity(
                self.current_model_probs.unsqueeze(0),
                probs.detach(),
                dim=1,
            )
            non_redundant = cos_sim.abs() < (1.0 - self.d_margin)
            selected_mask = reliable_mask & non_redundant
        else:
            selected_mask = reliable_mask

        with torch.no_grad():
            if reliable_mask.any():
                mean_p = probs[reliable_mask].mean(dim=0)
                if self.current_model_probs is None:
                    self.current_model_probs = mean_p
                else:
                    self.current_model_probs = 0.9 * self.current_model_probs + 0.1 * mean_p

        selected = int(selected_mask.sum().item())
        if selected < 2:
            return {"updated": False, "selected": selected, "loss": 0.0}

        # Confidence-weighted entropy on selected samples
        coeff = torch.exp(-(ent[selected_mask].detach() - self.entropy_margin))
        loss_ent = (ent[selected_mask] * coeff).mean()

        # Anti-forgetting L2/Fisher-proxy regularization toward source BN affine parameters
        loss_reg = sum((p - p0).pow(2).sum() for p, p0 in zip(self.params, self.initial_params))
        total_loss = loss_ent + self.fisher_alpha * loss_reg

        if not torch.isfinite(total_loss):
            self.optimizer.zero_grad(set_to_none=True)
            return {"updated": False, "selected": selected, "loss": 0.0}

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.params, max_norm=1.0)
        self.optimizer.step()

        return {"updated": True, "selected": selected, "loss": float(total_loss.detach().item())}
