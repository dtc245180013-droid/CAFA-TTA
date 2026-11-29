"""SAR: Sharpness-Aware and Reliable Entropy Minimization (Niu et al., ICLR 2023).

Adapted to match CAFA-TTA's BatchNorm-affine adaptation interface.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SARAdapter:
    """Reliable entropy filtering + sharpness-aware BN-affine optimization."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-4,
        entropy_margin: float = 0.4,
        rho: float = 0.05,
        reset_constant: float = 0.2,
    ):
        self.model = model
        self.entropy_margin = entropy_margin
        self.rho = rho
        self.reset_constant = reset_constant
        self.ema_entropy: float | None = None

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
            raise RuntimeError("No BatchNorm affine parameters found for SAR")

        self.params = params
        self.initial_state = [p.detach().clone() for p in params]
        self.optimizer = torch.optim.SGD(params, lr=lr, momentum=0.9)

    def _reset_to_source(self):
        with torch.no_grad():
            for p, p0 in zip(self.params, self.initial_state):
                p.copy_(p0)
        self.ema_entropy = None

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

        reliable = ent < self.entropy_margin
        selected = int(reliable.sum().item())
        if selected < 2:
            return {"updated": False, "selected": selected, "loss": 0.0}

        loss_1 = ent[reliable].mean()
        if not torch.isfinite(loss_1):
            return {"updated": False, "selected": selected, "loss": 0.0}
        loss_1.backward()

        # SAM Step 1: compute perturbation e_w
        grad_norm = torch.norm(
            torch.stack([p.grad.norm(p=2) for p in self.params if p.grad is not None]),
            p=2,
        )
        if grad_norm < 1e-12 or not torch.isfinite(grad_norm):
            self.optimizer.zero_grad(set_to_none=True)
            return {"updated": False, "selected": selected, "loss": 0.0}

        scale = self.rho / grad_norm
        eps_list = []
        with torch.no_grad():
            for p in self.params:
                if p.grad is not None:
                    e_w = p.grad * scale
                    p.add_(e_w)
                    eps_list.append(e_w)
                else:
                    eps_list.append(None)

        # SAM Step 2: gradient at perturbed weights
        self.optimizer.zero_grad(set_to_none=True)
        out_2 = self.model(images)
        logits_2 = out_2[1] if isinstance(out_2, tuple) else out_2
        probs_2 = F.softmax(logits_2, dim=1)
        log_probs_2 = F.log_softmax(logits_2, dim=1)
        ent_2 = -(probs_2 * log_probs_2).sum(dim=1) / math.log(num_classes)
        loss_2 = ent_2[reliable].mean()

        if not torch.isfinite(loss_2):
            with torch.no_grad():
                for p, e_w in zip(self.params, eps_list):
                    if e_w is not None:
                        p.sub_(e_w)
            self.optimizer.zero_grad(set_to_none=True)
            return {"updated": False, "selected": selected, "loss": 0.0}

        loss_2.backward()
        with torch.no_grad():
            for p, e_w in zip(self.params, eps_list):
                if e_w is not None:
                    p.sub_(e_w)

        torch.nn.utils.clip_grad_norm_(self.params, max_norm=1.0)
        self.optimizer.step()

        # Collapse monitor (EMA entropy)
        ent_val = float(loss_2.detach().item())
        self.ema_entropy = ent_val if self.ema_entropy is None else 0.9 * self.ema_entropy + 0.1 * ent_val
        if self.ema_entropy < self.reset_constant * 0.1:
            self._reset_to_source()

        return {"updated": True, "selected": selected, "loss": ent_val}
