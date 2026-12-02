"""Apply the frozen modality-specific SGPE settings without changing artifact files."""
import math


def configure(model, multiplier, visual_open):
    import torch
    if not math.isfinite(multiplier) or multiplier <= 0:
        raise ValueError("Invalid SGPE multiplier")
    controller = model._prmu_gated_edit_controller
    if getattr(controller, "_release_configured", False):
        raise ValueError("SGPE settings already applied")
    controller.deltas = {name: delta * multiplier for name, delta in controller.deltas.items()}
    if visual_open:
        original = controller._compute_gates

        def compute(module_name, hidden):
            raw = original(module_name, hidden)
            if len(controller.prompt_modalities) != hidden.shape[0]:
                raise ValueError("Missing modality information")
            mask = torch.tensor([m == "visual" for m in controller.prompt_modalities], device=raw.device)
            return torch.where(mask, torch.ones_like(raw), raw)

        controller._compute_gates = compute
    controller._release_configured = True
