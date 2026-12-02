"""Runtime support for subject-relation gated LLaVA edits."""

from __future__ import annotations

import re
import unicodedata
from collections import defaultdict
from typing import Dict, List, Sequence


def normalize_gate_text(value: str) -> str:
    value = unicodedata.normalize("NFKC", str(value)).lower()
    value = re.sub(r"[^a-z0-9]+", " ", value)
    return " ".join(value.split())


def resolve_module(model, name: str):
    obj = model
    for chunk in name.split("."):
        obj = obj[int(chunk)] if chunk.isdigit() else getattr(obj, chunk)
    return obj


def token_contrastive_scores(
    hidden,
    target_prototypes,
    background_prototypes,
    prototype_top_k: int = 1,
    token_top_k: int = 2,
    query_window: int = 64,
):
    """Score prompts by target-token similarity above generic prompt similarity."""
    import torch.nn.functional as F

    if hidden.ndim != 3:
        raise ValueError(f"Expected [batch, sequence, dim] hidden states, got {hidden.shape}")
    if query_window > 0:
        hidden = hidden[:, -query_window:]
    queries = F.normalize(hidden.float(), dim=-1)
    target_prototypes = F.normalize(target_prototypes.float(), dim=-1).to(queries.device)
    background_prototypes = F.normalize(
        background_prototypes.float(), dim=-1
    ).to(queries.device)

    target_similarities = queries @ target_prototypes.T
    background_similarities = queries @ background_prototypes.T
    resolved_prototype_top_k = min(
        max(int(prototype_top_k), 1),
        target_similarities.shape[-1],
        background_similarities.shape[-1],
    )
    target_scores = target_similarities.topk(
        resolved_prototype_top_k, dim=-1
    ).values.mean(dim=-1)
    background_scores = background_similarities.topk(
        resolved_prototype_top_k, dim=-1
    ).values.mean(dim=-1)
    token_margins = target_scores - background_scores
    resolved_token_top_k = min(max(int(token_top_k), 1), token_margins.shape[-1])
    return token_margins.topk(resolved_token_top_k, dim=-1).values.mean(dim=-1)


class SubjectGatedWeightDeltaController:
    """Apply a v1 linear weight delta only to rows naming target subjects."""

    def __init__(self, model, payload: Dict):
        self.model = model
        self.subjects = [
            normalize_gate_text(subject)
            for subject in payload.get("subjects", [])
            if normalize_gate_text(subject)
        ]
        self.active_rows: List[bool] = []
        self.handles = []
        self.deltas = {}

        for weight_name, delta in payload.get("deltas", {}).items():
            if not str(weight_name).endswith(".weight"):
                raise ValueError(f"Expected a linear weight name, got {weight_name}")
            module_name = str(weight_name)[: -len(".weight")]
            module = resolve_module(model, module_name)
            self.deltas[module_name] = delta.float().cpu()
            self.handles.append(
                module.register_forward_hook(self._build_hook(module_name))
            )

    def prepare_prompts(self, prompts: Sequence[str]) -> None:
        normalized_prompts = [normalize_gate_text(prompt) for prompt in prompts]
        self.active_rows = [
            any(
                subject
                and re.search(rf"\b{re.escape(subject)}\b", prompt)
                for subject in self.subjects
            )
            for prompt in normalized_prompts
        ]

    def clear_prompts(self) -> None:
        self.active_rows = []

    def _build_hook(self, module_name: str):
        def hook(module, inputs, output):
            import torch
            import torch.nn.functional as F

            if not self.active_rows or not any(self.active_rows):
                return output
            hidden = inputs[0]
            if hidden.shape[0] != len(self.active_rows):
                return output
            active = torch.tensor(
                self.active_rows, dtype=torch.bool, device=hidden.device
            )
            if not active.any():
                return output
            delta = self.deltas[module_name].to(
                device=hidden.device, dtype=hidden.dtype
            )
            edited = output.clone()
            edited[active] = edited[active] + F.linear(hidden[active], delta)
            return edited

        return hook


class RepresentationGatedWeightDeltaController:
    """Apply a weight delta according to similarity to stored edit-key prototypes."""

    def __init__(self, model, payload: Dict):
        import torch

        self.model = model
        shared_threshold = float(payload.get("gate_threshold", 0.35))
        shared_top_k = max(int(payload.get("gate_top_k", 1)), 1)
        self.thresholds = {
            "text": float(payload.get("text_gate_threshold", shared_threshold)),
            "visual": float(payload.get("visual_gate_threshold", shared_threshold)),
        }
        self.top_ks = {
            "text": max(int(payload.get("text_gate_top_k", shared_top_k)), 1),
            "visual": max(int(payload.get("visual_gate_top_k", shared_top_k)), 1),
        }
        # Backward-compatible aliases used by existing evaluation logging.
        self.threshold = shared_threshold
        self.top_k = shared_top_k
        self.temperature = max(float(payload.get("gate_temperature", 0.05)), 1e-4)
        self.min_gate = max(float(payload.get("min_gate", 0.0)), 0.0)
        self.text_score_mode = str(payload.get("text_score_mode", "last_token"))
        self.text_query_window = max(int(payload.get("text_query_window", 64)), 0)
        self.text_token_top_k = max(int(payload.get("text_token_top_k", 2)), 1)
        self.handles = []
        self.deltas = {}
        self.prototypes = {}
        self.text_background_prototypes = {}
        self.gates_by_module = {}
        self.prompt_modalities: List[str] = []

        prototype_modules = payload.get("prototype_modules", {})
        for weight_name, delta in payload.get("deltas", {}).items():
            if not str(weight_name).endswith(".weight"):
                raise ValueError(f"Expected a linear weight name, got {weight_name}")
            module_name = str(weight_name)[: -len(".weight")]
            prototype_payload = prototype_modules.get(module_name, {})
            keys_by_modality = prototype_payload.get("keys_by_modality")
            if isinstance(keys_by_modality, dict):
                modality_prototypes = {}
                for modality in ("text", "visual"):
                    keys = keys_by_modality.get(modality)
                    if modality == "text" and self.text_score_mode == "token_contrastive":
                        keys = prototype_payload.get("text_target_keys", keys)
                    if keys is None or not isinstance(keys, torch.Tensor) or keys.ndim != 2:
                        raise ValueError(
                            "Representation-gated delta is missing 2D "
                            f"{modality} prototypes for {module_name}"
                        )
                    modality_prototypes[modality] = torch.nn.functional.normalize(
                        keys.float().cpu(), dim=1
                    )
            else:
                # Legacy artifacts pooled text and visual prototypes together.
                keys = prototype_payload.get("keys")
                if keys is None or not isinstance(keys, torch.Tensor) or keys.ndim != 2:
                    raise ValueError(
                        f"Representation-gated delta is missing 2D prototypes for {module_name}"
                    )
                normalized = torch.nn.functional.normalize(keys.float().cpu(), dim=1)
                modality_prototypes = {"text": normalized, "visual": normalized}
            if self.text_score_mode == "token_contrastive":
                background_keys = prototype_payload.get("text_background_keys")
                if (
                    background_keys is None
                    or not isinstance(background_keys, torch.Tensor)
                    or background_keys.ndim != 2
                ):
                    raise ValueError(
                        "Token-contrastive representation gate is missing 2D "
                        f"text background prototypes for {module_name}"
                    )
                self.text_background_prototypes[module_name] = (
                    torch.nn.functional.normalize(
                        background_keys.float().cpu(), dim=1
                    )
                )
            module = resolve_module(model, module_name)
            self.deltas[module_name] = delta.float().cpu()
            self.prototypes[module_name] = modality_prototypes
            self.handles.append(
                module.register_forward_hook(self._build_hook(module_name))
            )

    def prepare_prompts(self, prompts: Sequence[str]) -> None:
        # The actual gate is computed from the first model forward pass, where
        # the key representation already contains text and (when present) image context.
        self.gates_by_module = {}
        self.prompt_modalities = [
            "visual"
            if any(
                marker in str(prompt).lower()
                for marker in ("<image>", "image_pad", "vision_start", "<|image")
            )
            else "text"
            for prompt in prompts
        ]

    def clear_prompts(self) -> None:
        self.gates_by_module = {}
        self.prompt_modalities = []

    def _compute_gates(self, module_name: str, hidden):
        import torch
        import torch.nn.functional as F

        queries = F.normalize(hidden[:, -1].float(), dim=1)
        modalities = self.prompt_modalities
        if len(modalities) != queries.shape[0]:
            modalities = ["text"] * queries.shape[0]
        gates = torch.zeros(queries.shape[0], device=queries.device)
        for modality in ("text", "visual"):
            row_indexes = [
                index for index, row_modality in enumerate(modalities)
                if row_modality == modality
            ]
            if not row_indexes:
                continue
            rows = torch.tensor(row_indexes, device=queries.device)
            prototypes = self.prototypes[module_name][modality].to(queries.device)
            if modality == "text" and self.text_score_mode == "token_contrastive":
                scores = token_contrastive_scores(
                    hidden.index_select(0, rows),
                    prototypes,
                    self.text_background_prototypes[module_name],
                    prototype_top_k=self.top_ks[modality],
                    token_top_k=self.text_token_top_k,
                    query_window=self.text_query_window,
                )
            else:
                similarities = queries.index_select(0, rows) @ prototypes.T
                top_k = min(self.top_ks[modality], similarities.shape[1])
                scores = similarities.topk(top_k, dim=1).values.mean(dim=1)
            modality_gates = torch.sigmoid(
                (scores - self.thresholds[modality]) / self.temperature
            )
            gates.index_copy_(0, rows, modality_gates)
        if self.min_gate > 0:
            gates = torch.where(gates >= self.min_gate, gates, torch.zeros_like(gates))
        return gates

    def _build_hook(self, module_name: str):
        def hook(module, inputs, output):
            import torch.nn.functional as F

            if output.ndim != 3:
                return output
            hidden = inputs[0]
            gates = self.gates_by_module.get(module_name)
            if gates is None or gates.shape[0] != hidden.shape[0]:
                gates = self._compute_gates(module_name, hidden)
                self.gates_by_module[module_name] = gates.detach()
            if not gates.any():
                return output

            delta = self.deltas[module_name].to(
                device=hidden.device, dtype=hidden.dtype
            )
            update = F.linear(hidden, delta)
            return output + gates.to(output.dtype).view(-1, 1, 1) * update

        return hook


class SubjectRelationGateController:
    """Apply stored value changes only to prompts naming an edited subject."""

    def __init__(self, model, payload: Dict):
        import torch

        self.model = model
        self.temperature = max(float(payload.get("gate_temperature", 0.05)), 1e-4)
        self.threshold = float(payload.get("gate_threshold", 0.0))
        self.min_gate = float(payload.get("min_gate", 0.0))
        self.key_mean = payload.get("key_mean")
        self.entries_by_layer_subject = defaultdict(lambda: defaultdict(list))
        self.active_by_layer: Dict[str, List[List[Dict]]] = {}
        self.applied_layers = set()
        self.handles = []

        for entry in payload.get("entries", []):
            layer_name = str(entry["module"])
            subject_key = normalize_gate_text(entry["subject"])
            copied = dict(entry)
            copied["key"] = entry["key"].float().cpu()
            copied["value"] = entry["value"].float().cpu()
            self.entries_by_layer_subject[layer_name][subject_key].append(copied)

        for layer_name in self.entries_by_layer_subject:
            module = resolve_module(model, layer_name)
            self.handles.append(
                module.register_forward_hook(self._build_hook(layer_name))
            )

        if self.key_mean is not None:
            self.key_mean = self.key_mean.float().cpu()

    def prepare_prompts(self, prompts: Sequence[str]) -> None:
        normalized_prompts = [normalize_gate_text(prompt) for prompt in prompts]
        self.active_by_layer = {}
        for layer_name, subjects in self.entries_by_layer_subject.items():
            rows = []
            for prompt in normalized_prompts:
                matched = []
                for subject, entries in subjects.items():
                    if subject and re.search(rf"\b{re.escape(subject)}\b", prompt):
                        matched.extend(entries)
                rows.append(matched)
            self.active_by_layer[layer_name] = rows
        self.applied_layers = set()

    def clear_prompts(self) -> None:
        self.active_by_layer = {}
        self.applied_layers = set()

    def _build_hook(self, layer_name: str):
        def hook(module, inputs, output):
            import torch
            import torch.nn.functional as F

            active_rows = self.active_by_layer.get(layer_name)
            if layer_name in self.applied_layers or not active_rows:
                return output
            if not any(active_rows):
                self.applied_layers.add(layer_name)
                return output
            if output.ndim != 3 or len(active_rows) != output.shape[0]:
                return output

            self.applied_layers.add(layer_name)
            hidden = inputs[0]
            edited = output.clone()
            for row_index, entries in enumerate(active_rows):
                if not entries:
                    continue
                query = hidden[row_index, -1].float()
                if self.key_mean is not None:
                    query = query - self.key_mean.to(query.device)
                query = F.normalize(query, dim=0)
                keys = torch.stack(
                    [entry["key"].to(query.device) for entry in entries], dim=0
                )
                similarities = keys @ query
                best_index = int(similarities.argmax())
                best_similarity = similarities[best_index]
                gate = torch.sigmoid(
                    (best_similarity - self.threshold) / self.temperature
                )
                if self.min_gate > 0:
                    gate = torch.clamp(gate, min=self.min_gate)
                value = entries[best_index]["value"].to(
                    device=edited.device, dtype=edited.dtype
                )
                edited[row_index, -1] = edited[row_index, -1] + gate.to(
                    edited.dtype
                ) * value
            return edited

        return hook

    def mark_forward_complete(self) -> None:
        self.applied_layers.update(self.entries_by_layer_subject)


def install_subject_relation_gates(model, payload: Dict) -> SubjectRelationGateController:
    controller = SubjectRelationGateController(model, payload)
    model._prmu_gated_edit_controller = controller
    return controller


def install_subject_gated_weight_delta(
    model, payload: Dict
) -> SubjectGatedWeightDeltaController:
    controller = SubjectGatedWeightDeltaController(model, payload)
    model._prmu_gated_edit_controller = controller
    return controller


def install_representation_gated_weight_delta(
    model, payload: Dict
) -> RepresentationGatedWeightDeltaController:
    controller = RepresentationGatedWeightDeltaController(model, payload)
    model._prmu_gated_edit_controller = controller
    return controller


def prepare_gated_generation(model, prompts: Sequence[str]) -> None:
    controller = getattr(model, "_prmu_gated_edit_controller", None)
    if controller is not None:
        controller.prepare_prompts(prompts)


def finish_gated_generation(model) -> None:
    controller = getattr(model, "_prmu_gated_edit_controller", None)
    if controller is not None:
        controller.clear_prompts()
