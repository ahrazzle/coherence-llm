"""Opt-in FP32 parameter accumulation for the existing recovery update law.

This is not a new optimizer: the caller still constructs the exact shaped
gradient and FP32 momentum/Adam update. State is local to one recovery call.
Rollback deliberately rebases masters to the restored stored weights; no
fractional update or momentum from a rejected path survives.
"""
from __future__ import annotations

import hashlib
import json
from typing import Mapping

import torch


def validate_update_masks(named_parameters, masks):
    if masks is None:
        return
    if not isinstance(masks, Mapping):
        raise TypeError("parameter_update_masks must be a mapping")
    params = dict(named_parameters)
    if set(masks) - set(params):
        raise ValueError("Update masks name unknown recovery targets")
    for name, mask in masks.items():
        if not isinstance(mask, torch.Tensor) or mask.dtype != torch.bool or mask.shape != params[name].shape:
            raise ValueError(f"Update mask must be a shape-matched boolean keep-mask: {name}")


class RecoveryParameterUpdates:
    """Own publication, mask conformance, and optional effective-update telemetry."""

    def __init__(self, named_parameters, *, precision="parameter", masks=None, record=False):
        if precision not in {"parameter", "fp32_master"}:
            raise ValueError("Unsupported recovery update precision")
        if type(record) is not bool:
            raise TypeError("record must be boolean")
        self.params = dict(named_parameters)
        validate_update_masks(self.params.items(), masks)
        if precision == "fp32_master" and any(p.dtype not in (torch.float16, torch.bfloat16, torch.float32) for p in self.params.values()):
            raise ValueError("FP32 master mode supports only FP16, BF16, and FP32 parameters")
        self.precision = precision
        self.record = record
        self.masks = {name: mask.detach().to(self.params[name].device).clone() for name, mask in (masks or {}).items()}
        self.master = ({name: p.detach().float().clone() for name, p in self.params.items()}
                       if precision == "fp32_master" else {})
        self.resets = []
        self.rows = []
        self._row = None
        self.enforce_masks()
        self.initial = ({name: p.detach().cpu().clone() for name, p in self.params.items()} if record else {})
        self.mask_sha256 = hashlib.sha256(json.dumps({
            name: {"shape": list(mask.shape), "sha256": hashlib.sha256(
                mask.cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()}
            for name, mask in sorted(self.masks.items())}, sort_keys=True).encode()).hexdigest()

    def begin_step(self, step):
        if self.record:
            self._row = {"step": step, "updated_elements": 0, "changed_elements": 0,
                         "proposal_sq": 0.0, "stored_delta_sq": 0.0, "discarded_by_gate": False}

    def mask_gradient(self, name, gradient):
        mask = self.masks.get(name)
        return gradient.masked_fill(~mask, 0.0) if mask is not None else gradient

    @torch.no_grad()
    def apply(self, name, update):
        parameter = self.params[name]
        if self.precision == "fp32_master":
            if update.shape != parameter.shape or update.dtype != torch.float32 or not bool(torch.isfinite(update).all()):
                raise ValueError("FP32 master mode requires a finite, shape-matched FP32 update")
        update = self.mask_gradient(name, update)
        before = parameter.detach().float().clone() if self.record else None
        if self.master:
            self.master[name].sub_(update)
            mask = self.masks.get(name)
            if mask is not None:
                self.master[name].masked_fill_(~mask, 0.0)
            published = self.master[name].to(parameter.dtype)
            if not bool(torch.isfinite(published).all()):
                raise ValueError("Master update overflowed the stored parameter dtype")
            parameter.copy_(published)
        else:
            # Preserve the incumbent arithmetic, including cast-before-add.
            parameter.add_(-update.to(parameter.dtype))
        if self.record:
            actual = parameter.detach().float() - before
            self._row["updated_elements"] += parameter.numel()
            self._row["changed_elements"] += int(torch.count_nonzero(actual))
            self._row["proposal_sq"] += float(update.float().square().sum())
            self._row["stored_delta_sq"] += float(actual.square().sum())

    @torch.no_grad()
    def enforce_masks(self, moments=()):
        for name, mask in self.masks.items():
            self.params[name].masked_fill_(~mask, 0.0)
            if self.master:
                self.master[name].masked_fill_(~mask, 0.0)
            for moment in moments:
                tensor = moment.get(id(self.params[name]))
                if tensor is not None:
                    tensor.masked_fill_(~mask, 0.0)

    @torch.no_grad()
    def check_publication(self):
        # A callback changing an undeclared region must not leave a stale master.
        for name, master in self.master.items():
            if not torch.equal(self.params[name], master.to(self.params[name].dtype)):
                raise ValueError("Mask callback changed weights outside the declared update masks: " + name)

    @torch.no_grad()
    def reset_from_stored(self, reason, *, moments=()):
        self.enforce_masks()
        for name, master in self.master.items():
            master.copy_(self.params[name].detach().float())
        for moment in moments:
            for tensor in moment.values():
                tensor.zero_()
        self.resets.append(reason)
        if self.record and self._row is not None:
            self._row["discarded_by_gate"] = True

    def end_step(self):
        if self.record:
            row = self._row
            row["proposed_update_l2"] = row.pop("proposal_sq") ** 0.5
            row["stored_update_l2_before_acceptance"] = row.pop("stored_delta_sq") ** 0.5
            row["changed_fraction_before_acceptance"] = row["changed_elements"] / max(1, row["updated_elements"])
            self.rows.append(row)
            self._row = None

    def receipt(self):
        total = sum(p.numel() for p in self.params.values())
        result = {"schema_version": "recovery-parameter-publication/v1", "precision": self.precision,
                  "master_state_bytes": sum(t.numel() * t.element_size() for t in self.master.values()),
                  "mask_state_bytes": sum(t.numel() * t.element_size() for t in self.masks.values()),
                  "mask_sha256": self.mask_sha256, "masked_parameters": sorted(self.masks),
                  "master_lifetime": "one-recovery-call; not persisted in RecoveryContext",
                  "rollback_policy": "clear-moments-and-rebase-master-to-restored-stored-weights",
                  "reset_reasons": self.resets, "telemetry_enabled": self.record,
                  "step_measurement_scope": "attempted-publication-before-later-gates; final net change reported separately",
                  "steps": self.rows}
        if self.record:
            changed = sum(int(torch.count_nonzero(p.detach().cpu() != self.initial[name])) for name, p in self.params.items())
            result["final_changed_elements"] = changed
            result["total_elements"] = total
            result["final_changed_fraction"] = changed / max(1, total)
        return result
