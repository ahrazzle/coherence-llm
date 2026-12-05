"""Offline key-only geometric coarsening, a control for chronological binning.

Full orthogonal PCA coordinates preserve dot products in real arithmetic.
No values, queries, answer labels, or model outcomes choose splits. Rebuilding
cost, basis storage and D-squared query projection are NOT free or online-flat.
This indexes one fixed snapshot, not the dynamic coupling evolution of a model.
"""
from collections import deque
import torch
from .positioned_stabilizer import PositionedFold, Node


def geometric_archive(keys, values, *, exact_window=8, rotate=True):
    if (keys.ndim != 2 or values.ndim != 2 or len(keys) != len(values) or not len(keys) or
            keys.device.type != "cpu" or values.device.type != "cpu" or
            not torch.isfinite(keys).all() or not torch.isfinite(values).all() or
            type(exact_window) is not int or exact_window < 0):
        raise ValueError("Invalid finite snapshot")
    k, v = keys.double(), values.double()
    if rotate:
        centered = k-k.mean(0)
        _, basis = torch.linalg.eigh(centered.T @ centered)
        k = k @ basis
    else:
        basis = torch.eye(k.shape[1], dtype=torch.float64)
    c = PositionedFold(exact_window=exact_window, coordinate_id="snapshot-pca" if rotate else "snapshot-native")
    c.dimensions = k.shape[1], v.shape[1]
    for ki, vi in zip(k, v, strict=True):
        ki, vi = ki.clone(), vi.clone()
        c.nodes.append(Node(1, ki, vi, ki, ki, 0., ()))
    c.leaves = list(range(len(k)))
    split = max(0, len(k)-exact_window)
    c.recent = deque(range(split, len(k)))
    def build(ids):
        if len(ids) == 1:
            return ids[0]
        points = k[ids]
        # Key-only longest coordinate extent; median gives bounded tree depth.
        axis = int((points.max(0).values-points.min(0).values).argmax())
        order = torch.argsort(points[:, axis], stable=True).tolist()
        ordered = [ids[i] for i in order]
        mid = len(ordered)//2
        left, right = build(ordered[:mid]), build(ordered[mid:])
        a, b = c.nodes[left], c.nodes[right]
        mass = a.mass+b.mass
        km, vm = (a.key*a.mass+b.key*b.mass)/mass, (a.value*a.mass+b.value*b.mass)/mass
        radius = max(a.value_radius+float((a.value-vm).norm()), b.value_radius+float((b.value-vm).norm()))
        ident = len(c.nodes)
        c.nodes.append(Node(mass, km, vm, torch.minimum(a.lower, b.lower),
            torch.maximum(a.upper, b.upper), radius, (left, right)))
        return ident
    c.bins = [build(list(range(split)))] if split else []
    return c, basis
