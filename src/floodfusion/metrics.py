"""Métriques cumulées sur tous les pixels valides (label != -1) d'un jeu, pas en moyenne par tuile."""
from __future__ import annotations

import numpy as np
import torch


class Confusion:
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def update(self, pred, label):
        """pred : 0/1 ; label : -1/0/1 (numpy ou torch, même forme)."""
        if isinstance(pred, torch.Tensor):
            pred = pred.detach().cpu().numpy()
        if isinstance(label, torch.Tensor):
            label = label.detach().cpu().numpy()
        valid = label >= 0
        p = pred[valid].astype(bool)
        y = label[valid].astype(bool)
        self.tp += int(np.sum(p & y))
        self.fp += int(np.sum(p & ~y))
        self.fn += int(np.sum(~p & y))
        self.tn += int(np.sum(~p & ~y))

    def compute(self) -> dict:
        tp, fp, fn, tn = self.tp, self.fp, self.fn, self.tn
        iou_w = tp / max(tp + fp + fn, 1)
        iou_nw = tn / max(tn + fp + fn, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        acc = (tp + tn) / max(tp + fp + fn + tn, 1)
        return {"iou_water": iou_w, "f1": f1, "accuracy": acc, "precision": prec,
                "recall": rec, "iou_nonwater": iou_nw, "miou": (iou_w + iou_nw) / 2,
                "n_pixels": tp + fp + fn + tn}
