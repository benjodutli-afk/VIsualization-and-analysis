"""Keeps track of multiple loaded BioLector experiments for cross-experiment
comparison."""

from __future__ import annotations

import os
from dataclasses import dataclass

from .loader import BioLectorDataset, load_biolector_excel


@dataclass
class Experiment:
    label: str
    path: str
    dataset: BioLectorDataset


class DatasetManager:
    def __init__(self) -> None:
        self.experiments: dict[str, Experiment] = {}

    def _unique_label(self, base: str) -> str:
        label = base
        i = 2
        while label in self.experiments:
            label = f"{base} ({i})"
            i += 1
        return label

    def add(self, path: str) -> str:
        dataset = load_biolector_excel(path)
        base = os.path.splitext(os.path.basename(path))[0]
        label = self._unique_label(base)
        self.experiments[label] = Experiment(label=label, path=path, dataset=dataset)
        return label

    def remove(self, label: str) -> None:
        self.experiments.pop(label, None)

    def rename(self, old_label: str, new_label: str) -> None:
        if old_label not in self.experiments or not new_label or new_label == old_label:
            return
        new_label = self._unique_label(new_label)
        exp = self.experiments.pop(old_label)
        exp.label = new_label
        self.experiments[new_label] = exp

    def get(self, label: str) -> BioLectorDataset | None:
        exp = self.experiments.get(label)
        return exp.dataset if exp else None

    def labels(self) -> list[str]:
        return list(self.experiments.keys())

    def __len__(self) -> int:
        return len(self.experiments)
