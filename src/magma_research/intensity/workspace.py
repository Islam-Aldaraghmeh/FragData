"""The dataset in memory, and the one place models are trained and evaluated on it.

    data = Workspace.load()                      # examples -> features -> splits (all cached)
    run = data.train(experiments.get("gnn"))     # trains, or loads the cached run
    table = data.evaluate(run, "val")            # per-spectrum metrics (metrics.summarize for means)
"""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass

import numpy as np
import torch

from .features import FeatureStore, build_feature_store
from .metrics import evaluate_bags
from .raw import load_raw_examples
from .splits import make_splits
from .train import train


@dataclass
class Workspace:
    examples: list       # one dict per spectrum: MAGMa example joined with MSnLib (raw.load_raw_examples)
    fs: FeatureStore     # the features of every spectrum, in the same order
    splits: dict         # {"molecule" | "scaffold": {"train" | "val" | "test": spectrum ids}}

    @classmethod
    def load(cls, num_workers=12, verbose=True, split_seed=0):
        examples = load_raw_examples(num_workers=num_workers, verbose=verbose)
        fs = build_feature_store(examples, num_workers=num_workers, verbose=verbose)
        return cls(examples, fs, make_splits(fs.meta, seed=split_seed))

    def data_key(self, split="molecule"):
        """Identifies features + split; part of every trained run's hash."""
        digest = hashlib.sha256(json.dumps(
            {k: v.tolist() for k, v in self.splits[split].items()}).encode()).hexdigest()[:12]
        return f"{self.fs.key}-{split}-{digest}"

    @property
    def peaks(self):
        """{cache id: the full measured peak list}, including peaks without a candidate."""
        return {e["cache_id"]: e["peaks"] for e in self.examples}

    def ids(self, part="val", split="molecule"):
        return np.asarray(self.splits[split][part])

    def train(self, config, device="cpu", force=False, verbose=True):
        """The trained ``Run`` of a ``TrainConfig`` on its split; loaded from ``results/runs`` if it exists."""
        return train(self.fs, self.splits[config.split], config, self.data_key(config.split),
                     device=device, force=force, verbose=verbose)

    def evaluate(self, model, part="val", split="molecule", name=None):
        """Per-spectrum metrics of ``model`` on one part of a split.

        ``model`` is anything with ``predict(fs, spectrum_ids)`` (a ``Run``, an
        ``EnsemblePredictor``) or a baseline function with that signature.
        """
        ids = self.ids(part, split)
        predict = getattr(model, "predict", model)
        return evaluate_bags(self.fs, ids, predict(self.fs, ids), name)


def set_threads(n=None):
    n = n or max(1, min(10, (os.cpu_count() or 4) - 2))
    torch.set_num_threads(n)
    return n
