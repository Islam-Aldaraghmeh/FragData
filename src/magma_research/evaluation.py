"""Evaluate a model on a dataset: how well does it predict the measured spectra?

    from magma_research.evaluation import evaluate

    score = evaluate(model, Dataset("val"), mean=train.mean, std=train.std)

The metric is the mean cosine similarity between predicted and measured peak intensities,
one cosine per spectrum, averaged over spectra. 1 = every spectrum predicted perfectly
(up to scale), 0 = no overlap at all.
"""
from __future__ import annotations

import numpy as np
import torch

from .featurized_dataset import FeaturizedDataset


def cosine(predicted, measured) -> float:
    """Cosine similarity of two intensity vectors over the same peaks (scale does not matter)."""
    return float(predicted @ measured / (np.linalg.norm(predicted) * np.linalg.norm(measured)))


def evaluate(model, dataset, mean, std, batch_size: int = 256) -> float:
    """Mean cosine between the model's predicted spectra and the measured ones.

    ``dataset``: a Dataset (it is featurized here, about 3 min for all of val) or an already
    featurized FeaturizedDataset. ``mean`` / ``std``: the feature statistics of the data the model
    was trained on (``train.mean``, ``train.std``, or the ones saved with a trained model).

    Only the peaks that have a MAGMa candidate are compared: the model cannot predict the others.
    Spectra with a single such peak are left out: every model gets them right (cosine 1).
    """
    # 1. Every spectrum as feature arrays.
    featurized = dataset if isinstance(dataset, FeaturizedDataset) else FeaturizedDataset(dataset)

    # 2. The model's prediction for every spectrum, batch by batch.
    model.eval()
    cosines = []
    with torch.no_grad():
        for start in range(0, len(featurized), batch_size):
            ids = list(range(start, min(start + batch_size, len(featurized))))
            batch = featurized.batch(ids, mean=mean, std=std)
            log_p, _ = model(batch)                   # log predicted intensity of every peak in the batch
            predicted_all = log_p.exp().numpy()
            peak_spectrum = batch.bag_spec.numpy()    # which spectrum of the batch each peak belongs to

            # 3. One cosine per spectrum: its predicted peaks against its measured peaks.
            for k, i in enumerate(ids):
                measured = featurized[i]["bag_int"]
                predicted = predicted_all[peak_spectrum == k]
                if len(measured) >= 2:
                    cosines.append(cosine(predicted, measured))

    # 4. The average over spectra.
    return float(np.mean(cosines))
