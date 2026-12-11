"""FeaturizedDataset: a Dataset's MS2 spectra as feature arrays, ready for the model.

    train = FeaturizedDataset(Dataset("train"))        # MAGMa + features for every MS2 spectrum, in parallel
    train.save("data/featurized/train.pt")             # featurize once...
    train = FeaturizedDataset.load("data/featurized/train.pt")   # ...load in seconds afterwards

    train[0]                                           # one spectrum: a dict of arrays (see features.py)
    batch = train.batch([0, 1, 2])                     # several spectra as one model.Batch
    log_p, scores = model(batch)                       # model.IntensityModel

Features are standardized (mean 0, std 1 per column) when a batch is made. Training data uses
its own statistics; validation data must use the training statistics:
``val.batch(ids, mean=train.mean, std=train.std)``.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch
from rdkit import RDLogger

from .data.spectrum import Spectrum
from .features import featurize
from .model import Batch


def _featurize_record(record):
    """One spectrum's arrays plus who it is, or (usi, why it was skipped). Runs in a worker process."""
    RDLogger.DisableLog("rdApp.*")   # MAGMa's InChI round trip logs stereo warnings for many molecules
    spectrum = Spectrum(record)
    try:
        item = featurize(spectrum)
    except ValueError as error:      # MAGMa is not run on it (adduct, charge) or no peak has a candidate
        return spectrum.usi, str(error)
    item.update(usi=spectrum.usi, molecule_id=spectrum.molecule_id, collision_energy=spectrum.collision_energy)
    return item


class FeaturizedDataset:
    """The MS2 spectra of a Dataset that MAGMa explains, one dict of feature arrays each."""

    def __init__(self, dataset, workers: int = 8):
        records = [spectrum.record for spectrum in dataset if spectrum.ms_level == 2]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_featurize_record, records, chunksize=16))
        self.items = [r for r in results if isinstance(r, dict)]     # [dict of arrays], see features.py
        self.skipped = [r for r in results if isinstance(r, tuple)]  # [(usi, reason)]
        features = np.concatenate([item["cand_feat"] for item in self.items])
        self.mean = features.mean(0)              # per feature column, over every candidate
        self.std = features.std(0) + 1e-6

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict:
        return self.items[i]

    def __repr__(self) -> str:
        n_candidates = sum(len(item["cand_bag"]) for item in self.items)
        return f"FeaturizedDataset({len(self)} spectra, {n_candidates} candidates, {len(self.skipped)} skipped)"

    def batch(self, ids, mean=None, std=None) -> Batch:
        """The spectra ``ids`` as one Batch, features standardized with ``mean`` / ``std`` (default: this dataset's)."""
        return collate([self.items[i] for i in ids], self.mean if mean is None else mean, self.std if std is None else std)

    def save(self, path) -> None:
        torch.save({"items": self.items, "skipped": self.skipped, "mean": self.mean, "std": self.std}, path)

    @classmethod
    def load(cls, path) -> FeaturizedDataset:
        featurized = cls.__new__(cls)
        featurized.__dict__.update(torch.load(path, weights_only=False))
        return featurized


def collate(items, mean, std) -> Batch:
    """Concatenate several spectra's arrays into one Batch, shifting every index by what came before it."""
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a).astype(np.int64))
    offsets = lambda lengths: np.concatenate([[0], np.cumsum(lengths)[:-1]]).astype(np.int64)
    n_bags = [len(item["bag_int"]) for item in items]
    n_cands = [len(item["cand_bag"]) for item in items]
    n_atoms = [len(item["atom_feat"]) for item in items]
    bag_off, cand_off, atom_off = offsets(n_bags), offsets(n_cands), offsets(n_atoms)
    spectrum_of = lambda counts: np.repeat(np.arange(len(items)), counts)

    features = np.concatenate([item["cand_feat"] for item in items])
    target = np.concatenate([item["bag_int"] / item["bag_int"].sum() for item in items])   # each spectrum sums to 1
    edge = np.concatenate([item["edge"] + atom_off[k] for k, item in enumerate(items)], axis=1)
    bond_x = torch.from_numpy(np.concatenate([item["bond_feat"] for item in items]))
    return Batch(
        cand_x=torch.from_numpy(((features - mean) / std).astype(np.float32)),
        cand_bag=t(np.concatenate([item["cand_bag"] + bag_off[k] for k, item in enumerate(items)])),
        bag_spec=t(spectrum_of(n_bags)),
        target=torch.from_numpy(target.astype(np.float32)),
        n_spec=len(items), n_bag=int(sum(n_bags)),
        atom_x=torch.from_numpy(np.concatenate([item["atom_feat"] for item in items])),
        edge=t(np.concatenate([edge, edge[::-1]], axis=1)),          # both directions of every bond
        edge_x=torch.cat([bond_x, bond_x], 0),
        atom_spec=t(spectrum_of(n_atoms)),
        ca_atom=t(np.concatenate([item["cand_atoms"] + atom_off[k] for k, item in enumerate(items)])),
        ca_cand=t(np.repeat(np.arange(sum(n_cands)), np.concatenate([item["cand_atom_len"] for item in items]))),
        cut_in=t(np.concatenate([item["cut_in"] + atom_off[k] for k, item in enumerate(items)])),
        cut_out=t(np.concatenate([item["cut_out"] + atom_off[k] for k, item in enumerate(items)])),
        cut_cand=t(np.concatenate([item["cut_row"] + cand_off[k] for k, item in enumerate(items)])),
        cand_spec=t(spectrum_of(n_cands)),
    )
