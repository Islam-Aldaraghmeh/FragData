"""An MS2 peak as a mixture of its candidates: one predicted MS3 per candidate, and mixing weights.

``PeakMixture.predict`` gives the intensity model each MAGMa candidate of an MS2 peak
as its input molecule and predicts that candidate's spectrum on the measured MS3's
m/z values. ``mixing_weights`` finds the non-negative weights with which those
spectra add up to the measured MS3; the weights are the candidates' scores.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import torch
from rdkit import RDLogger
from scipy.optimize import nnls

from ..fragments.candidates import get_candidate_bags
from ..fragments.msnlib import Spectrum
from ..intensity.features import BagRow, CandidateRow, feature_store
from ..intensity.graph import mol_graph
from ..intensity.train import load_run

PRECURSOR_MARGIN = 0.5  # Da below the isolated m/z; peaks above this are not fragments
SOLVERS = ("nnls", "bootstrap")
TIE_RIDGE = 1e-8  # tiny penalty so that candidates with the same spectrum share a weight equally


def cosine(a, b):
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / norm) if norm > 0 else 0.0


@lru_cache(maxsize=1)
def worker_run(run_path):
    """The trained run, loaded once per worker process of a batch job."""
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)
    return load_run(run_path)


def subgraph(graph, atoms):
    """The part of a ``graph.mol_graph`` on ``atoms``; atoms keep their root features."""
    atoms = np.asarray(atoms)
    pos = -np.ones(graph["n_atoms"], int)
    pos[atoms] = np.arange(len(atoms))
    bond = graph["bond"]
    keep = (pos[bond["i"]] >= 0) & (pos[bond["j"]] >= 0)
    sub = {key: value[keep] for key, value in bond.items()}
    sub["i"], sub["j"] = pos[bond["i"][keep]], pos[bond["j"][keep]]
    return {"element": graph["element"][atoms], "atom": {k: v[atoms] for k, v in graph["atom"].items()},
            "bond": sub, "n_atoms": len(atoms)}


def predict_as_molecules(run, jobs):
    """Model heights for fragments used as the input molecule. jobs: [(graph, ion formula, m/z, ce, bags)]."""
    fs = feature_store([{"collision_energy": ce, "precursor_mz": mz, "adduct": "[M]+", "bags": bags,
                         "graph": graph, "precursor_formula": formula} for graph, formula, mz, ce, bags in jobs])
    pred = run.predict(fs, np.arange(len(jobs)))
    return [pred[fs.spec_bag_ptr[i]:fs.spec_bag_ptr[i + 1]] for i in range(len(jobs))]


def most_peaks(scans):
    """Of a peak's MS3 scans (one per collision energy), the one with the most peaks."""
    return max(scans, key=lambda scan: len(scan.peaks))


@dataclass
class PeakMixture:
    """One MS2 peak as a mixture of its MAGMa candidates, seen through one of its MS3 scans."""
    ms2: Spectrum
    ms3: Spectrum
    peak_index: int
    candidates: list         # [Candidate] of the MS2 peak
    mz: np.ndarray           # the MS3 peaks below the isolated ion (every candidate has that one)
    measured: np.ndarray     # the measured MS3 at mz, summing to 1
    spectra: np.ndarray      # spectra[k]: candidate k's predicted heights at mz; all zero if it explains none

    @property
    def peak_mz(self):
        return float(self.ms2.mz[self.peak_index])

    @classmethod
    def predict(cls, run, ms2, ms3, peak_index, margin=PRECURSOR_MARGIN):
        """Give the model each candidate as its input molecule and predict it on the MS3's m/z values.

        A candidate is its part of the root graph, its ion formula, the isolated m/z and
        the MS3 collision energy. Its sub-fragments are enumerated from the candidate
        itself (three atom-removal steps, with no limit counted from the root molecule).
        """
        candidates = get_candidate_bags(ms2, spectra=[], peak_assignment="nearest", include_ms3=False)[peak_index].candidates
        isolated = float(ms2.mz[peak_index])
        ms3_bags = []
        if len(candidates) and len(ms3.peaks):
            as_ms2 = Spectrum(ms2.smiles, ms2.precursor_mz, 2, ms3.peaks, dict(ms2.metadata))
            ms3_bags = get_candidate_bags(
                as_ms2, spectra=[], peak_assignment="nearest", include_ms3=False, max_boundary_cuts=10 ** 6,
                deepen_from=[c.mask for c in candidates])
        keep = np.flatnonzero((ms3.mz < isolated - margin) & (ms3.intensity > 0))
        measured = ms3.intensity[keep] / ms3.intensity[keep].sum()
        spectra = np.zeros((len(candidates), len(keep)))
        mixture = cls(ms2, ms3, peak_index, candidates, ms3.mz[keep], measured, spectra)
        if not len(candidates) or not len(keep):
            return mixture
        graph = mol_graph(candidates[0].root_smiles)
        ce = float(ms3.metadata["collision_energy"])
        jobs = []
        for k, candidate in enumerate(candidates):
            atoms = list(candidate.atoms)
            model_bags = []
            for row, j in enumerate(keep):
                pieces = []  # sub-fragments of this candidate that land on MS3 peak j
                for piece in ms3_bags[j].candidates:
                    inside = [m for m in piece.masks if m & candidate.mask == m]
                    if inside and piece.formula.get("H", 0) <= candidate.formula.get("H", 0):
                        index = np.array([n for n, a in enumerate(atoms) if inside[0] >> a & 1], np.int16)
                        pieces.append(CandidateRow(piece.formula, piece.charge, piece.theoretical_mz, index))
                if pieces:
                    model_bags.append(BagRow(row, float(ms3.mz[j]), float(ms3.intensity[j]), pieces))
            if model_bags:
                jobs.append((k, [b.peak_index for b in model_bags],
                             (subgraph(graph, atoms), candidate.formula, isolated, ce, model_bags)))
        if jobs:
            for (k, rows, _), heights in zip(jobs, predict_as_molecules(run, [j[-1] for j in jobs])):
                spectra[k, rows] = heights
        return mixture

    def weights(self, solver="nnls"):
        """``(weights, spread)``: see ``mixing_weights``."""
        return mixing_weights(self.spectra, self.measured, solver)

    def mixed(self, weights):
        """The weighted sum of the candidates' spectra."""
        with np.errstate(all="ignore"):  # numpy's Accelerate matmul emits spurious warnings
            return np.asarray(weights) @ self.spectra

    def fit_cosine(self, weights):
        return cosine(self.mixed(weights), self.measured)


def mixing_weights(spectra, measured, solver="nnls", resamples=200, seed=0):
    """Non-negative weights, summing to 1, with which the candidates' spectra add up to the measured one.

    ``spectra[k]`` are candidate k's heights at the measured peaks. Returns ``(weights, spread)``.

    ``"nnls"``: the single best least-squares fit. It is sharp: of two candidates with
    nearly the same spectrum, the one that fits marginally better gets everything.

    ``"bootstrap"``: the average of that fit over ``resamples`` resamplings of the peaks
    (each peak is one observation: pairs bootstrap, which stays valid when the predicted
    heights are imperfect). A candidate that wins only because of one peak loses whenever
    that peak is not drawn, so the weight is shared; a candidate needed whichever peaks
    are drawn keeps its weight. ``spread`` is the standard deviation over the
    resamplings (zeros for ``"nnls"``). The result is the same on every call.
    """
    spectra, measured = np.asarray(spectra, float), np.asarray(measured, float)
    n_candidates, n_peaks = spectra.shape
    zeros = np.zeros(n_candidates)
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}")
    if not n_candidates or not n_peaks:
        return zeros, zeros
    with np.errstate(all="ignore"):  # numpy's Accelerate matmul emits spurious warnings
        if solver == "nnls":
            weights, _ = nnls(spectra.T, measured)
            return (weights / weights.sum() if weights.sum() > 0 else weights), zeros
        rng = np.random.default_rng(seed)
        ridge, padding = np.sqrt(TIE_RIDGE) * np.eye(n_candidates), np.zeros(n_candidates)
        draws = []
        for _ in range(resamples):
            rows = rng.integers(n_peaks, size=n_peaks)
            weights, _ = nnls(np.vstack([spectra[:, rows].T, ridge]), np.concatenate([measured[rows], padding]))
            if weights.sum() > 0:
                draws.append(weights / weights.sum())
    if not draws:
        return zeros, zeros
    draws = np.array(draws)
    return draws.mean(0), draws.std(0)
