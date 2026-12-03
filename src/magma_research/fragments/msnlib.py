"""MSnLib spectra: loading, and the links between MSn scans and their parent peaks.

Only ``SINGLE_BEST_SCAN`` records are used throughout the project.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..paths import MSNLIB_PATH


class SpectrumCollection(list):
    """A normal list with a constant-size preview for notebook inspectors."""
    __slots__ = ()

    def __repr__(self):
        return f"SpectrumCollection({len(self)} spectra)"

    def _repr_pretty_(self, printer, cycle):
        printer.text(repr(self))


class SpectraBySmiles(dict):
    """A normal mapping whose preview does not render the entire library."""
    __slots__ = ()

    def __repr__(self):
        return f"SpectraBySmiles({len(self)} SMILES groups)"

    def _repr_pretty_(self, printer, cycle):
        printer.text(repr(self))


@dataclass(slots=True)
class Spectrum:
    smiles: str
    precursor_mz: float
    ms_level: int
    peaks: np.ndarray
    metadata: dict

    def __repr__(self):
        # Dataclass defaults render every peak and metadata entry. IDE variable
        # previews can request this after every cell, including a plain print().
        return (f"Spectrum(ms_level={self.ms_level}, "
                f"precursor_mz={self.precursor_mz:.6f}, n_peaks={len(self.peaks)})")

    @classmethod
    def from_record(cls, record):
        data = record.copy()
        return cls(
            smiles=data.pop("smiles"),
            precursor_mz=data.pop("precursor_mz"),
            ms_level=data.pop("ms_level"),
            peaks=np.asarray(data.pop("peaks"), dtype=float).reshape(-1, 2),
            metadata=data,
        )

    @property
    def mz(self):
        return self.peaks[:, 0]

    @property
    def intensity(self):
        return self.peaks[:, 1]


@dataclass(slots=True)
class SpectrumForest:
    """Scans by USI, each MSn scan's parent scan and the parent peak it isolated."""
    nodes: dict[str, Spectrum]
    parent_of: dict[str, str] = field(default_factory=dict)
    parent_peak_mz: dict[str, float] = field(default_factory=dict)
    orphans: list[str] = field(default_factory=list)

    def __repr__(self):
        return (f"SpectrumForest(n_spectra={len(self.nodes)}, "
                f"n_links={len(self.parent_of)}, n_orphans={len(self.orphans)})")

    def children(self, scan):
        return [self.nodes[c] for c, p in self.parent_of.items() if p == scan]


def parse_spectrum_forest(scans, mz_tol=0.01):
    scans = [s for s in scans if s.metadata.get("merge_type") == "SINGLE_BEST_SCAN"]
    nodes = {s.metadata["usi"][0]: s for s in scans}
    forest = SpectrumForest(nodes)

    def path(s):
        if s.ms_level == 2:
            return np.array([s.precursor_mz]), (s.metadata["collision_energy"],)
        return (np.asarray(s.metadata["msn_precursor_mzs"]),
                tuple(s.metadata["msn_collision_energies"]))

    for child_id, child in nodes.items():
        if child.ms_level == 2:
            continue
        child_mz, child_ce = path(child)
        candidates = []
        for parent_id, parent in nodes.items():
            if (parent.metadata["feature_id"] != child.metadata["feature_id"]
                    or parent.ms_level != child.ms_level - 1
                    or parent.metadata["scan_number"] >= child.metadata["scan_number"]):
                continue
            parent_mz, parent_ce = path(parent)
            if (len(parent_mz) != len(child_mz) - 1 or parent_ce != child_ce[:-1]
                    or not np.allclose(parent_mz, child_mz[:-1], atol=mz_tol, rtol=0)):
                continue
            peak_error = np.min(np.abs(parent.mz - child_mz[-1])) if parent.mz.size else np.inf
            if peak_error <= mz_tol:
                candidates.append((peak_error + np.abs(parent_mz - child_mz[:-1]).sum(), parent_id))

        if candidates:
            forest.parent_of[child_id] = min(candidates, key=lambda item: item[0])[1]
            forest.parent_peak_mz[child_id] = float(child_mz[-1])
        else:
            forest.orphans.append(child_id)
    return forest


def parse_dataset(dataset_path=MSNLIB_PATH, verbose=False):
    """Every SINGLE_BEST_SCAN spectrum of an MSnLib file: (spectra, spectra_by_smiles)."""
    # Bounded previews prevent IDE inspectors from formatting every spectrum.
    spectra_by_smiles = SpectraBySmiles()
    spectra = SpectrumCollection()
    with Path(dataset_path).open(encoding="utf-8") as file:
        for line in file:
            if not line.strip():
                continue
            record = json.loads(line)
            if record.get("merge_type") != "SINGLE_BEST_SCAN":
                continue
            spectrum = Spectrum.from_record(record)
            spectra_by_smiles.setdefault(spectrum.smiles, SpectrumCollection()).append(spectrum)
            spectra.append(spectrum)

    if verbose:
        print(f"{len(spectra_by_smiles):,} unique SMILES")
    return spectra, spectra_by_smiles


def find_spectrum(usi, path=MSNLIB_PATH):
    """Stream MSnLib and return the SINGLE_BEST_SCAN MS2 ``Spectrum`` with this USI."""
    needle = f'"{usi}"'
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if needle not in line:
                continue
            record = json.loads(line)
            if record.get("merge_type") == "SINGLE_BEST_SCAN" and int(record["ms_level"]) == 2 \
                    and record["usi"][0] == usi:
                record["ms_level"] = int(record["ms_level"])
                record["charge"] = int(record["charge"])
                record["collision_energy"] = float(record["collision_energy"])
                record["precursor_mz"] = float(record["precursor_mz"])
                return Spectrum.from_record(record)
    raise KeyError(usi)
