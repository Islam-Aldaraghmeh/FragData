"""Dataset: the spectra of one split, indexable like a list."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .spectrum import Spectrum

REPO_ROOT = Path(__file__).resolve().parents[3]
SPLIT_PATH = Path(__file__).with_name("split.json")   # {"config": {"files": [...], ...}, "train": [molecule id, ...], ...}

LEVELS = (2, 3)  # shortcut: MS4+ scans are not loaded, add them here when an experiment needs them


class Dataset:
    """The spectra of the molecules in one split.

        d = Dataset("val")                         # every MS2 spectrum of the validation molecules
        d = Dataset("val", n_molecules=100)        # a random 100 of them, the same 100 for the same seed
        d = Dataset("train", ms_level=3)           # MS3 spectra instead
        d[0], len(d), for s in d: ...

    The split is by molecule: every scan of a molecule (each collision energy, its MS3 scans) is
    in the same split. ``split.json`` lists the molecule ids of each part and the MSnLib files
    they come from; ``scripts/make_split.py`` writes it from a config. Molecules not in it are
    in no split.
    """

    def __init__(self, split: str = "train", ms_level: int = 2, n_molecules: int | None = None, seed: int = 0):
        if ms_level not in LEVELS:
            raise ValueError(f"ms_level must be one of {LEVELS}")
        self.split = split                 # a part of split.json: "train" | "val" | "test" by default
        self.ms_level = ms_level           # which spectra d[i] returns; the other levels are still loaded and linked
        split_file = json.loads(SPLIT_PATH.read_text())
        self.files = split_file["config"]["files"]   # MSnLib files, relative to the repository
        molecules = sorted(split_file[split])
        if n_molecules:  # one fixed shuffled order per seed: the first 100 are always inside the first 200
            molecules = [molecules[i] for i in np.random.default_rng(seed).permutation(len(molecules))][:n_molecules]
        self.molecules = molecules
        all_spectra = [Spectrum(record) for record in self._read_records()]
        self._link(all_spectra)
        self._by_molecule = defaultdict(list)
        for spectrum in all_spectra:
            self._by_molecule[spectrum.molecule_id].append(spectrum)
        self.spectra = [s for m in self.molecules for s in self._by_molecule[m] if s.ms_level == ms_level]

    def __len__(self) -> int:
        return len(self.spectra)

    def __getitem__(self, i: int):
        """The i-th Spectrum."""
        return self.spectra[i]

    def __iter__(self):
        return iter(self.spectra)

    def __repr__(self) -> str:
        return f"Dataset({self.split!r}, MS{self.ms_level}: {len(self)} spectra of {len(self.molecules)} molecules)"

    def spectra_of(self, molecule_id: str) -> list:
        """Every scan of one molecule, all loaded levels."""
        return self._by_molecule[molecule_id]

    def _read_records(self) -> list:
        """The raw SINGLE_BEST_SCAN MS2/MS3 records of this dataset's molecules, from every file.

        A scan repeated in the file keeps its last record, as the MSn linking does.
        """
        wanted = set(self.molecules)
        records = {}
        for file in self.files:
            with (REPO_ROOT / file).open(encoding="utf-8") as handle:
                for line in handle:
                    record = json.loads(line)
                    if (record.get("merge_type") == "SINGLE_BEST_SCAN" and record.get("ms_level") in LEVELS
                            and (record.get("inchikey") or "")[:14] in wanted):
                        records[(record["usi"][0], record["smiles"])] = record
        return list(records.values())

    @staticmethod
    def _link(spectra: list, tolerance: float = 0.01) -> None:
        """Set ``Peak.children`` and ``Spectrum.parent_peak``: each MS3 scan to the MS2 peak it isolated.

        A scan's parent is a scan of the same feature and structure one level up, recorded earlier,
        that went through the same isolations at the same energies (m/z within ``tolerance``) and has
        a peak within ``tolerance`` of the m/z this scan isolated. If several qualify, the one that
        matches closest wins; the scan is attached to that parent's nearest peak.
        """
        groups = defaultdict(list)
        for spectrum in spectra:
            groups[(spectrum.record["feature_id"], spectrum.smiles)].append(spectrum)
        for group in groups.values():
            for child in group:
                if child.ms_level == 2:
                    continue
                child_mzs, child_energies = child.isolations
                isolated = child_mzs[-1]
                best = None   # (how far off, parent)
                for parent in group:
                    if parent.ms_level != child.ms_level - 1 or parent.record["scan_number"] >= child.record["scan_number"]:
                        continue
                    parent_mzs, parent_energies = parent.isolations
                    if (len(parent_mzs) != len(child_mzs) - 1 or parent_energies != child_energies[:-1]
                            or not np.allclose(parent_mzs, child_mzs[:-1], atol=tolerance, rtol=0)):
                        continue
                    peak_error = np.min(np.abs(parent.mz - isolated)) if len(parent.mz) else np.inf
                    if peak_error <= tolerance:
                        off = peak_error + np.abs(parent_mzs - child_mzs[:-1]).sum()
                        if best is None or off < best[0]:
                            best = (off, parent)
                if best is not None:
                    parent = best[1]
                    peak = parent.peaks[int(np.argmin(np.abs(parent.mz - isolated)))]
                    peak.children.append(child)
                    child.parent_peak = peak
