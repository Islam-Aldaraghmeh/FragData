"""Dataset: the spectra of one split, indexable like a list."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..fragments import msnlib
from ..fragments.candidates import find_ms3_children
from ..paths import MSNLIB_PATH
from .spectrum import Spectrum

SPLIT_PATH = Path(__file__).with_name("split.json")   # {"train" | "val" | "test": [molecule id, ...]}

LEVELS = (2, 3)  # shortcut: MS4+ scans are not loaded, add them here when an experiment needs them


class Dataset:
    """The spectra of the molecules in one split.

        d = Dataset("val")                         # every MS2 spectrum of the validation molecules
        d = Dataset("val", n_molecules=100)        # a random 100 of them, the same 100 for the same seed
        d = Dataset("train", ms_level=3)           # MS3 spectra instead
        d[0], len(d), for s in d: ...

    The split is by molecule: every scan of a molecule (each collision energy, its MS3 scans) is
    in the same split. ``split.json`` lists the molecule ids of each part; it is the split the
    models in results/runs were trained on. Molecules not in it are in no split.
    """

    def __init__(self, split: str = "train", ms_level: int = 2, n_molecules: int | None = None,
                 seed: int = 0, path=MSNLIB_PATH):
        if ms_level not in LEVELS:
            raise ValueError(f"ms_level must be one of {LEVELS}")
        self.split = split                 # "train" | "val" | "test"
        self.ms_level = ms_level           # which spectra d[i] returns; the other levels are still loaded and linked
        molecules = sorted(json.loads(SPLIT_PATH.read_text())[split])
        if n_molecules:  # one fixed shuffled order per seed: the first 100 are always inside the first 200
            molecules = [molecules[i] for i in np.random.default_rng(seed).permutation(len(molecules))][:n_molecules]
        self.molecules = molecules
        all_spectra = [Spectrum(record) for record in self._read_records(path)]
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

    def _read_records(self, path) -> list:
        """The raw SINGLE_BEST_SCAN MS2/MS3 records of this dataset's molecules.

        A scan repeated in the file keeps its last record, as the MSn linking does.
        """
        wanted = set(self.molecules)
        records = {}
        with Path(path).open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if (record.get("merge_type") == "SINGLE_BEST_SCAN" and record.get("ms_level") in LEVELS
                        and (record.get("inchikey") or "")[:14] in wanted):
                    records[(record["usi"][0], record["smiles"])] = record
        return list(records.values())

    @staticmethod
    def _link(spectra: list) -> None:
        """Set ``Peak.children`` and ``Spectrum.parent_peak``: each MS3 scan to the MS2 peak it isolated.

        Scans are linked within one MSnLib feature and one structure, by
        ``fragments.msnlib.parse_spectrum_forest`` and ``fragments.candidates.find_ms3_children``.
        """
        groups = defaultdict(list)
        for spectrum in spectra:
            groups[(spectrum.record["feature_id"], spectrum.smiles)].append(spectrum)
        for group in groups.values():
            by_usi = {s.usi: s for s in group}
            forest = msnlib.parse_spectrum_forest([msnlib.Spectrum.from_record(dict(s.record)) for s in group])
            for ms2 in (s for s in group if s.ms_level == 2):
                for peak_index, scans in find_ms3_children(forest.nodes[ms2.usi], forest=forest).items():
                    peak = ms2.peaks[peak_index]
                    for scan in scans:
                        child = by_usi[scan.metadata["usi"][0]]
                        peak.children.append(child)
                        child.parent_peak = peak
