"""Spectrum: one MSnLib scan, built from its raw record."""
from __future__ import annotations

from functools import cached_property

import numpy as np
from rdkit import Chem

from ..fragments.candidates import get_candidate_bags
from ..fragments.magma import FragmentEngine
from .candidate import Candidate, formula_text
from .peak import Peak


class Spectrum:
    """One scan: an MS2 scan of the molecule, or an MS3 scan of one of its fragments.

    Built from one raw MSnLib record (a dict of one JSON line). Links between scans
    (``parent_peak``, ``Peak.children``) need the other scans of the molecule, so ``Dataset``
    sets them; a Spectrum built on its own has none.
    """

    def __init__(self, record: dict):
        self.record = record                                   # the raw MSnLib record, untouched
        self.ms_level = int(record["ms_level"])                # 2, 3, ...
        self.smiles = record["smiles"]                         # the molecule (for MS3 too: the original molecule)
        self.molecule_id = (record.get("inchikey") or "")[:14] # first block of the InChIKey: same for every scan of a molecule
        self.name = record.get("compound_name")
        self.usi = record["usi"][0]                            # unique id of the scan
        self.collision_energy = float(record["collision_energy"])
        # m/z of the isolated ion; an MS3 record's own precursor_mz is the molecule's, the fragment is the last isolation
        self.precursor_mz = float(record["msn_precursor_mzs"][-1] if self.ms_level > 2 else record["precursor_mz"])
        self.adduct = record.get("adduct")                     # e.g. "[M+H]+"
        self.charge = int(record["charge"])
        peaks = np.asarray(record["peaks"], dtype=float).reshape(-1, 2)
        self.mz = peaks[:, 0]                                  # peak m/z values, ascending as stored
        self.intensity = peaks[:, 1]                           # peak intensities, same order
        self.peaks = [Peak(float(mz), float(i), k, self) for k, (mz, i) in enumerate(peaks)]
        self.parent_peak = None                                # Peak | None: for MS3, the MS2 peak this scan isolated
        self._candidates = None

    def __len__(self) -> int:
        """Number of peaks."""
        return len(self.peaks)

    def __repr__(self) -> str:
        return f"Spectrum(MS{self.ms_level}, {self.name}, CE {self.collision_energy:g}, {len(self)} peaks)"

    @property
    def children(self) -> list:
        """[Spectrum]: every scan that isolated one of this spectrum's peaks."""
        return [child for peak in self.peaks for child in peak.children]

    @property
    def isolations(self) -> tuple:
        """(m/z values, collision energies) of every isolation from the molecule down to this scan.
        MS2: one step; MS3: two (the molecule, then the fragment)."""
        if self.ms_level == 2:
            return np.array([self.record["precursor_mz"]]), (self.record["collision_energy"],)
        return np.asarray(self.record["msn_precursor_mzs"]), tuple(self.record["msn_collision_energies"])

    @cached_property
    def magma_smiles(self) -> str:
        """The molecule as MAGMa rewrites it (canonical tautomer); Candidate.atoms index its atoms."""
        return FragmentEngine(self.smiles, max_tree_depth=0, max_broken_bonds=0).smiles

    @cached_property
    def molecule(self):
        """The molecule as an RDKit Mol, in MAGMa's atom order: atom i is Candidate.atoms' i."""
        return Chem.MolFromSmiles(self.magma_smiles)

    def candidates(self) -> list:
        """[[Candidate] for each peak]: runs MAGMa once and keeps the result. MS2 only.

        Each fragment ion is kept only at its nearest peak. Raises ValueError for spectra MAGMa
        is not run on (MS3, adducts other than [M+H]+ / [M]+, charge other than +1).
        """
        if self.ms_level != 2:
            raise ValueError("Candidates are computed for MS2 spectra only")
        if self.charge != 1:
            raise ValueError("Candidates are computed for singly charged precursors only")
        if self._candidates is None:
            bags = get_candidate_bags(self.smiles, self.precursor_mz, self.mz, self.adduct, peak_assignment="nearest")
            self._candidates = [[Candidate(formula=formula_text(c.formula), charge=c.charge,
                                           theoretical_mz=c.theoretical_mz, atoms=c.atoms,
                                           all_atoms=list(dict.fromkeys(origin.atoms for origin in c.origins)),
                                           n_cuts=c.n_cuts, bond_score=c.bond_score, peak=peak)
                                 for c in bag.candidates]
                                for peak, bag in zip(self.peaks, bags)]
        return self._candidates

    def peak_at(self, mz: float, tolerance: float = 0.01):
        """The peak closest to ``mz`` if it is within ``tolerance``, else None."""
        if not len(self.peaks):
            return None
        nearest = int(np.argmin(np.abs(self.mz - mz)))
        return self.peaks[nearest] if abs(self.mz[nearest] - mz) <= tolerance else None
