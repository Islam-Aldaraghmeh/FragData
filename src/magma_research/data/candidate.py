"""Candidate: one MAGMa hypothesis for what a peak is."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from rdkit import Chem

if TYPE_CHECKING:
    from .peak import Peak


@dataclass
class Candidate:
    """A fragment of the molecule, as an ion, whose mass matches a peak.

    Made by ``Spectrum.candidates()`` (MAGMa runs once per MS2 spectrum); you never build one yourself.
    """
    formula: str            # the ion's formula, e.g. "C7H7O"; chemistry.formula_counts(formula) gives the counts
    charge: int
    theoretical_mz: float   # the ion's exact m/z
    atoms: tuple            # the molecule's atoms it keeps (indices into Spectrum.molecule)
    all_atoms: list         # every distinct atom set MAGMa cuts this same ion out with; `atoms` is the first
    n_cuts: int             # bonds broken to cut it out (the fewest over all_atoms)
    bond_score: float       # the GLACIER / ms-pred cost of those bonds; lower = easier to break
    peak: Peak = field(repr=False)   # the peak it explains

    @property
    def mass_error_ppm(self) -> float:
        """How far the measured peak is from this ion's exact m/z, in ppm."""
        return (self.peak.mz - self.theoretical_mz) / self.theoretical_mz * 1e6

    @property
    def smiles(self) -> str:
        """The fragment's heavy atoms as SMILES, for reading (hydrogens and charge are not placed)."""
        return Chem.MolFragmentToSmiles(self.peak.spectrum.molecule, list(self.atoms))


def formula_text(counts: dict) -> str:
    """{"C": 7, "H": 7, "O": 1} -> "C7H7O" (carbon, hydrogen, then alphabetical)."""
    first = [element for element in ("C", "H") if element in counts] if "C" in counts else []
    order = first + sorted(element for element in counts if element not in first)
    return "".join(f"{element}{counts[element] if counts[element] > 1 else ''}" for element in order)
