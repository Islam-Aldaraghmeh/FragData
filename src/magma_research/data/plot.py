"""Quick plots of the objects."""
from __future__ import annotations

import matplotlib.pyplot as plt
from rdkit import Chem
from rdkit.Chem import Draw


def plot_spectrum(spectrum, ax=None):
    """Stick plot of the peaks, relative intensity. Peaks with MS3 scans are red."""
    ax = ax or plt.subplots(figsize=(9, 3))[1]
    relative = spectrum.intensity / spectrum.intensity.max()
    colors = ["crimson" if peak.children else "black" for peak in spectrum.peaks]
    ax.vlines(spectrum.mz, 0, relative, colors=colors, linewidth=1.2)
    if spectrum.parent_peak is not None:
        ax.axvline(spectrum.precursor_mz, color="crimson", linestyle=":", linewidth=1)
    ax.set(xlabel="m/z", ylabel="relative intensity", ylim=(0, 1.05),
           title=f"MS{spectrum.ms_level} | {spectrum.name} | CE {spectrum.collision_energy:g} | "
                 f"precursor m/z {spectrum.precursor_mz:.4f}")
    return ax


def plot_molecule(spectrum):
    """The molecule's structure."""
    return Draw.MolToImage(Chem.MolFromSmiles(spectrum.smiles), size=(400, 300), legend=spectrum.name or "")


def plot_candidates(peak, per_row=4):
    """Every candidate of one peak: the molecule with the candidate's atoms highlighted."""
    candidates = peak.candidates
    return Draw.MolsToGridImage(
        [peak.spectrum.molecule] * len(candidates), molsPerRow=per_row, subImgSize=(260, 220),
        highlightAtomLists=[list(c.atoms) for c in candidates],
        legends=[f"{c.formula}  bond score {c.bond_score:g}" for c in candidates])
