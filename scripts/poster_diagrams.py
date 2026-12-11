"""SVG pieces for the poster diagrams, from one real val molecule (chosen in Poster/poster.html's build notes).

    PYTHONPATH=external/ms-pred/src .venv/bin/python scripts/poster_diagrams.py
    -> Poster/img/{mol,frag_good,frag_bad,ms2,ms3_good,ms3_bad}.svg + Poster/img/example.json
"""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D

sys.path.insert(0, str(__import__("pathlib").Path(__file__).parent))
from glacier_ms3_alignment import MATCH_PPM, PRECURSOR_MARGIN, _GNN, _init, as_ms2, cosine, gnn_scores, predicted_ms3, run_glacier  # noqa: E402
from magma_research.data import Dataset  # noqa: E402
from magma_research.data.dataset import REPO_ROOT  # noqa: E402

USI = "mzspec:MSV000094528:20240502_pluskal_enamine_5007_M22_id_MSn_positive_20240503132422:279"
OUT = REPO_ROOT / "Poster/img"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#15222b", "#4a5f6b"
plt.rcParams.update({"font.family": ["Avenir Next", "Helvetica Neue", "Arial"], "font.size": 24, "svg.fonttype": "none"})


def draw_mol(mol, atoms, path, size=(520, 360), color=(0.15, 0.49, 0.88)):
    d = rdMolDraw2D.MolDraw2DSVG(*size)
    o = d.drawOptions()
    o.clearBackground = False
    o.bondLineWidth = 3
    o.fixedFontSize = 26
    o.setHighlightColour((*color, 0.35))
    o.highlightRadius = 0.45
    bonds = [b.GetIdx() for b in mol.GetBonds() if b.GetBeginAtomIdx() in atoms and b.GetEndAtomIdx() in atoms]
    rdMolDraw2D.PrepareAndDrawMolecule(d, mol, highlightAtoms=list(atoms), highlightBonds=bonds)
    d.FinishDrawing()
    path.write_text(d.GetDrawingText())


def spectrum_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED)
    ax.set_yticks([])


def main():
    OUT.mkdir(exist_ok=True)
    s = next(s for s in Dataset("val") if s.usi == USI)
    mol = s.molecule
    g_mz, g_int, g_frags = run_glacier([s])[s.usi]
    _init()

    # which MS3-isolated peaks align best / worst with GLACIER's fragment
    keep = {}
    for peak in s.peaks:
        if not peak.children:
            continue
        near = np.flatnonzero(np.abs(g_mz - peak.mz) <= peak.mz * MATCH_PPM * 1e-6)
        if len(near) != 1:
            continue
        hyp, w = [g_frags[near[0]]], np.array([1.0])
        best = None
        for ms3 in peak.children:
            fake = as_ms2(ms3, s)
            try:
                item, _, abundance = gnn_scores(fake)
            except (ValueError, AssertionError):
                continue
            pred, _, measured, _ = predicted_ms3(fake, item, abundance, hyp, w, ms3.precursor_mz)
            c = cosine(pred, measured)
            if np.isfinite(c) and (best is None or len(measured) > len(best[2])):
                best = (c, fake.mz[fake.mz < ms3.precursor_mz - PRECURSOR_MARGIN], measured, pred, ms3.collision_energy)
        if best:
            keep[peak.index] = (hyp[0], g_int[near[0]] / g_int.sum(), *best)
    good = max(keep, key=lambda k: keep[k][2])
    bad = min(keep, key=lambda k: keep[k][2])
    print("good peak", s.peaks[good].mz, keep[good][2], "| bad peak", s.peaks[bad].mz, keep[bad][2])

    # 1. molecule + fragments
    draw_mol(mol, [], OUT / "mol.svg")
    draw_mol(mol, keep[good][0], OUT / "frag_good.svg", size=(360, 260))
    draw_mol(mol, keep[bad][0], OUT / "frag_bad.svg", size=(360, 260), color=(0.96, 0.45, 0.19))

    # 2. GLACIER's predicted MS2 with the two peaks marked
    fig, ax = plt.subplots(figsize=(9, 4.6))
    top = g_int > 0.02 * g_int.max()
    ax.vlines(g_mz[top], 0, g_int[top] / g_int.max(), color="#9fb3c0", linewidth=3)
    ax.set_ylim(0, 1.3)
    for k, col, label in ((good, BLUE, "well explained"), (bad, ORANGE, "poorly explained")):
        mz, h = s.peaks[k].mz, keep[k][1] / (g_int.max() / g_int.sum())
        ax.vlines(mz, 0, h, color=col, linewidth=7)
        ax.annotate(f"m/z {mz:.1f}", (mz, h), xytext=(0, 8), textcoords="offset points", ha="center", color=col, fontweight="bold", fontsize=26)
    spectrum_axes(ax)
    ax.set_xlabel("m/z", color=MUTED)
    ax.set_ylabel("predicted\nintensity", color=MUTED)
    ax.set_title(f"GLACIER's predicted MS2 ({s.collision_energy:.0f} eV)", loc="left", color=INK, fontweight="bold", fontsize=26, pad=12)
    ax.xaxis.set_major_locator(plt.MaxNLocator(5))
    fig.savefig(OUT / "ms2.svg", bbox_inches="tight")

    # 3. measured vs expected MS3 for the two peaks (mirror plot)
    for k, name, col in ((good, "ms3_good", BLUE), (bad, "ms3_bad", ORANGE)):
        _, _, c, mz, measured, pred, ce = keep[k]
        fig, ax = plt.subplots(figsize=(6.2, 4.6))
        ax.vlines(mz, 0, measured / measured.max(), color=INK, linewidth=5, label="measured MS3")
        ax.vlines(mz, 0, -pred / pred.max() if pred.max() > 0 else 0 * pred, color=col, linewidth=5, label="expected from GLACIER's fragment")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_ylim(-1.2, 1.35)
        spectrum_axes(ax)
        ax.set_xlabel("m/z", color=MUTED)
        ax.text(0.02, 0.88, "measured", transform=ax.transAxes, color=INK, fontweight="bold")
        ax.text(0.02, 0.04, "expected", transform=ax.transAxes, color=col, fontweight="bold")
        ax.set_title(f"alignment = {c:.2f}", loc="left", color=col, fontweight="bold", fontsize=28, pad=14)
        ax.xaxis.set_major_locator(plt.MaxNLocator(4))
        fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")

    # 4. recursion row: measured MS2 (big peak marked) -> that ion (MAGMa's one-cut candidate) -> its measured MS3
    big = max(s.peaks, key=lambda pk: pk.intensity if pk.children else 0)
    ion = min(big.candidates, key=lambda c: (c.n_cuts, c.bond_score))
    draw_mol(mol, ion.atoms, OUT / "frag_ion.svg", size=(360, 260), color=(0.12, 0.24, 0.31))
    ms3 = max(big.children, key=len)
    for name, spec, mark, title in (("ms2_measured", s, big.mz, f"MS2 of the molecule ({s.collision_energy:.0f} eV)"),
                                    ("ms3_measured", ms3, None, f"MS3 of the m/z {big.mz:.1f} ion ({ms3.collision_energy:.0f} eV)")):
        fig, ax = plt.subplots(figsize=(7.5, 4.2))
        h = spec.intensity / spec.intensity.max()
        ax.vlines(spec.mz, 0, h, color="#9fb3c0" if mark else INK, linewidth=3)
        if mark:
            k = int(np.argmin(np.abs(spec.mz - mark)))
            ax.vlines(spec.mz[k], 0, h[k], color=INK, linewidth=7)
            ax.annotate(f"m/z {mark:.1f}", (spec.mz[k], h[k]), xytext=(0, 8), textcoords="offset points", ha="center", color=INK, fontweight="bold", fontsize=26)
        ax.set_ylim(0, 1.3)
        spectrum_axes(ax)
        ax.set_xlabel("m/z", color=MUTED)
        ax.set_ylabel("measured\nintensity", color=MUTED)
        ax.set_title(title, loc="left", color=INK, fontweight="bold", fontsize=26, pad=12)
        ax.xaxis.set_major_locator(plt.MaxNLocator(5))
        fig.savefig(OUT / f"{name}.svg", bbox_inches="tight")
    print("recursion peak", big.mz, ion.formula, ion.smiles, "cuts", ion.n_cuts, "| MS3", ms3.collision_energy, len(ms3), "peaks")

    (OUT / "example.json").write_text(json.dumps(dict(usi=USI, smiles=s.magma_smiles, name=s.name, ce=s.collision_energy,
                                                      good=dict(mz=s.peaks[good].mz, align=keep[good][2]),
                                                      bad=dict(mz=s.peaks[bad].mz, align=keep[bad][2])), indent=1))


if __name__ == "__main__":
    main()
