"""Bond score (the ms-pred / MAGMa heuristic) of GLACIER's fragment at every MS3-isolated MS2 peak.

    bond score of a fragment = sum over its broken bonds of bond-type weight x (2 if C-C else 1); lower = easier
    heuristic pick for a peak = among MAGMa's candidates, smallest mass error, then lowest bond score (ties kept)

Per peak: GLACIER's top fragment's bond score and number of broken bonds, the intensity-weighted mean bond
score over GLACIER's fragments at the peak, and whether the heuristic's pick is GLACIER's top fragment.

    PYTHONPATH=external/ms-pred/src .venv/bin/python scripts/glacier_bond_score.py
    -> results/glacier_ms3_alignment/peaks_bond.csv  (join on usi, peak_index)
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from rdkit import RDLogger

from glacier_ms3_alignment import MATCH_PPM, OUT, SPLIT, run_glacier
from magma_research.data import Dataset
from magma_research.data.dataset import REPO_ROOT
from magma_research.data.spectrum import Spectrum
from magma_research.fragments.magma import FragmentEngine


def peak_rows(job):
    record, peak_indices, (g_mz, g_int, g_frags) = job
    RDLogger.DisableLog("rdApp.*")
    s = Spectrum(record)
    engine = FragmentEngine(s.magma_smiles, max_tree_depth=0, max_broken_bonds=0)
    assert engine.smiles == s.magma_smiles     # same atom order as GLACIER's fragments
    mask = lambda atoms: sum(1 << int(a) for a in atoms)
    rows = []
    for k in peak_indices:
        peak = s.peaks[k]
        near = np.flatnonzero(np.abs(g_mz - peak.mz) <= peak.mz * MATCH_PPM * 1e-6)
        if not len(near):
            continue
        scored = [engine.score_fragment(mask(g_frags[i])) for i in near]   # (broken bonds, bond score)
        w = g_int[near] / g_int[near].sum()
        top = int(np.argmax(w))
        row = dict(usi=s.usi, peak_index=k, top_bond_score=scored[top][1], top_n_breaks=scored[top][0],
                   mean_bond_score=float(np.dot(w, [sc for _, sc in scored])))
        cands = peak.candidates
        if cands:
            err = np.array([abs(c.mass_error_ppm) for c in cands])
            closest = [c for c, e in zip(cands, err) if e <= err.min() + 1e-6]
            best = min(c.bond_score for c in closest)
            picks = {frozenset(a) for c in closest if c.bond_score == best for a in c.all_atoms}
            row.update(heuristic_agrees=g_frags[near[top]] in picks,
                       glacier_in_magma=any(g_frags[near[top]] == frozenset(a) for c in cands for a in c.all_atoms),
                       heuristic_best_bond_score=best, n_magma_candidates=len(cands))
        rows.append(row)
    return rows


def main():
    RDLogger.DisableLog("rdApp.*")
    usis = set(pd.read_csv(OUT / "spectra.csv").usi)        # exactly the spectra of the main run
    parents = [s for s in Dataset(SPLIT) if s.usi in usis and s.adduct == "[M+H]+" and s.charge == 1]   # same filter as the main run
    glacier = run_glacier(parents)
    jobs = [(s.record, [p.index for p in s.peaks if p.children], glacier[s.usi]) for s in parents]
    with ProcessPoolExecutor(12) as pool:
        rows = [r for rs in pool.map(peak_rows, jobs, chunksize=8) for r in rs]
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "peaks_bond.csv", index=False)
    print(df.describe(include="all").T.round(3).to_string())


if __name__ == "__main__":
    main()
