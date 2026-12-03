"""Compare GLACIER/ms-pred's bond-score peak assignment with the MS3 mixing scores.

The heuristic (ms-pred ``magma/run_magma.py``, "Step 3: Make all assignments"):

    bond score of a fragment = sum over its broken bonds of
        TYPEW[bond type] * HETEROW[bond touches a non-carbon atom]
        TYPEW   = single 1, double 2, aromatic 2, triple 3
        HETEROW = 2 for a C-C bond, 1 otherwise        (lower = easier to break)

    for a peak: keep the fragments with the smallest mass error, then of those
    the ones with the lowest bond score. Every tie is kept.

Our score: exactly the notebook (``notebooks/02_ms3_mixing.ipynb``). One predicted
spectrum per candidate on the m/z values of the peak's MS3 scan with the most
peaks, then plain non-negative least squares. Candidates whose predicted
spectrum is identical to the top-scoring one are tied with it, because the
solver puts the weight on any one of them.

    python -m magma_research.ms3.bond_score                  # all validation molecules
    python -m magma_research.ms3.bond_score --molecules 100

Results are cached per molecule in ``data/cache/bond_score_comparison/`` under the
method version and the model, so a run only computes molecules it has not seen. The
N-molecule subset is the first N of one fixed shuffled order per seed: 100 is inside 200.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import comb

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import HTML, display
from rdkit import rdBase

from ..fragments.candidates import find_ms3_children
from ..fragments.drawing import plot_candidate_rows, plot_smiles
from ..intensity import experiments as EXP
from ..intensity.workspace import Workspace
from ..paths import CACHE_DIR
from .mixing import SOLVERS, PeakMixture, most_peaks, worker_run
from .molecule_cache import cached_molecules, molecule_order
from .records import load_validation_records, target_scans

# Version of everything that decides a row of the table (PeakMixture.predict, score_peak,
# compare_peak, MAGMa settings). Cached results are stored under it: CHANGE IT whenever
# one of those changes, otherwise old results are reused.
METHOD = "v2"
COLUMNS = ("mol_id", "usi", "inchikey", "peak_index", "peak_mz", "ms3_ce", "n_candidates", "n_ms3_peaks",
           "ms3_explainable", "status", "n_heuristic", "n_ours", "match", "chance", "our_score_on_heuristic",
           "fit_cosine", "min_bond_score", "bond_score_of_our_top")
SAME_SPECTRUM = 0.9999  # cosine above which two predicted spectra count as identical


def score_peak(mixture, solver="nnls"):
    """Both scores for the candidates of one peak (a ``PeakMixture``).

    Returns ``chosen`` (the heuristic's picks, all ties), ``bond_score``, ``score``
    (non-negative weights normalized to sum 1; all zero if nothing fits), ``spread``
    (their uncertainty; zeros for the plain solver), ``similar`` (which candidates
    have the same predicted spectrum) and ``ours`` (our top candidate and everything
    tied with it). ``solver`` is passed to ``mixing.mixing_weights``.
    """
    candidates, spectra = mixture.candidates, mixture.spectra
    ppm = np.abs([c.mass_error_ppm for c in candidates])
    bond_score = np.array([c.bond_score for c in candidates])
    closest = np.isclose(ppm, ppm.min(), rtol=0, atol=1e-6)
    chosen = closest & (bond_score == bond_score[closest].min())
    score, spread = mixture.weights(solver)
    with np.errstate(all="ignore"):  # numpy's Accelerate matmul emits spurious warnings
        norm = np.linalg.norm(spectra, axis=1)
        unit = spectra / np.where(norm > 0, norm, 1.0)[:, None]
        similar = (unit @ unit.T >= SAME_SPECTRUM) & (norm > 0)[:, None] & (norm > 0)[None, :]
    top = (score >= score.max() - 1e-9) & (score > 0)
    return {"chosen": chosen, "bond_score": bond_score, "score": score, "spread": spread, "similar": similar,
            "ours": top | similar[:, top].any(1)}


def compare_peak(mixture, solver="nnls"):
    """One row of the comparison table for one peak."""
    n, measured = len(mixture.candidates), mixture.measured
    row = {"n_candidates": n, "n_ms3_peaks": len(measured),
           # share of the MS3 intensity that sits on peaks some candidate has a piece at
           "ms3_explainable": float(measured[mixture.spectra.sum(0) > 0].sum()) if n else 0.0}
    if n == 0:
        return {**row, "status": "no_candidate"}
    s = score_peak(mixture, solver)
    chosen, ours = s["chosen"], s["ours"]
    if s["score"].sum() <= 0:
        return {**row, "status": "no_score", "n_heuristic": int(chosen.sum())}
    like_chosen = chosen | s["similar"][:, chosen].any(1)
    h, t = int(chosen.sum()), int(ours.sum())
    return {
        **row, "status": "single_candidate" if n == 1 else "compared",
        "n_heuristic": h, "n_ours": t, "match": bool((chosen & ours).any()),
        "chance": 1 - comb(n - t, h) / comb(n, h),   # a random pick of the same size hitting our top set
        "our_score_on_heuristic": float(s["score"][like_chosen].sum()),
        "fit_cosine": mixture.fit_cosine(s["score"]),
        "min_bond_score": float(s["bond_score"].min()), "bond_score_of_our_top": float(s["bond_score"][ours].min()),
    }


def _work_molecule(job):
    """All MS3-linked MS2 peaks of one molecule -> (molecule id, {"rows": [...], "skipped": [...]})."""
    run_path, mol_id, features, solver = job
    rows, skipped = [], []
    for records, targets in features:
        for ms2, related in target_scans(records, targets):
            usi = ms2.metadata["usi"][0]
            try:
                linked = find_ms3_children(ms2, spectra=related)
                found = []
                for peak, scans in sorted(linked.items()):
                    mixture = PeakMixture.predict(worker_run(run_path), ms2, most_peaks(scans), int(peak))
                    found.append({"usi": usi, "inchikey": ms2.metadata.get("inchikey"),
                                  "peak_index": int(peak), "peak_mz": mixture.peak_mz,
                                  "ms3_ce": float(mixture.ms3.metadata["collision_energy"]),
                                  **compare_peak(mixture, solver)})
            except (ValueError, AssertionError) as error:  # e.g. unsupported adduct: record it, keep none of its peaks
                skipped.append({"usi": usi, "reason": str(error)})
                continue
            rows += found
    clean = lambda v: None if isinstance(v, float) and not np.isfinite(v) else v
    return mol_id, {"rows": [{k: clean(v) for k, v in row.items()} for row in rows], "skipped": skipped}


def cache_dir(run, solver="nnls"):
    """Per-molecule results of this method version with this model (one folder per solver)."""
    return CACHE_DIR / "bond_score_comparison" / (f"{METHOD}_{run.path.stem}" + ("" if solver == "nnls" else f"_{solver}"))


def comparison_table(run, validation, molecules=None, seed=0, workers=8, force=False, cache=None,
                     solver="nnls"):
    """One row per MS3-linked MS2 peak of the first ``molecules`` validation molecules in the
    seed's fixed order (None, or more than there are = all of them).

    Results are cached per molecule (``molecule_cache``): only molecules not
    computed before are computed, a 100-molecule run is reused by a 200-molecule run, and
    an interrupted run continues where it stopped. ``validation`` comes from
    ``records.load_validation_records(run)``; the test set stays held out.
    ``solver`` ("nnls" or "bootstrap") chooses how the MS3 scores are computed
    (``mixing.mixing_weights``); each solver has its own cache.
    """
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}")
    if validation.model != run.path.stem:
        raise ValueError("These validation records belong to a different model")
    order = molecule_order(validation.molecules, seed)
    picked = order if molecules is None else order[:max(0, int(molecules))]
    features = validation.by_molecule

    def compute(missing):
        print(f"computing {len(missing):,} of {len(picked):,} molecules ({len(picked) - len(missing):,} cached)", flush=True)
        for mol_id in missing:
            if mol_id not in features:  # a validation molecule without MS2/MS3 records
                yield mol_id, {"rows": [], "skipped": []}
        jobs = [(run.path, mol_id, features[mol_id], solver) for mol_id in missing if mol_id in features]
        if not jobs:
            return
        pool = ProcessPoolExecutor(max_workers=workers)
        try:
            futures = [pool.submit(_work_molecule, job) for job in jobs]
            for done, future in enumerate(as_completed(futures), start=1):
                yield future.result()
                if done % 100 == 0 or done == len(jobs):
                    print(f"  {done:,} / {len(jobs):,}", flush=True)
        finally:  # on an error or interrupt, drop the queued molecules instead of finishing them
            pool.shutdown(wait=False, cancel_futures=True)

    stamp = {"method": METHOD, "model": run.path.stem}
    if solver != "nnls":
        stamp["solver"] = solver
    results = cached_molecules(cache or cache_dir(run, solver), picked, compute, stamp, force=force)
    rows = [{"mol_id": mol_id, **row} for mol_id in picked for row in results[mol_id]["rows"]]
    table = pd.DataFrame(rows).reindex(columns=COLUMNS)
    table.attrs.update(molecules=len(picked), skipped_spectra=sum(len(results[m]["skipped"]) for m in picked))
    return table


def report(table):
    """Print how often the bond-score pick is (among) the top MS3-scored candidate(s)."""
    compared = table[table["status"] == "compared"]
    tied = compared["n_ours"] > 1
    line = lambda name, t: print(f"  {name:<34}{len(t):>6,} peaks   " + (
        f"{t['match'].mean():6.1%}   (chance {t['chance'].mean():.1%})" if len(t) else "     -"))
    print(f"{table.attrs.get('molecules', table['mol_id'].nunique()):,} validation molecules "
          f"({table['mol_id'].nunique():,} with MS3-linked peaks), {len(table):,} MS3-linked MS2 peaks, "
          f"{len(compared):,} with at least 2 candidates and an MS3 score")
    if table.attrs.get("skipped_spectra"):
        print(f"({table.attrs['skipped_spectra']} MS2 spectra skipped, e.g. unsupported adduct)")
    print("\nLowest bond score is (among) the highest MS3-scored candidate(s):")
    line("all peaks", compared)
    line("our top is a single candidate", compared[~tied])
    line("our top is a tie", compared[tied])


def show_example(run, features, table, agree, seed=0, max_candidates=6, solver="nnls"):
    """Display one random peak where the bond-score pick and the top MS3 score agree (or not):
    the molecule, its MS2 and MS3, then every candidate with both scores, its predicted
    spectrum and the measured MS3, highest MS3 score first."""
    pool = table[(table["status"] == "compared") & (table["match"] == agree) & (table["n_candidates"] <= max_candidates)]
    if not len(pool):
        raise ValueError("No peak of this kind in the table")
    pool = pool.sort_values(["usi", "peak_index"])  # the choice depends on the seed, not on the table's row order
    row = pool.iloc[np.random.default_rng(seed).integers(len(pool))]
    peak = int(row["peak_index"])
    records = next(records for records, targets in features if row["usi"] in targets)
    ms2, related = target_scans(records, {row["usi"]})[0]
    ms3 = most_peaks(find_ms3_children(ms2, spectra=related)[peak])
    with rdBase.BlockLogs():  # MAGMa's InChI round trip logs stereo warnings
        mixture = PeakMixture.predict(run, ms2, ms3, peak)
    s = score_peak(mixture, solver)

    figure, (top, middle, bottom) = plt.subplots(3, 1, figsize=(10, 8), gridspec_kw={"height_ratios": [1.5, 1, 1]})
    top.imshow(np.asarray(plot_smiles(ms2.smiles, size=(520, 300))))
    top.axis("off")
    top.set_title(f"{'AGREE' if agree else 'DISAGREE'}  |  {ms2.metadata.get('compound_name')}  |  "
                  f"peak m/z {ms2.mz[peak]:.4f}  |  fit cosine {row['fit_cosine']:.2f}", loc="left", fontsize=10)
    middle.vlines(ms2.mz, 0, ms2.intensity / ms2.intensity.max(), color="black", linewidth=1)
    middle.vlines(ms2.mz[peak], 0, ms2.intensity[peak] / ms2.intensity.max(), color="crimson", linewidth=2.5,
                  label=f"linked peak, m/z {ms2.mz[peak]:.4f}")
    middle.set_ylabel(f"MS2 (CE {ms2.metadata['collision_energy']:g})")
    middle.legend()
    bottom.vlines(ms3.mz, 0, ms3.intensity / ms3.intensity.max(), color="black", linewidth=1)
    bottom.axvline(ms2.mz[peak], color="crimson", linestyle=":", linewidth=1)
    bottom.set_ylabel(f"MS3 (CE {ms3.metadata['collision_energy']:g})")
    bottom.set_xlabel("m/z")
    bottom.set_xlim(middle.get_xlim())
    plt.tight_layout()
    plt.show()

    captions = [[f"bond score {b:g}" + ("  ← lowest" if c else ""),
                 f"MS3 score {w:.2f}" + (f" ± {e:.2f}" if solver != "nnls" else "") + ("  ← highest" if o else "")]
                for b, c, w, e, o in zip(s["bond_score"], s["chosen"], s["score"], s["spread"], s["ours"])]
    display(HTML('<div style="height:40px"></div>'))
    display(plot_candidate_rows(mixture.candidates, mixture.mz, mixture.spectra, captions, measured=mixture.measured,
                                order=np.argsort(-s["score"], kind="stable")))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--molecules", type=int, default=None, help="default: all validation molecules")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--force", action="store_true", help="recompute even if cached")
    parser.add_argument("--solver", default="nnls", choices=SOLVERS)
    args = parser.parse_args(argv)
    data = Workspace.load(verbose=False)
    run = data.train(EXP.get("gnn"), verbose=False)
    validation = load_validation_records(run, data=data)
    report(comparison_table(run, validation, args.molecules, args.seed, args.workers, args.force, solver=args.solver))


if __name__ == "__main__":
    main()
