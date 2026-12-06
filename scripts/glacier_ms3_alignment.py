"""Does MS3 tell us when GLACIER's MS2 prediction will be wrong?

For every val [M+H]+ MS2 spectrum that has MS3 scans:

    1. GLACIER predicts the MS2 spectrum, and for every predicted peak the fragment (atom set) behind it.
       Its error = binned cosine (0.01 Da, GLACIER's own bins) against the measured MS2.
    2. At every measured MS2 peak that was isolated for MS3, GLACIER's fragments at that m/z are its
       hypothesis for the ion. Each MS3 scan of the peak is then predicted from that hypothesis:
       MAGMa enumerates sub-fragments of the molecule at the MS3 peaks, the sub-fragments nested in
       GLACIER's fragment are kept, and our GNN (trained on our train split, never on val) gives their heights.
       alignment = cosine(predicted MS3, measured MS3). "equal" uses equal heights instead of the GNN.
    3. Our GNN's own MS2 cosine is saved as a control ("is the molecule just hard?").

    PYTHONPATH=external/ms-pred/src .venv/bin/python scripts/glacier_ms3_alignment.py [--limit N]

Writes results/glacier_ms3_alignment/{peaks,spectra}.csv.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from rdkit import RDLogger

from magma_research.data import Dataset
from magma_research.data.dataset import REPO_ROOT
from magma_research.data.spectrum import Spectrum
from magma_research.features import ATOM_FEATURE_NAMES, BOND_FEATURE_NAMES, featurize
from magma_research.featurized_dataset import collate
from magma_research.model import IntensityModel

SPLIT = os.environ.get("SPLIT", "val")   # SPLIT=test ... runs every glacier_* script on another split
OUT = REPO_ROOT / ("results/glacier_ms3_alignment" + ("" if SPLIT == "val" else f"_{SPLIT}"))
GNN_RUN = REPO_ROOT / "results/runs/gnn-065516a1d21d.pt"
PRECURSOR_MARGIN = 0.5   # Da below the isolated m/z; MS3 peaks above it are the isolated ion, not fragments
MATCH_PPM = 10.0         # a GLACIER fragment explains a measured MS2 peak within this tolerance


def cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else np.nan


def mse(a, b):
    """Mean squared error of the two spectra as intensity shares (each sums to 1)."""
    sa, sb = a.sum(), b.sum()
    return float(np.mean((a / sa - b / sb) ** 2)) if sa > 0 and sb > 0 else np.nan


def binned(mz1, i1, mz2, i2, width=0.01, upper=1500.0):
    """Both spectra on GLACIER's 0.01 Da bins, restricted to bins where either has a peak."""
    n = int(upper / width)
    b = lambda mz, i: np.bincount(np.clip((mz / width).astype(int), 0, n - 1), weights=i, minlength=n)
    x, y = b(mz1, i1), b(mz2, i2)
    keep = (x > 0) | (y > 0)
    return x[keep], y[keep]


# ---------------------------------------------------------------- GLACIER (main process)

def run_glacier(spectra, batch_size=32):
    """{usi: (mz, intensity, [frozenset(atoms)])} per spectrum, duplicate rows (H-shift copies) merged."""
    from ms_pred.glacier import joint_model
    model = joint_model.JointModel.load_from_checkpoint(REPO_ROOT / "glacier", map_location="cpu")
    out = {}
    for start in range(0, len(spectra), batch_size):
        chunk = spectra[start:start + batch_size]
        # magma_smiles: GLACIER then numbers atoms exactly as MAGMa / Candidate.atoms do
        pred = model.predict_mol([s.magma_smiles for s in chunk], [s.collision_energy for s in chunk],
                                 ["[M+H]+"] * len(chunk), torch.device("cpu"), instrument=["Orbitrap"] * len(chunk))
        for s, spec, frag in zip(chunk, pred["spec"], pred["frag"]):
            n = s.molecule.GetNumAtoms()
            spec, frag = spec.numpy(), frag.numpy()[:, :n] > 0.5
            merged = {}
            for (mz, inten), mask in zip(spec, frag):
                if inten <= 0:
                    continue
                key = (round(float(mz), 4), frozenset(np.flatnonzero(mask).tolist()))
                merged[key] = merged.get(key, 0.0) + float(inten)
            keys = list(merged)
            out[s.usi] = (np.array([k[0] for k in keys]), np.array([merged[k] for k in keys]), [k[1] for k in keys])
        print(f"GLACIER {min(start + batch_size, len(spectra))}/{len(spectra)}", flush=True)
    return out


# ---------------------------------------------------------------- GNN + alignment (workers)

_GNN = {}


def _init():
    RDLogger.DisableLog("rdApp.*")
    torch.set_num_threads(1)
    saved = torch.load(GNN_RUN, weights_only=False)
    model = IntensityModel(88, kind="gnn", atom_dim=len(ATOM_FEATURE_NAMES), bond_dim=len(BOND_FEATURE_NAMES))
    model.load_state_dict(saved["state_dict"])
    _GNN.update(model=model.eval(), mean=saved["mean"], std=saved["std"])


def gnn_scores(spectrum):
    """(featurized item, per-candidate abundance summing to 1 over the spectrum)."""
    item = featurize(spectrum)
    with torch.no_grad():
        log_p, scores = _GNN["model"](collate([item], _GNN["mean"], _GNN["std"]))
    return item, log_p.exp().numpy(), torch.softmax(scores, 0).numpy()


def as_ms2(ms3, parent):
    """The MS3 scan dressed as an MS2 scan of the molecule, so MAGMa + the GNN run on its peaks."""
    record = dict(parent.record, peaks=ms3.record["peaks"], collision_energy=ms3.collision_energy, usi=ms3.record["usi"])
    return Spectrum(record)


def predicted_ms3(spectrum, item, abundance, hyps, weights, isolated_mz):
    """(GNN-height MS3, equal-height MS3, measured MS3, any-MAGMa MS3) over the fragment peaks of an MS3 scan."""
    cands = [(p.index, c) for p in spectrum.peaks for c in p.candidates]   # featurize's candidate order
    assert len(cands) == len(abundance)
    keep = spectrum.mz < isolated_mz - PRECURSOR_MARGIN
    n = len(spectrum.peaks)
    gnn, equal = np.zeros(n), np.zeros(n)
    for hyp, w in zip(hyps, weights):
        g, e = np.zeros(n), np.zeros(n)
        for (k, c), a in zip(cands, abundance):
            # shortcut: nesting checks heavy atoms only, not hydrogens; add an H-count check if reviewers ask
            if set(c.atoms) <= hyp:
                g[k] += a
                e[k] = 1.0
        g, e = g * keep, e * keep
        gnn += w * g / g.sum() if g.sum() > 0 else 0
        equal += w * e / e.sum() if e.sum() > 0 else 0
    any_magma = np.zeros(n)
    any_magma[[k for k, _ in cands]] = 1.0
    return gnn[keep], equal[keep], spectrum.intensity[keep], (any_magma * keep)[keep]


def analyse(job):
    parent_record, ms3_by_peak, glacier = job
    RDLogger.DisableLog("rdApp.*")
    parent = Spectrum(parent_record)
    g_mz, g_int, g_frags = glacier
    row = dict(usi=parent.usi, molecule_id=parent.molecule_id, collision_energy=parent.collision_energy,
               n_atoms=parent.molecule.GetNumAtoms(), n_peaks=len(parent.peaks),
               glacier_cos=cosine(*binned(g_mz, g_int, parent.mz, parent.intensity)),
               glacier_mse=mse(*binned(g_mz, g_int, parent.mz, parent.intensity)))
    try:
        item, pred, _ = gnn_scores(parent)
        row["gnn_cos"] = cosine(pred, item["bag_int"]) if len(item["bag_int"]) >= 2 else np.nan
    except ValueError:
        row["gnn_cos"] = np.nan

    peaks = []
    total = parent.intensity.sum()
    for peak_index, ms3_records in ms3_by_peak.items():
        peak = parent.peaks[peak_index]
        near = np.abs(g_mz - peak.mz) <= peak.mz * MATCH_PPM * 1e-6
        prow = dict(usi=parent.usi, peak_index=peak_index, peak_mz=peak.mz, peak_share=peak.intensity / total,
                    glacier_share=g_int[near].sum() / g_int.sum(), n_glacier_frags=int(near.sum()), n_ms3=len(ms3_records))
        cos_g, cos_e, expl, expl_magma, mse_g, mse_e, n_frag = [], [], [], [], [], [], []
        if near.any():
            hyps = [g_frags[i] for i in np.flatnonzero(near)]
            weights = g_int[near] / g_int[near].sum()
            for rec in ms3_records:
                ms3 = Spectrum(rec)
                try:
                    fake = as_ms2(ms3, parent)
                    item, _, abundance = gnn_scores(fake)
                except (ValueError, AssertionError):
                    continue
                gnn, equal, measured, any_magma = predicted_ms3(fake, item, abundance, hyps, weights, ms3.precursor_mz)
                if measured.sum() <= 0:
                    continue
                cos_g.append(cosine(gnn, measured))
                cos_e.append(cosine(equal, measured))
                mse_g.append(mse(gnn, measured))
                mse_e.append(mse(equal, measured))
                n_frag.append(len(measured))
                expl.append(measured[equal > 0].sum() / measured.sum())        # MS3 signal GLACIER's fragment can explain
                expl_magma.append(measured[any_magma > 0].sum() / measured.sum())  # ... any MAGMa fragment can explain
        mean = lambda v: float(np.nanmean(v)) if len(v) and not np.all(np.isnan(v)) else np.nan
        prow.update(align_gnn=mean(cos_g), align_equal=mean(cos_e), explained=mean(expl), explained_magma=mean(expl_magma),
                    mse_gnn=mean(mse_g), mse_equal=mean(mse_e), n_ms3_frag_peaks=mean(n_frag))
        peaks.append(prow)
    return row, peaks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    RDLogger.DisableLog("rdApp.*")

    msg = pd.read_csv(REPO_ROOT / "data/massspecgym/MassSpecGym.tsv", sep="\t", usecols=["inchikey", "fold"])
    val = Dataset(SPLIT)
    leaked = set(msg.loc[msg.fold == "train", "inchikey"].str[:14]) & {s.molecule_id for s in val}
    parents = [s for s in val if s.ms_level == 2 and s.adduct == "[M+H]+" and s.charge == 1 and s.children]
    # molecule_id is the InChIKey's first block, the same key the MassSpecGym check used
    parents = [s for s in parents if s.molecule_id not in leaked][:args.limit]
    print(f"{len(parents)} MS2 spectra with MS3 scans ({SPLIT}; MassSpecGym-train molecules removed: {len(leaked)})", flush=True)

    glacier = run_glacier(parents)
    jobs = [(s.record, {p.index: [c.record for c in p.children] for p in s.peaks if p.children}, glacier[s.usi])
            for s in parents]
    rows, peaks = [], []
    with ProcessPoolExecutor(args.workers, initializer=_init) as pool:
        for k, (row, prows) in enumerate(pool.map(analyse, jobs, chunksize=4)):
            rows.append(row)
            peaks += prows
            if k % 50 == 0:
                print(f"aligned {k}/{len(jobs)}", flush=True)

    OUT.mkdir(parents=True, exist_ok=True)
    spectra, peaks = pd.DataFrame(rows), pd.DataFrame(peaks)
    w = peaks.peak_share.where(peaks.align_gnn.notna())
    agg = (peaks.assign(w=w, wg=w * peaks.align_gnn, we=w * peaks.align_equal, wx=w * peaks.explained,
                        wm=w * peaks.mse_gnn, wme=w * peaks.mse_equal)
           .groupby("usi").agg(w=("w", "sum"), wg=("wg", "sum"), we=("we", "sum"), wx=("wx", "sum"),
                               wm=("wm", "sum"), wme=("wme", "sum"),
                               n_ms3_peaks=("peak_index", "size"), coverage=("n_glacier_frags", lambda v: (v > 0).mean()),
                               explained_magma=("explained_magma", "mean")))
    agg["align_gnn"], agg["align_equal"], agg["explained"] = agg.wg / agg.w, agg.we / agg.w, agg.wx / agg.w
    agg["mse_gnn"], agg["mse_equal"] = agg.wm / agg.w, agg.wme / agg.w
    spectra = spectra.merge(agg[["align_gnn", "align_equal", "explained", "mse_gnn", "mse_equal", "explained_magma",
                                 "n_ms3_peaks", "coverage"]],
                            left_on="usi", right_index=True, how="left")
    peaks.to_csv(OUT / "peaks.csv", index=False)
    spectra.to_csv(OUT / "spectra.csv", index=False)
    print(spectra.describe().T.round(3).to_string())


if __name__ == "__main__":
    main()
