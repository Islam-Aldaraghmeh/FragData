"""Statistics for results/glacier_ms3_alignment: does MS3 alignment predict GLACIER's MS2 error?

    .venv/bin/python scripts/glacier_stats.py      # prints the tables, writes stats.json
"""
import json

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, pearsonr, rankdata, spearmanr

from magma_research.data.dataset import REPO_ROOT

from glacier_ms3_alignment import OUT as DIR
SCORES = ["align_gnn", "align_equal", "explained", "mse_gnn", "mse_equal"]   # mse_*: higher = worse alignment
CONTROLS = ["gnn_cos", "n_atoms", "n_peaks", "collision_energy", "explained_magma"]
FAIL = 0.5   # a GLACIER prediction with cosine below this counts as a failure


def partial_spearman(df, x, y, controls):
    """Spearman of x and y after regressing the ranks of both on the ranks of the controls."""
    r = lambda c: rankdata(df[c])
    z = np.column_stack([np.ones(len(df))] + [r(c) for c in controls])
    resid = lambda v: v - z @ np.linalg.lstsq(z, v, rcond=None)[0]
    return pearsonr(resid(r(x)), resid(r(y)))


def auroc(score, failed):
    """Probability that a failed spectrum has a lower alignment than a good one."""
    u = mannwhitneyu(score[~failed], score[failed]).statistic
    return u / (failed.sum() * (~failed).sum())


def main():
    df = pd.read_csv(DIR / "spectra.csv").dropna(subset=SCORES + CONTROLS + ["glacier_cos", "glacier_mse"])
    out = {"n_spectra": len(df), "n_molecules": int(df.molecule_id.nunique()),
           "glacier_cos_mean": df.glacier_cos.mean(), "failure_rate": float((df.glacier_cos < FAIL).mean())}
    print(f"{len(df)} spectra, {out['n_molecules']} molecules, GLACIER mean cosine {df.glacier_cos.mean():.3f}, "
          f"{out['failure_rate']:.1%} below {FAIL}\n")

    failed = (df.glacier_cos < FAIL).to_numpy()
    for s in SCORES + ["explained_magma", "gnn_cos"]:
        rho, p = spearmanr(df[s], df.glacier_cos)
        ctrl = [c for c in CONTROLS if c != s]
        prho, pp = partial_spearman(df, s, "glacier_cos", ctrl) if s in SCORES else (np.nan, np.nan)
        auc = auroc((-df[s] if s.startswith("mse") else df[s]).to_numpy(), failed)   # low = poorly aligned
        out[s] = dict(spearman=rho, p=p, partial_spearman=prho, partial_p=pp, auroc_failure=auc)
        print(f"{s:<16} rho {rho:+.3f} (p={p:.1e})  partial rho {prho:+.3f} (p={pp:.1e})  AUROC(fail) {auc:.3f}")

    print("\nsame, against GLACIER's spectrum MSE (shares, higher = worse):")
    for s in SCORES:
        rho, p = spearmanr(df[s], df.glacier_mse)
        prho, pp = partial_spearman(df, s, "glacier_mse", CONTROLS)
        out[s].update(spearman_vs_glacier_mse=rho, partial_vs_glacier_mse=prho, partial_p_vs_glacier_mse=pp)
        print(f"{s:<16} rho {rho:+.3f} (p={p:.1e})  partial rho {prho:+.3f} (p={pp:.1e})")

    print("\nGLACIER cosine by alignment quartile (align_gnn):")
    df["quartile"] = pd.qcut(df.align_gnn, 4, labels=["Q1 worst", "Q2", "Q3", "Q4 best"])
    q = df.groupby("quartile", observed=True).agg(glacier_cos=("glacier_cos", "mean"), median=("glacier_cos", "median"),
                                                  failure_rate=("glacier_cos", lambda v: (v < FAIL).mean()),
                                                  gnn_cos=("gnn_cos", "mean"), n=("usi", "size"))
    print(q.round(3).to_string())
    out["quartiles"] = q.reset_index().astype({"quartile": str}).to_dict("records")

    # molecule-level bootstrap: spectra of one molecule are not independent
    rng = np.random.default_rng(0)
    groups = {m: g for m, g in df.groupby("molecule_id")}
    ids = list(groups)
    boot = []
    for _ in range(1000):
        sample = pd.concat([groups[m] for m in rng.choice(ids, len(ids))])
        boot.append(spearmanr(sample.align_gnn, sample.glacier_cos)[0])
    out["align_gnn"]["spearman_ci95_molecule_bootstrap"] = list(np.percentile(boot, [2.5, 97.5]))
    print(f"\nalign_gnn rho 95% CI (molecule bootstrap): {np.percentile(boot, [2.5, 97.5]).round(3)}")

    # Peak level: GLACIER's intensity error at the very peak whose fragment MS3 checks
    peaks = pd.read_csv(DIR / "peaks.csv").dropna(subset=SCORES + ["n_ms3_frag_peaks"])
    peaks["err"] = (np.log(peaks.glacier_share + 1e-4) - np.log(peaks.peak_share + 1e-4)).abs()
    peaks = peaks.merge(df[["usi", "molecule_id"] + CONTROLS], on="usi")
    peak_controls = ["peak_share", "n_glacier_frags", "n_ms3_frag_peaks", "gnn_cos", "n_atoms", "collision_energy"]
    out["peak_level"] = {"n_peaks": len(peaks), "error": "|log GLACIER share - log measured share|", "controls": peak_controls}
    pgroups = {m: g for m, g in peaks.groupby("molecule_id")}
    pids = list(pgroups)
    print(f"\npeak level ({len(peaks)} peaks), error = |log GLACIER share - log measured share|:")
    for s in SCORES:
        rho, p = spearmanr(peaks[s], peaks.err)
        prho, pp = partial_spearman(peaks, s, "err", peak_controls)
        boot = [partial_spearman(pd.concat([pgroups[m] for m in rng.choice(pids, len(pids))]), s, "err", peak_controls)[0]
                for _ in range(300)]
        ci = np.percentile(boot, [2.5, 97.5])
        r, rp = pearsonr(peaks[s], peaks.err)
        rboot = [pearsonr(*(lambda d: (d[s], d.err))(pd.concat([pgroups[m] for m in rng.choice(pids, len(pids))])))[0] for _ in range(300)]
        rci = np.percentile(rboot, [2.5, 97.5])
        out["peak_level"][s] = dict(spearman=rho, p=p, partial_spearman=prho, partial_p=pp, partial_ci95_molecule_bootstrap=list(ci),
                                    pearson=r, pearson_p=rp, pearson_ci95_molecule_bootstrap=list(rci))
        print(f"  {s:<12} rho {rho:+.3f} (p={p:.1e})  partial rho {prho:+.3f} (p={pp:.1e}, 95% CI {ci.round(3)})  "
              f"pearson r {r:+.3f} (p={rp:.1e}, 95% CI {rci.round(3)})")
    peaks["quartile"] = pd.qcut(peaks.align_gnn, 4, labels=["Q1 worst", "Q2", "Q3", "Q4 best"])
    pq = peaks.groupby("quartile", observed=True).err.agg(["mean", "median", "size"])
    print(pq.round(3).to_string())
    out["peak_level"]["quartiles"] = pq.reset_index().astype({"quartile": str}).to_dict("records")
    peaks.to_csv(DIR / "peaks_with_error.csv", index=False)

    # Does MS3 know something the bond-score heuristic does not?
    bond = peaks.merge(pd.read_csv(DIR / "peaks_bond.csv"), on=["usi", "peak_index"]).dropna(subset=["heuristic_agrees"])
    bond["heuristic_agrees"] = bond.heuristic_agrees.astype(bool)
    heur = ["top_bond_score", "top_n_breaks", "heuristic_agrees"]
    out["bond_score"] = {"n_peaks": len(bond), "heuristic_agrees_rate": float(bond.heuristic_agrees.mean())}
    print(f"\nbond score ({len(bond)} peaks; heuristic pick = GLACIER's fragment at {bond.heuristic_agrees.mean():.1%}):")
    for h in ["top_bond_score", "top_n_breaks", "mean_bond_score"]:
        rho, p = spearmanr(bond[h], bond.err)
        prho, pp = partial_spearman(bond, h, "err", peak_controls)
        out["bond_score"][h] = dict(spearman=rho, p=p, partial_spearman=prho, partial_p=pp)
        print(f"  {h:<16} vs error: rho {rho:+.3f} (p={p:.1e})  partial rho {prho:+.3f} (p={pp:.1e})")
    agree, disagree = bond.err[bond.heuristic_agrees], bond.err[~bond.heuristic_agrees]
    print(f"  error when heuristic agrees with GLACIER {agree.mean():.3f} (n={len(agree)}), disagrees {disagree.mean():.3f} (n={len(disagree)})")
    for s in SCORES:
        prho, pp = partial_spearman(bond, s, "err", peak_controls + heur)
        sub = bond[bond.heuristic_agrees]
        srho, sp = partial_spearman(sub, s, "err", peak_controls + ["top_bond_score", "top_n_breaks"])
        out["bond_score"][s] = dict(partial_with_bond_controls=prho, p=pp, partial_where_heuristic_agrees=srho, p_agrees=sp,
                                    n_agrees=len(sub))
        print(f"  {s:<12} partial rho + bond controls {prho:+.3f} (p={pp:.1e});  where heuristic agrees: {srho:+.3f} (p={sp:.1e}, n={len(sub)})")
    sub = bond[bond.heuristic_agrees].copy()
    sub["quartile"] = pd.qcut(sub.align_gnn, 4, labels=["Q1 worst", "Q2", "Q3", "Q4 best"])
    bq = sub.groupby("quartile", observed=True).err.agg(["mean", "median", "size"])
    print("  error by alignment quartile, only peaks where bond score agrees with GLACIER:")
    print(bq.round(3).to_string())
    out["bond_score"]["quartiles_where_heuristic_agrees"] = bq.reset_index().astype({"quartile": str}).to_dict("records")
    bond.to_csv(DIR / "peaks_with_bond.csv", index=False)

    # Post hoc: by how many bonds GLACIER's fragment breaks (3 strata tested; report as exploratory)
    print("  by broken bonds of GLACIER's fragment (exploratory), controls + bond score + heuristic agreement:")
    strat_controls = peak_controls + ["top_bond_score", "heuristic_agrees"]
    bond["heuristic_agrees"] = bond.heuristic_agrees.astype(float)
    for nb in (1, 2, 3):
        g = bond[bond.top_n_breaks.clip(upper=3) == nb]
        prho, pp = partial_spearman(g, "align_gnn", "err", strat_controls)
        gg = {m: x for m, x in g.groupby("molecule_id")}
        boot = [partial_spearman(pd.concat([gg[m] for m in rng.choice(list(gg), len(gg))]), "align_gnn", "err", strat_controls)[0]
                for _ in range(300)]
        ci = np.percentile(boot, [2.5, 97.5])
        q = pd.qcut(g.align_gnn, 4, labels=False)
        out["bond_score"][f"breaks_{nb}{'+' if nb == 3 else ''}"] = dict(
            n=len(g), mean_error=g.err.mean(), partial_spearman=prho, p=pp, ci95=list(ci),
            error_worst_quartile=g.err[q == 0].mean(), error_best_quartile=g.err[q == 3].mean())
        print(f"    {nb}{'+' if nb == 3 else ' '} breaks n={len(g):<5} error {g.err.mean():.2f}  align_gnn partial rho {prho:+.3f} "
              f"(p={pp:.1e}, CI {ci.round(3)})  error worst/best quartile {g.err[q == 0].mean():.2f}/{g.err[q == 3].mean():.2f}")

    (DIR / "stats.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
