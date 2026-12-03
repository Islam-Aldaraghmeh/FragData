"""One small molecule through candidates -> features -> every model kind -> MS3 mixture; needs no data files."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from magma_research.fragments.candidates import get_candidate_bags
from magma_research.fragments.magma import FragmentEngine, ion2mass
from magma_research.fragments.msnlib import Spectrum
from magma_research.intensity.features import FEATURE_GROUPS, candidate_feature_names, featurize_candidate_bags, group_columns
from magma_research.intensity.model import TensorStore
from magma_research.intensity.train import Run, TrainConfig, build_model, train
from magma_research.ms3.mixing import PeakMixture

SMILES = "CC(C)NCC(O)COc1cccc2ccccc12"  # propranolol
METADATA = {"adduct": "[M+H]+", "charge": 1, "collision_energy": 30.0}


@pytest.fixture(scope="module")
def case():
    """An MS2 spectrum made of eight fragment masses and the intact ion (the last peak), with its features."""
    engine = FragmentEngine(SMILES, max_tree_depth=3, max_broken_bonds=6)
    engine.generate_fragments()
    proton = ion2mass["[M+H]+"]
    fragments = np.unique(np.round(np.asarray(engine.get_frag_masses()[3], float) + proton, 4))
    mz = np.append(fragments[::max(1, len(fragments) // 8)][:8], engine.full_weight + proton)
    spectrum = Spectrum(SMILES, float(mz[-1]), 2, np.column_stack([mz, np.arange(1, len(mz) + 1)]), dict(METADATA))
    bags = get_candidate_bags(spectrum, spectra=[], peak_assignment="nearest", include_ms3=False)
    return SimpleNamespace(spectrum=spectrum, bags=bags, store=featurize_candidate_bags(spectrum, bags))


def untrained(kind, n_features):
    config = TrainConfig("test", kind=kind, hidden=16, n_layers=1, gnn_hidden=8, gnn_layers=1)
    return config, build_model(config, n_features).eval()


def test_features_cover_every_candidate(case):
    store, names = case.store, candidate_feature_names()
    assert store.n_spectra == 1 and len(store.bag_int) >= 2
    assert store.cand_feat.shape == (len(store.cand_bag), len(names))
    assert np.isfinite(store.cand_feat).all()
    assert (np.diff(store.bag_cand_ptr) >= 1).all()          # every kept peak has a candidate
    grouped = sorted(i for group in FEATURE_GROUPS for i in group_columns(names, group))
    assert grouped == list(range(len(names)))                # every feature is in exactly one group


@pytest.mark.parametrize("kind", ["linear", "mlp", "gnn"])
def test_model_predicts_a_distribution_over_peaks(case, kind):
    store = case.store
    _, model = untrained(kind, store.cand_feat.shape[1])
    batch = TensorStore(store, graph=kind == "gnn").batch(np.array([0]))
    with torch.no_grad():
        log_p, scores = model(batch, candidate_feature_names().index("ce"))
    assert log_p.shape == (len(store.bag_int),) and scores.shape == (len(store.cand_bag),)
    assert log_p.exp().sum().item() == pytest.approx(1, abs=1e-5)


def test_a_cached_run_is_loaded_under_the_requested_name(case, tmp_path):
    # Run files are named <config name>-<hash of every other setting>; the name stored inside may differ.
    store = case.store
    config, model = untrained("mlp", store.cand_feat.shape[1])
    scale = TensorStore(store)
    torch.save({"state_dict": model.state_dict(), "mean": scale.mean, "std": scale.std,
                "history": [{"epoch": 1, "val_cos": 0.5}], "config": asdict(replace(config, name="older_name")),
                "features": candidate_feature_names()}, tmp_path / f"{config.name}-{config.key('data')}.pt")
    run = train(store, {"train": np.array([0]), "val": np.array([0])}, config, "data", verbose=False, runs_dir=tmp_path)
    assert run.cfg.name == "test" and run.history[0]["val_cos"] == 0.5          # loaded, not retrained
    assert run.predict(store, np.array([0])).sum() == pytest.approx(1, abs=1e-5)


def test_peak_mixture_predicts_one_spectrum_per_candidate(case):
    store, ms2 = case.store, case.spectrum
    config, model = untrained("gnn", store.cand_feat.shape[1])
    scale = TensorStore(store)
    run = Run(config, model, scale.mean, scale.std, np.ones(store.cand_feat.shape[1], bool), history=[])
    intact = len(ms2.mz) - 1                                  # "MS3" of the intact ion: the fragment peaks again
    ms3 = Spectrum(SMILES, ms2.precursor_mz, 3, ms2.peaks[:-1], dict(METADATA))
    mixture = PeakMixture.predict(run, ms2, ms3, intact)
    assert mixture.candidates and mixture.spectra.shape == (len(mixture.candidates), len(mixture.mz))
    assert mixture.spectra.sum(1).max() == pytest.approx(1, abs=1e-5)
    weights, spread = mixture.weights("bootstrap")
    assert weights.sum() == pytest.approx(1) and (spread >= 0).all()
    assert 0 <= mixture.fit_cosine(weights) <= 1 + 1e-9
