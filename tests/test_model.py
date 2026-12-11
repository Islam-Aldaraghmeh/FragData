"""featurize -> collate -> IntensityModel on a hand-made spectrum; needs no data files."""
import numpy as np
import pytest
import torch

from magma_research.data import Spectrum
from magma_research.featurized_dataset import collate
from magma_research.features import ATOM_FEATURE_NAMES, BOND_FEATURE_NAMES, candidate_feature_names, featurize
from magma_research.fragments.magma import FragmentEngine, ion2mass
from magma_research.model import LOSSES, IntensityModel

SMILES = "CC(C)NCC(O)COc1cccc2ccccc12"  # propranolol


@pytest.fixture(scope="module")
def item():
    engine = FragmentEngine(SMILES, max_tree_depth=3, max_broken_bonds=6)
    engine.generate_fragments()
    masses = np.unique(np.round(np.asarray(engine.get_frag_masses()[3], float) + ion2mass["[M+H]+"], 4))
    mz = list(masses[::max(1, len(masses) // 6)][:6]) + [engine.full_weight + ion2mass["[M+H]+"]]
    record = {"ms_level": 2, "smiles": SMILES, "inchikey": "BKIMMITUMNQMOS-UHFFFAOYSA-N", "usi": ["scan:1"],
              "collision_energy": 30.0, "precursor_mz": mz[-1], "adduct": "[M+H]+", "charge": 1,
              "peaks": [[m, 10.0 * (k + 1)] for k, m in enumerate(mz)]}
    return featurize(Spectrum(record))


def test_features_have_the_documented_shapes(item):
    n_cands = len(item["cand_bag"])
    assert item["cand_feat"].shape == (n_cands, len(candidate_feature_names())) and np.isfinite(item["cand_feat"]).all()
    assert item["atom_feat"].shape[1] == len(ATOM_FEATURE_NAMES) and item["bond_feat"].shape[1] == len(BOND_FEATURE_NAMES)
    assert item["cand_atom_len"].sum() == len(item["cand_atoms"]) and set(item["cand_bag"]) == set(range(len(item["bag_int"])))


@pytest.mark.parametrize("kind", ["linear", "mlp", "gnn"])
def test_batching_two_spectra_gives_each_its_own_prediction(item, kind):
    mean, std = item["cand_feat"].mean(0), item["cand_feat"].std(0) + 1e-6
    model = IntensityModel(len(candidate_feature_names()), kind=kind, hidden=16, n_layers=1, gnn_hidden=8, gnn_layers=1,
                           atom_dim=len(ATOM_FEATURE_NAMES), bond_dim=len(BOND_FEATURE_NAMES)).eval()
    one, two = collate([item], mean, std), collate([item, item], mean, std)
    with torch.no_grad():
        p_one, p_two = model(one)[0].exp(), model(two)[0].exp()
    n = len(item["bag_int"])
    assert p_one.sum().item() == pytest.approx(1, abs=1e-5)
    assert torch.allclose(p_two[:n], p_one, atol=1e-6) and torch.allclose(p_two[n:], p_one, atol=1e-6)  # offsets are right
    assert torch.isfinite(LOSSES["kl"](model(two)[0], two))


def test_evaluate_gives_one_for_a_perfect_model_and_skips_single_peak_spectra(item):
    from magma_research.evaluation import evaluate
    from magma_research.featurized_dataset import FeaturizedDataset

    class Perfect(torch.nn.Module):   # predicts exactly the measured spectrum
        def forward(self, batch):
            return batch.target.log(), None

    single = {**item, "bag_int": item["bag_int"][:1], "bag_mz": item["bag_mz"][:1], "bag_peak_index": item["bag_peak_index"][:1],
              "cand_bag": np.zeros_like(item["cand_bag"])}   # every candidate on one peak
    featurized = FeaturizedDataset.__new__(FeaturizedDataset)
    featurized.items, featurized.skipped = [item, single, item], []
    mean, std = item["cand_feat"].mean(0), item["cand_feat"].std(0) + 1e-6
    assert evaluate(Perfect(), featurized, mean, std, batch_size=2) == pytest.approx(1)
