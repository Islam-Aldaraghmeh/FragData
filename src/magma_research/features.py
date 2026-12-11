"""Features of one MS2 spectrum's candidates, as the model reads them.

featurize(spectrum) returns one dict of numpy arrays per spectrum:

    cand_feat     [candidates, 88]  the candidate features below, one row per candidate
    cand_bag      [candidates]      which peak (0, 1, ... among the peaks with candidates) it explains
    cand_atoms    [sum of sizes]    each candidate's atoms in the molecule graph, concatenated;
    cand_atom_len [candidates]      ... and how many belong to each candidate
    cut_row, cut_in, cut_out        every broken bond: its candidate, the atom inside and the atom outside
    atom_feat     [atoms, 23]       the molecule graph in MAGMa's atom order (ATOM_FEATURE_NAMES)
    edge          [2, bonds]        its bonds as atom pairs
    bond_feat     [bonds, 6]        (BOND_FEATURE_NAMES)
    bag_mz, bag_int, bag_peak_index the peaks with candidates: m/z, measured intensity (the target), index

Only peaks with at least one candidate are kept: the model can only put intensity there.
No feature reads a measured intensity. Every feature comes from the molecule graph, the
candidate's formula and atoms, and the peak's m/z; they are the same 88 features, in the
same order, as the trained models in results/runs.
"""
from __future__ import annotations

from collections import Counter
from types import SimpleNamespace

import numpy as np
from rdkit import Chem

from .fragments.chemistry import formula_counts

ELEMENTS = ("C", "N", "O", "S", "P", "F", "Cl", "Br", "I")
HYBRIDIZATIONS = ("SP", "SP2", "SP3")

FORMULA_ELEMENTS = ("C", "H", "N", "O", "S", "F", "Cl", "Br")
HALOGENS = ("F", "Cl", "Br", "I")

# Named neutral losses (precursor ion formula minus fragment ion formula).
NAMED_LOSSES = {
    "H2O": {"H": 2, "O": 1}, "NH3": {"N": 1, "H": 3}, "CO": {"C": 1, "O": 1},
    "CO2": {"C": 1, "O": 2}, "H2O+CO": {"C": 1, "H": 2, "O": 2}, "CH3OH": {"C": 1, "H": 4, "O": 1},
    "CH2O": {"C": 1, "H": 2, "O": 1}, "HCN": {"C": 1, "H": 1, "N": 1},
    "HNCO": {"C": 1, "H": 1, "N": 1, "O": 1}, "CH5N": {"C": 1, "H": 5, "N": 1},
    "C2H2O": {"C": 2, "H": 2, "O": 1}, "C2H4": {"C": 2, "H": 4}, "HF": {"H": 1, "F": 1},
    "HCl": {"H": 1, "Cl": 1}, "H2S": {"H": 2, "S": 1}, "SO2": {"S": 1, "O": 2},
}
DH_BINS = tuple(range(-3, 5))  # H on ion minus H on its atoms; +1 = plain protonated cleavage
CUT_PAIRS = ("C-C", "C-N", "C-O", "C-S", "C-X", "N-S", "O-S", "other")  # broken-bond categories
ATOM_COUNTS = ("aromatic", "in_ring", "basic_n", "arom_n", "amide_n", "formal_charge", "carbonyl", "total_h")

ATOM_FEATURE_NAMES = (
    *[f"el={e}" for e in ("other", *ELEMENTS)], *[f"hyb={h}" for h in ("other", *HYBRIDIZATIONS)],
    "total_h", "degree", "formal_charge", "aromatic", "in_ring", "carbonyl", "basic_n",
    "arom_n", "amide_n",
)
BOND_FEATURE_NAMES = ("single", "double", "triple", "aromatic", "conjugated", "in_ring")



def _atom_matrix(g):
    a = g["atom"]
    el = np.eye(len(ELEMENTS) + 1, dtype=np.float32)[a["element_id"]]
    hy = np.eye(len(HYBRIDIZATIONS) + 1, dtype=np.float32)[a["hyb_id"]]
    rest = np.stack([a["total_h"] / 3.0, a["degree"] / 4.0, a["formal_charge"], a["aromatic"],
                     a["in_ring"], a["carbonyl"], a["basic_n"], a["arom_n"], a["amide_n"]],
                    axis=1).astype(np.float32)
    return np.concatenate([el, hy, rest], axis=1)


def _bond_matrix(g):
    b = g["bond"]
    order = b["order"]
    return np.stack([(order == 1) & ~b["aromatic"], order == 2, order == 3, b["aromatic"],
                     b["conjugated"], b["in_ring"]], axis=1).astype(np.float32)


def _formula_vector(formula, elements=FORMULA_ELEMENTS):
    return np.array([formula.get(e, 0) for e in elements], dtype=np.float32)


def _count_matmul(a, b):
    """Integer counts via matmul. numpy's Accelerate backend can emit spurious
    floating-point warnings here, so compute in float64 and verify exactness."""
    with np.errstate(all="ignore"):
        out = a @ b.astype(np.float64)
    rounded = np.rint(out)
    if not np.allclose(out, rounded):
        raise AssertionError("count matmul produced non-integer values")
    return rounded


def _context(spectrum, graph):
    """One spectrum's candidates as arrays: everything the feature blocks share."""
    n, el, atom, bond = graph["n_atoms"], graph["element"], graph["atom"], graph["bond"]
    peaks = [peak for peak in spectrum.peaks if peak.candidates]
    cands = [c for peak in peaks for c in peak.candidates]
    cand_bag = np.repeat(np.arange(len(peaks)), [len(peak.candidates) for peak in peaks]).astype(np.int64)
    atoms = [np.asarray(c.atoms, dtype=np.int64) for c in cands]
    lengths = np.array([len(a) for a in atoms], np.int64)
    flat_atoms = np.concatenate(atoms)
    member = np.zeros((len(cands), n), bool)                # candidate x molecule atom
    member[np.repeat(np.arange(len(cands)), lengths), flat_atoms] = True
    inside_i, inside_j = member[:, bond["i"]], member[:, bond["j"]]
    cut = inside_i ^ inside_j                               # candidate x bond: exactly one end inside the fragment

    precursor = {e: int((el == e).sum()) for e in set(el)}  # ion formula of the molecule
    precursor["H"] = int(atom["total_h"].sum()) + int(spectrum.adduct == "[M+H]+")
    ion = np.stack([_formula_vector(formula_counts(c.formula)) for c in cands])

    atom_cols = np.stack([atom[name] for name in ATOM_COUNTS], axis=1)
    frag_counts = _count_matmul(member.astype(np.float64), atom_cols)
    return SimpleNamespace(
        spectrum=spectrum, graph=graph, bags=peaks, n_atoms=n, n_cands=len(cands), cand_bag=cand_bag,
        lengths=lengths, heavy=lengths.astype(np.float32), flat_atoms=flat_atoms,
        inside_i=inside_i, cut=cut, n_cut=cut.astype(np.float64).sum(1),
        ion=ion, loss=_formula_vector(precursor)[None, :] - ion,           # per FORMULA_ELEMENTS
        frag=dict(zip(ATOM_COUNTS, frag_counts.T)),                         # per-candidate sums over its atoms
        root=dict(zip(ATOM_COUNTS, atom_cols.sum(0))),                      # the same sums over the whole molecule
        theoretical_mz=np.array([c.theoretical_mz for c in cands], np.float64),
        peak_mz=np.array([c.peak.mz for c in cands], np.float64),
        precursor_mz=spectrum.precursor_mz, collision_energy=spectrum.collision_energy,
    )


# ---------------------------------------------------------------------------
# Candidate features: one registered function per block of columns
# ---------------------------------------------------------------------------

FEATURE_BLOCKS = []  # [(group, names, function)] in column order


def feature_block(group, names):
    """Register ``function(context) -> array [candidates, len(names)]`` as the next feature columns.

    ``group`` is the name the block is ablated and permuted under. To add features,
    write a new block (or add a column and its name to one). Any change to the names
    changes the feature cache key and every trained run's hash; trained runs also
    depend on the column order.
    """
    def register(function):
        FEATURE_BLOCKS.append((group, tuple(names), function))
        return function
    return register


@feature_block("mass/formula", ["frag_mz_frac", "neutral_loss_mass", "log_neutral_loss_mass",
                                "frag_heavy_frac", "frag_heavy", "is_intact"])
def _mass(c):
    loss_mass = np.clip(c.precursor_mz - c.theoretical_mz, 0, None)
    return np.stack([c.theoretical_mz / c.precursor_mz, loss_mass / 100.0, np.log1p(loss_mass) / 5.0,
                     c.heavy / c.n_atoms, c.heavy / 30.0, (c.lengths == c.n_atoms).astype(np.float32)], axis=1)


@feature_block("h_shift", ["dH", *[f"dH={d}" for d in DH_BINS]])
def _h_shift(c):
    dH = c.ion[:, FORMULA_ELEMENTS.index("H")] - c.frag["total_h"]
    onehot = (np.clip(dH, DH_BINS[0], DH_BINS[-1])[:, None] == np.array(DH_BINS)[None, :]).astype(np.float32)
    return np.column_stack([dH, onehot])


@feature_block("mass/formula", ["rdbe_ion", "odd_electron", *[f"frag_{e}" for e in FORMULA_ELEMENTS],
                                *[f"loss_{e}" for e in FORMULA_ELEMENTS]])
def _ion_formula(c):
    count = lambda element: c.ion[:, FORMULA_ELEMENTS.index(element)]
    rdbe = count("C") - (count("H") + count("F") + count("Cl") + count("Br")) / 2 + count("N") / 2 + 1
    odd = (np.round(2 * rdbe) % 2 == 0).astype(np.float32)
    return np.column_stack([rdbe / 10.0, odd, c.ion / 10.0, c.loss / 10.0])


@feature_block("named_losses", [f"loss={name}" for name in NAMED_LOSSES])
def _named_losses(c):
    return np.stack([np.all(c.loss == _formula_vector(formula)[None, :], axis=1)
                     for formula in NAMED_LOSSES.values()], axis=1).astype(np.float32)


@feature_block("mass_error", ["mass_error_ppm", "abs_mass_error_ppm"])
def _mass_error(c):
    ppm = (c.peak_mz - c.theoretical_mz) / c.theoretical_mz * 1e6
    return np.stack([ppm / 10.0, np.abs(ppm) / 10.0], axis=1)


@feature_block("bond_cuts", ["n_cut", "n_cut_ring", "n_cut_aromatic", "n_cut_multiple",
                             *[f"cut_{pair}" for pair in CUT_PAIRS], "cut_amide_CN", "cut_ester_CO",
                             "cut_carbonyl_adjacent", "cut_benzylic", "cut_conjugated"])
def _bond_cuts(c):
    """How many broken bonds of each kind (a bond is broken when one end is outside the fragment)."""
    el, atom, bond = c.graph["element"], c.graph["atom"], c.graph["bond"]
    bi, bj = bond["i"], bond["j"]
    if not len(bi):
        return np.zeros((c.n_cands, 17))
    ei, ej = el[bi], el[bj]
    pair = np.array(["-".join(sorted((x, y))) for x, y in zip(ei, ej)])
    halogen = np.isin(ei, HALOGENS) | np.isin(ej, HALOGENS)
    kinds = {"C-C": pair == "C-C", "C-N": pair == "C-N", "C-O": pair == "C-O", "C-S": pair == "C-S",
             "C-X": halogen & ((ei == "C") | (ej == "C")), "N-S": pair == "N-S", "O-S": pair == "O-S"}
    kinds["other"] = ~np.any(np.stack(list(kinds.values())), axis=0)
    carbonyl, aromatic = atom["carbonyl"], atom["aromatic"]
    single = (bond["order"] == 1) & ~bond["aromatic"]
    columns = [bond["in_ring"], bond["aromatic"], bond["order"] >= 2, *[kinds[pair] for pair in CUT_PAIRS],
               single & ((carbonyl[bi] & (ej == "N")) | (carbonyl[bj] & (ei == "N"))),   # amide C-N
               single & ((carbonyl[bi] & (ej == "O")) | (carbonyl[bj] & (ei == "O"))),   # ester C-O
               single & (carbonyl[bi] | carbonyl[bj]),                                   # next to a carbonyl
               ~bond["aromatic"] & (aromatic[bi] ^ aromatic[bj]),                        # benzylic
               bond["conjugated"]]
    return np.column_stack([c.n_cut, _count_matmul(c.cut.astype(np.float64), np.stack(columns, axis=1))])


@feature_block("fragment_chemistry", ["frag_aromatic_atoms", "frag_ring_atoms", "frag_aromatic_frac",
                                      "frag_basic_N", "frag_aromatic_N", "frag_amide_N", "loss_basic_N",
                                      "loss_aromatic_N", "frag_charge", "frag_carbonyl"])
def _fragment_chemistry(c):
    frag, root = c.frag, c.root
    return np.stack([frag["aromatic"] / 10.0, frag["in_ring"] / 10.0, frag["aromatic"] / c.heavy,
                     frag["basic_n"], frag["arom_n"], frag["amide_n"],
                     root["basic_n"] - frag["basic_n"], root["arom_n"] - frag["arom_n"],
                     frag["formal_charge"], frag["carbonyl"]], axis=1)


@feature_block("bag_context", ["bag_log_n_cand", "bag_is_min_cut", "bag_cut_minus_min"])
def _bag_context(c):
    """How a candidate compares with the other candidates of its peak."""
    bag_size = np.bincount(c.cand_bag, minlength=len(c.bags))
    fewest_cuts = np.full(len(c.bags), np.inf)
    np.minimum.at(fewest_cuts, c.cand_bag, c.n_cut)
    extra_cuts = c.n_cut - fewest_cuts[c.cand_bag]
    return np.stack([np.log1p(bag_size[c.cand_bag]), (extra_cuts == 0).astype(np.float32), extra_cuts], axis=1)


@feature_block("conditions", ["ce", "ce_sq", "precursor_mz", "root_heavy", "adduct_MH", "root_basic_N",
                              "root_aromatic_N"])
def _conditions(c):
    """The same for every candidate of the spectrum: collision energy and the molecule."""
    ce = (c.collision_energy - 35.0) / 20.0
    row = np.array([ce, ce ** 2, c.precursor_mz / 500.0, float(c.n_atoms) / 30.0,
                    float(c.spectrum.adduct == "[M+H]+"), c.root["basic_n"], c.root["arom_n"]], np.float32)
    return np.broadcast_to(row, (c.n_cands, len(row)))


def candidate_feature_names():
    all_ = []
    for _, names, _ in FEATURE_BLOCKS:
        for name in names:
            all_.append(name)
    
    return all_
            



def featurize(spectrum):
    """All arrays of one MS2 spectrum (see the module docstring). Runs MAGMa if it has not run yet.

    Raises ValueError for a spectrum MAGMa is not run on or with no candidate at any peak.
    """
    if not any(peak.candidates for peak in spectrum.peaks):
        raise ValueError("No peak has a MAGMa candidate")
    g = mol_graph(spectrum.magma_smiles)
    if verify_alignment(g, [(formula_counts(c.formula), np.asarray(c.atoms)) for p in spectrum.peaks for c in p.candidates]):
        raise AssertionError("MAGMa atom indices do not match the molecule graph")
    c = _context(spectrum, g)
    blocks = [function(c) for _, _, function in FEATURE_BLOCKS]
    for (_, names, function), block in zip(FEATURE_BLOCKS, blocks):
        if block.shape != (c.n_cands, len(names)):
            raise AssertionError(f"feature block {function.__name__} returned {block.shape[1:]} columns for {len(names)} names")

    # Broken-bond endpoints for the graph model: the atom inside and the atom outside the fragment.
    bi, bj = g["bond"]["i"], g["bond"]["j"]
    cut_row, cut_bond = np.nonzero(c.cut)
    inside_is_i = c.inside_i[cut_row, cut_bond]
    return {
        "cand_feat": np.concatenate(blocks, axis=1).astype(np.float32), "cand_bag": c.cand_bag,
        "cand_atoms": c.flat_atoms.astype(np.int32), "cand_atom_len": c.lengths, "cut_row": cut_row.astype(np.int64),
        "cut_in": np.where(inside_is_i, bi[cut_bond], bj[cut_bond]).astype(np.int32),
        "cut_out": np.where(inside_is_i, bj[cut_bond], bi[cut_bond]).astype(np.int32),
        "atom_feat": _atom_matrix(g), "edge": np.stack([bi, bj]).astype(np.int32), "bond_feat": _bond_matrix(g),
        "bag_mz": np.array([peak.mz for peak in c.bags], np.float64),
        "bag_int": np.array([peak.intensity for peak in c.bags], np.float64),
        "bag_peak_index": np.array([peak.index for peak in c.bags], np.int32),
    }


# ---------------------------------------------------------------------------
# The molecule graph in MAGMa's atom order
# ---------------------------------------------------------------------------

def mol_graph(smiles):
    """Atom/bond arrays plus chemistry flags used by the features module."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES: {smiles}")
    n = mol.GetNumAtoms()
    element = np.array([a.GetSymbol() for a in mol.GetAtoms()])
    hyb = [str(a.GetHybridization()) for a in mol.GetAtoms()]
    atom = {
        "element_id": np.array([ELEMENTS.index(e) + 1 if e in ELEMENTS else 0 for e in element], np.int64),
        "hyb_id": np.array([HYBRIDIZATIONS.index(h) + 1 if h in HYBRIDIZATIONS else 0 for h in hyb], np.int64),
        "total_h": np.array([a.GetTotalNumHs() for a in mol.GetAtoms()], np.int64),
        "degree": np.array([a.GetDegree() for a in mol.GetAtoms()], np.int64),
        "formal_charge": np.array([a.GetFormalCharge() for a in mol.GetAtoms()], np.int64),
        "aromatic": np.array([a.GetIsAromatic() for a in mol.GetAtoms()], bool),
        "in_ring": np.array([a.IsInRing() for a in mol.GetAtoms()], bool),
    }
    # Carbonyl carbons (C=O / C=S) and likely protonation sites.
    carbonyl = np.zeros(n, bool)
    for bond in mol.GetBonds():
        if bond.GetBondType() == Chem.BondType.DOUBLE:
            a, b = bond.GetBeginAtom(), bond.GetEndAtom()
            for x, y in ((a, b), (b, a)):
                if x.GetSymbol() == "C" and y.GetSymbol() in ("O", "S"):
                    carbonyl[x.GetIdx()] = True
    basic_n = np.zeros(n, bool)   # sp3 amine N not attached to carbonyl/aromatic/S(=O)
    arom_n = np.zeros(n, bool)    # pyridine-like aromatic N (no H)
    amide_n = np.zeros(n, bool)
    for a in mol.GetAtoms():
        if a.GetSymbol() != "N":
            continue
        i = a.GetIdx()
        neighbors = list(a.GetNeighbors())
        if a.GetIsAromatic():
            arom_n[i] = a.GetTotalNumHs() == 0 and a.GetDegree() == 2
        elif any(carbonyl[nb.GetIdx()] or nb.GetSymbol() == "S" for nb in neighbors):
            amide_n[i] = True
        elif str(a.GetHybridization()) == "SP3" and not any(nb.GetIsAromatic() for nb in neighbors):
            basic_n[i] = True
    atom.update(carbonyl=carbonyl, basic_n=basic_n, arom_n=arom_n, amide_n=amide_n)

    bonds = list(mol.GetBonds())
    bond = {
        "i": np.array([b.GetBeginAtomIdx() for b in bonds], np.int64),
        "j": np.array([b.GetEndAtomIdx() for b in bonds], np.int64),
        "order": np.array([b.GetBondTypeAsDouble() for b in bonds], np.float32),
        "aromatic": np.array([b.GetIsAromatic() for b in bonds], bool),
        "conjugated": np.array([b.GetIsConjugated() for b in bonds], bool),
        "in_ring": np.array([b.IsInRing() for b in bonds], bool),
    }
    return {"element": element, "atom": atom, "bond": bond, "n_atoms": n}


def verify_alignment(graph, candidates):
    """Count candidates whose atoms disagree with their formula or are disconnected.

    candidates: iterable of (ion formula dict, atom index array).
    A correct mapping gives the same heavy-atom composition and one connected
    induced subgraph for every candidate.
    """
    element = graph["element"]
    adjacency = [[] for _ in range(graph["n_atoms"])]
    for i, j in zip(graph["bond"]["i"], graph["bond"]["j"]):
        adjacency[i].append(j)
        adjacency[j].append(i)
    bad = 0
    for formula, idx in candidates:
        heavy = {k: v for k, v in formula.items() if k != "H" and v}
        if dict(Counter(element[idx].tolist())) != heavy:
            bad += 1
            continue
        keep = set(int(i) for i in idx)
        stack, seen = [int(idx[0])], {int(idx[0])}
        while stack:
            for nb in adjacency[stack.pop()]:
                if nb in keep and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        bad += len(seen) != len(keep)
    return bad
