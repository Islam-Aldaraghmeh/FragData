"""MAGMa candidates for the peaks of a spectrum, and the MS3 scans linked to those peaks.

    Bag        one measured peak: its m/z, its candidates, the MS3 scans that isolated it
    Candidate  one structural hypothesis for a peak: a fragment of the root molecule as an ion
    Origin     one way MAGMa produces that ion (which atoms, hydrogen shift, charge channel)

``get_candidate_bags(spectrum)`` returns one ``Bag`` per peak, in peak order.
"""
import hashlib
import json
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from rdkit import Chem

from .chemistry import canonical_graph, exact_mass, formula_counts, ionic_mass
from .magma import FragmentEngine, ion2mass
from .msnlib import parse_spectrum_forest

SUPPORTED_ADDUCTS = ("[M+H]+", "[M]+")


@dataclass(frozen=True)
class Origin:
    mask: int            # the fragment's atoms as bits over the root's atoms
    atoms: tuple         # the same atoms as indices into the root (MAGMa's numbering, see Candidate.root_smiles)
    h_shift: int         # hydrogens gained (+) or lost (-) relative to the plain cut
    channel: str         # "source_adduct_retaining" (keeps the adduct proton) | "positive_charge_transfer"
    n_cuts: int          # bonds between the fragment and the rest of the molecule
    bond_score: float    # ms-pred's cost of breaking those bonds; lower = easier
    tree_depth: int      # atom-removal steps from the root in MAGMa's fragmentation tree


@dataclass
class Candidate:
    id: str                    # digest of graph + formula + charge
    graph: dict                # the fragment's canonical heavy-atom graph: {"atoms": [...], "bonds": [...]}
    formula: dict              # elemental counts of the ion
    charge: int
    peak_index: int            # the peak of the spectrum this candidate explains
    peak_mz: float             # that peak's measured m/z
    theoretical_mz: float
    root_smiles: str           # MAGMa's canonical SMILES of the molecule; origins index its atoms
    origins: list              # [Origin]; several when different cuts give the same ion

    @property
    def atoms(self):
        return self.origins[0].atoms

    @property
    def mask(self):
        return self.origins[0].mask

    @property
    def masks(self):
        return [origin.mask for origin in self.origins]

    @property
    def n_cuts(self):
        return min(origin.n_cuts for origin in self.origins)

    @property
    def bond_score(self):
        return min(origin.bond_score for origin in self.origins)

    @property
    def mass_error_da(self):
        return self.peak_mz - self.theoretical_mz

    @property
    def mass_error_ppm(self):
        return self.mass_error_da / self.theoretical_mz * 1e6


class Bag(NamedTuple):
    mz: float
    candidates: list     # [Candidate]
    ms3_spectra: list    # [Spectrum]: measured MS3 scans of this peak; evidence for the peak, never a model input


def _candidate_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def find_ms3_children(spectrum, spectra=None, *, forest=None, mz_tolerance=0.01):
    """Return {original_MS2_peak_index: [direct_MS3_Spectrum, ...]}.

    Reuse parse_spectrum_forest/children and the nearest-parent-peak convention.
    Scope the forest to the selected feature and
    keep separate scans even when their collision energies are the same.
    Child.precursor_mz may describe the root molecule: the isolated fragment m/z
    comes from forest.parent_peak_mz (the final msn_precursor_mzs entry).

    Supply related spectra or a prebuilt forest. An explicit empty list means no
    available observations; missing context is an error rather than an
    unperformed search reported as zero children.
    """
    if spectrum.ms_level != 2:
        raise ValueError("MS3 child lookup requires an MS2 spectrum")
    if not np.isfinite(mz_tolerance) or mz_tolerance < 0:
        raise ValueError("mz_tolerance must be finite and nonnegative")
    if forest is not None and spectra is not None:
        raise ValueError("Supply either spectra or forest, not both")
    if forest is None:
        if spectra is None:
            raise ValueError("Pass spectra=related_scans or forest=... to find MS3 children")
        spectra = list(spectra)
        if not spectra:
            return {}
        feature_id = spectrum.metadata.get("feature_id")
        if not feature_id:
            raise ValueError("The MS2 spectrum needs feature_id metadata for child linkage")
        related = [s for s in spectra if s.ms_level in (2, 3)
                   and s.metadata.get("feature_id") == feature_id]
        parent_usi = spectrum.metadata.get("usi")
        if not parent_usi or not isinstance(parent_usi, (list, tuple)):
            raise ValueError("The MS2 spectrum needs its library USI list for child linkage")
        if not any(s.metadata.get("usi", [None])[0] == parent_usi[0] for s in related):
            related.append(spectrum)
        forest = parse_spectrum_forest(related, mz_tol=mz_tolerance)
    parent_usi = spectrum.metadata.get("usi")
    if not parent_usi or not isinstance(parent_usi, (list, tuple)):
        raise ValueError("The MS2 spectrum needs its library USI list for child linkage")
    parent_id = parent_usi[0]
    if parent_id not in forest.nodes:
        raise ValueError("The selected MS2 scan is not in the forest; use SINGLE_BEST_SCAN spectra")
    parent = forest.nodes[parent_id]
    if (parent.ms_level != 2 or parent.metadata.get("feature_id") != spectrum.metadata.get("feature_id")
            or not np.array_equal(parent.mz, spectrum.mz)):
        raise ValueError("The supplied forest does not match the selected MS2 spectrum")
    by_peak = {}
    if not len(spectrum.mz):
        return by_peak
    for child in forest.children(parent_id):
        if child.ms_level != 3:
            continue
        isolated_mz = forest.parent_peak_mz[child.metadata["usi"][0]]
        errors = np.abs(spectrum.mz - isolated_mz)
        peak_index = int(np.argmin(errors))
        if errors[peak_index] <= mz_tolerance:
            by_peak.setdefault(peak_index, []).append(child)
    return by_peak


def _magma_fragment_graph(engine, fragment_mask):
    """Induce the heavy graph; restore aromaticity only on intact parent rings."""
    parent = Chem.MolFromSmiles(engine.smiles)
    if parent is None or parent.GetNumAtoms() != engine.mol.GetNumAtoms():
        raise ValueError("MAGMa parent atom mapping failed")
    if [a.GetSymbol() for a in parent.GetAtoms()] != list(engine.atom_symbols):
        raise ValueError("MAGMa parent element mapping failed")
    edges = lambda mol: {
        tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx()))) for b in mol.GetBonds()
    }
    if edges(parent) != edges(engine.mol):
        raise ValueError("MAGMa parent bond mapping failed")

    keep = [i for i in range(engine.natoms) if int(fragment_mask) & (1 << i)]
    indices = {old: new for new, old in enumerate(keep)}
    restored = set()
    for ring in parent.GetRingInfo().BondRings():
        bonds = [parent.GetBondWithIdx(i) for i in ring]
        if all(b.GetIsAromatic() and b.GetBeginAtomIdx() in indices
               and b.GetEndAtomIdx() in indices for b in bonds):
            restored.update(tuple(sorted((b.GetBeginAtomIdx(), b.GetEndAtomIdx())))
                            for b in bonds)
    aromatic_atoms = {i for edge in restored for i in edge}
    atoms = [{"element": engine.atom_symbols[i], "aromatic": i in aromatic_atoms}
             for i in keep]
    bonds = []
    for bond in engine.mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        if a in indices and b in indices:
            aromatic = tuple(sorted((a, b))) in restored
            bonds.append({"i": min(indices[a], indices[b]),
                          "j": max(indices[a], indices[b]),
                          "order": 1.5 if aromatic else bond.GetBondTypeAsDouble(),
                          "aromatic": aromatic})
    return canonical_graph({"atoms": atoms, "bonds": bonds}), keep


def deepen_fragments(engine, masks, depth=3):
    """Enumerate the pieces of the given fragments, ``depth`` atom-removal steps from each.

    FragmentEngine.generate_fragments counts its depth limit from the whole molecule
    and keeps one fragment per WL hash, so a fragment's own pieces can be missing:
    too deep from the root, or merged with a look-alike elsewhere in the molecule.
    Here every piece is kept by its exact atoms. Entries the engine already has are
    left untouched; new ones get the same fields under a hash@mask key.
    """
    known = {int(entry["frag"]) for entry in engine.frag_to_entry.values()}
    for mask in masks:
        mask = int(mask)
        seed = engine.frag_to_entry.get(engine.wl_hash(mask))  # only its counters are reused
        level = [(mask, seed["max_broken"] if seed else 0, seed["tree_depth"] if seed else 0)]
        seen = {mask}
        for _ in range(depth):
            next_level = []
            for fragment, broken, tree_depth in level:
                for atom in range(engine.natoms):
                    for found in engine.remove_atom(fragment, atom):
                        piece = int(found["new_frag"])
                        if piece in seen:
                            continue
                        seen.add(piece)
                        piece_broken = broken + found["rm_bond_t"]
                        next_level.append((piece, piece_broken, tree_depth + 1))
                        if piece in known:
                            continue
                        known.add(piece)
                        entry = {"frag": piece, "id": len(engine.frag_to_entry), "parents": [],
                                 "parent_hashes": [], "parent_ind_removed": [], "sibling_hashes": [],
                                 "max_broken": piece_broken, "tree_depth": tree_depth + 1,
                                 "score": engine.score_fragment(piece)[1]}
                        entry.update(engine.atom_pass_stats(piece, depth=piece_broken))
                        engine.frag_to_entry[f"{found['new_hash']}@{piece}"] = entry
            level = next_level


def assign_candidates_to_nearest_peak(bags):
    """Assign each exact fragment identity to its nearest already-matched peak.

    Identity means canonical heavy graph + ionic formula + charge, not the
    candidate id. Ties prefer lower m/z, then earlier bag order. Intensities are
    never read, peak locations never change and empty bags are kept. Different
    structures remain alternatives at their winning peak. The input is not
    modified: winners are copies, and each bag keeps its own MS3 list.

    Apply this *after* selecting one scan's peak axis when MAGMa was run once
    on the union of several scans. Existing tolerance matching defines the
    eligible bags; this never introduces an additional match.
    """
    identities, winners = {}, {}
    for index, bag in enumerate(bags):
        mz = float(bag.mz)
        if not np.isfinite(mz) or mz <= 0:
            raise ValueError("Bag m/z values must be finite and positive")
        for position, candidate in enumerate(bag.candidates):
            formula = formula_counts(candidate.formula)
            raw = json.dumps({"graph": candidate.graph, "formula": formula,
                              "charge": candidate.charge}, sort_keys=True)
            if raw not in identities:
                identities[raw] = _candidate_digest({
                    "graph": canonical_graph(candidate.graph),
                    "formula": formula, "charge": candidate.charge,
                })
            identity = identities[raw]
            theoretical_mz = ionic_mass(formula, candidate.charge)
            rank = (abs(mz - theoretical_mz), mz, index, position)
            if identity not in winners or rank < winners[identity][0]:
                winners[identity] = (rank, candidate, theoretical_mz)

    result = [Bag(bag.mz, [], bag.ms3_spectra) for bag in bags]
    # Iterate by original position so surviving alternatives keep their order.
    for rank, candidate, theoretical_mz in sorted(winners.values(), key=lambda item: item[0][2:]):
        bag = result[rank[2]]
        bag.candidates.append(replace(candidate, peak_mz=float(bag.mz), theoretical_mz=theoretical_mz))
    return result


def _check_inputs(spectrum, peak_assignment, mz_tolerance, ppm_tolerance,
                  max_tree_depth, max_broken_bonds, max_boundary_cuts):
    """Everything get_candidate_bags refuses, checked before MAGMa runs."""
    if peak_assignment not in {"all", "nearest"}:
        raise ValueError("peak_assignment must be 'all' or 'nearest'")
    if spectrum.ms_level != 2:
        raise ValueError("Use an MS2 spectrum: MS3+ SMILES identify the original parent.")
    adduct = spectrum.metadata.get("adduct")
    if adduct not in SUPPORTED_ADDUCTS or spectrum.metadata.get("charge") != 1:
        raise ValueError("Supported precursors have charge +1 and adduct [M+H]+ or [M]+.")
    for name, value in (("mz_tolerance", mz_tolerance), ("ppm_tolerance", ppm_tolerance)):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    for name, value in (("max_tree_depth", max_tree_depth),
                        ("max_broken_bonds", max_broken_bonds),
                        ("max_boundary_cuts", max_boundary_cuts)):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 0:
            raise ValueError(f"{name} must be a nonnegative integer")
    mzs = np.asarray(spectrum.mz, dtype=float)
    parent_mz = float(spectrum.precursor_mz)
    if (mzs.ndim != 1 or not np.isfinite(mzs).all() or (mzs <= 0).any()
            or not np.isfinite(parent_mz) or parent_mz <= 0):
        raise ValueError("Spectrum m/z values must be finite and positive")

    parent = Chem.MolFromSmiles(spectrum.smiles)
    if parent is None:
        raise ValueError("Invalid precursor SMILES")
    if len(Chem.GetMolFrags(parent)) != 1:
        raise ValueError("Disconnected precursor graphs are unsupported")
    if any(a.GetIsotope() or a.GetAtomicNum() == 1 for a in parent.GetAtoms()):
        raise ValueError("Isotope labels and explicit hydrogen nodes are unsupported")


def get_candidate_bags(spectrum, spectra=None, *, forest=None,
                       mz_tolerance=0.005,
                       ppm_tolerance=20.0, max_tree_depth=3, max_broken_bonds=6,
                       max_boundary_cuts=6, ms3_mz_tolerance=0.01,
                       peak_assignment="all", include_ms3=True, deepen_from=None,
                       deepen_depth=3):
    """Run MAGMa on an MS2 spectrum and return one ``Bag`` per peak, in peak order.

    deepen_from (fragment masks) also enumerates the pieces of those fragments,
    deepen_depth steps from each (see deepen_fragments); use it to match an MS3
    peak list against the pieces of the isolated ion's candidates.

    Related scans come from spectra or forest (not needed with include_ms3=False).
    Peak order is preserved, including duplicate m/z values and unmatched peaks.
    Every compatible fragment / H-shift / charge-channel hypothesis is matched;
    only equal heavy graph + full ionic formula + charge are merged into one
    candidate, which keeps all its origins.
    Intensities do not select or rank candidates. No model weights are needed.
    Wider matching tolerances are allowed for exploration.
    peak_assignment="nearest" assigns each identity to only its closest
    eligible centroid; "all" preserves the original multi-match behavior.
    """
    _check_inputs(spectrum, peak_assignment, mz_tolerance, ppm_tolerance,
                  max_tree_depth, max_broken_bonds, max_boundary_cuts)
    adduct = spectrum.metadata["adduct"]
    mzs = np.asarray(spectrum.mz, dtype=float)
    parent_mz = float(spectrum.precursor_mz)
    engine = FragmentEngine(spectrum.smiles, max_tree_depth=max_tree_depth,
                            max_broken_bonds=max_broken_bonds)
    tolerance = lambda mz: max(mz_tolerance, ppm_tolerance * mz * 1e-6)
    if abs(engine.full_weight + ion2mass[adduct] - parent_mz) > tolerance(parent_mz):
        raise ValueError("The canonical precursor structure/adduct does not match precursor_mz")
    if not len(mzs):
        return []
    engine.generate_fragments()
    if deepen_from:
        deepen_fragments(engine, deepen_from, deepen_depth)
    tolerances = np.maximum(mz_tolerance, ppm_tolerance * mzs * 1e-6)
    per_peak = [{} for _ in mzs]
    graph_cache = {}
    added_proton = int(adduct == "[M+H]+")
    inventory = Counter(engine.atom_symbols)
    inventory["H"] = int(engine.total_hs) + added_proton
    channels = (("source_adduct_retaining", added_proton),
                ("positive_charge_transfer", 0))

    for frag_hash, mask, shift_index, mass, score in zip(*engine.get_frag_masses()):
        boundary_cuts = int(engine.score_fragment(int(mask))[0])
        if boundary_cuts > max_boundary_cuts:
            continue
        keep = [i for i in range(engine.natoms) if int(mask) & (1 << i)]
        signed_shift = int(engine.shift_buckets[int(shift_index)])
        neutral = Counter(engine.atom_symbols[i] for i in keep)
        neutral["H"] = int(sum(engine.atom_hs[i] for i in keep)) + signed_shift
        if neutral["H"] < 0 or abs(exact_mass(dict(neutral)) - float(mass)) > 1e-7:
            raise ValueError("MAGMa native mass/formula disagreement")

        for channel, added_h in channels:
            counts = dict(neutral)
            counts["H"] += added_h
            counts = formula_counts(counts)
            if any(n > inventory[element] for element, n in counts.items()):
                raise ValueError("Candidate exceeds the precursor/adduct elemental inventory")
            theoretical_mz = ionic_mass(counts, charge=1)
            matching = np.flatnonzero(np.abs(mzs - theoretical_mz) <= tolerances)
            if not len(matching):
                continue
            if frag_hash not in graph_cache:
                graph_cache[frag_hash] = _magma_fragment_graph(engine, mask)
            graph, atom_indices = graph_cache[frag_hash]
            identity = {**graph, "ionic_formula": counts, "charge": 1}
            candidate_id = "candidate_" + _candidate_digest(identity)
            origin = Origin(mask=int(mask), atoms=tuple(atom_indices), h_shift=signed_shift, channel=channel,
                            n_cuts=boundary_cuts, bond_score=float(score),
                            tree_depth=int(engine.frag_to_entry[frag_hash]["tree_depth"]))
            for index in matching:
                if candidate_id not in per_peak[index]:
                    per_peak[index][candidate_id] = Candidate(
                        id=candidate_id, graph=deepcopy(graph), formula=dict(counts), charge=1,
                        peak_index=int(index), peak_mz=float(mzs[index]), theoretical_mz=theoretical_mz,
                        root_smiles=engine.smiles, origins=[])
                per_peak[index][candidate_id].origins.append(origin)
    bags = [Bag(float(mz), [candidates[key] for key in sorted(candidates)], [])
            for mz, candidates in zip(mzs, per_peak)]
    if peak_assignment == "nearest":
        bags = assign_candidates_to_nearest_peak(bags)
    if include_ms3:
        children = find_ms3_children(spectrum, spectra, forest=forest, mz_tolerance=ms3_mz_tolerance)
        for index, bag in enumerate(bags):
            bag.ms3_spectra.extend(children.get(index, []))
    return bags
