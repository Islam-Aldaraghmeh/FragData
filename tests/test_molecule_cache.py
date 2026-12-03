import json

import pytest

from magma_research.ms3.molecule_cache import cached_molecules, molecule_order, read_molecule, write_molecule

STAMP = {"method": "v1", "model": "m"}


def recording_compute(calls, fail_after=None):
    def compute(missing):
        calls.append(list(missing))
        for count, molecule in enumerate(missing):
            if fail_after is not None and count == fail_after:
                raise RuntimeError("interrupted")
            yield molecule, {"rows": [{"molecule": molecule, "value": len(molecule)}]}
    return compute


def test_smaller_subsets_are_contained_in_larger_ones():
    molecules = [f"M{i:03d}" for i in range(50)]
    order = molecule_order(molecules, seed=3)
    assert sorted(order) == molecules
    assert order == molecule_order(reversed(molecules), seed=3)       # input order does not matter
    assert order != molecule_order(molecules, seed=4)
    assert set(order[:10]) <= set(order[:20]) <= set(order)


def test_only_missing_molecules_are_computed(tmp_path):
    calls = []
    first = cached_molecules(tmp_path, ["A", "B", "C"], recording_compute(calls), STAMP)
    second = cached_molecules(tmp_path, ["B", "C", "D", "E"], recording_compute(calls), STAMP)
    third = cached_molecules(tmp_path, ["A", "E"], recording_compute(calls), STAMP)
    assert calls == [["A", "B", "C"], ["D", "E"]]                   # the third call computed nothing
    assert list(second) == ["B", "C", "D", "E"] and second["B"] == first["B"]
    assert third["A"] == first["A"]


def test_interrupted_run_keeps_finished_molecules(tmp_path):
    calls = []
    with pytest.raises(RuntimeError):
        cached_molecules(tmp_path, ["A", "B", "C"], recording_compute(calls, fail_after=2), STAMP)
    assert not list(tmp_path.glob("*.tmp"))
    cached_molecules(tmp_path, ["A", "B", "C"], recording_compute(calls), STAMP)
    assert calls == [["A", "B", "C"], ["C"]]


def test_other_stamp_or_broken_file_counts_as_missing(tmp_path):
    write_molecule(tmp_path, "A", {"rows": []}, STAMP)
    assert read_molecule(tmp_path, "A", STAMP) == {"rows": []}
    assert read_molecule(tmp_path, "A", {"method": "v2", "model": "m"}) is None
    (tmp_path / "B.json").write_text('{"molecule": "B", "stamp"')    # half-written file
    assert read_molecule(tmp_path, "B", STAMP) is None
    calls = []
    cached_molecules(tmp_path, ["A", "B"], recording_compute(calls), {"method": "v2", "model": "m"})
    assert calls == [["A", "B"]]
    assert json.loads((tmp_path / "A.json").read_text())["stamp"]["method"] == "v2"


def test_force_recomputes_and_bad_results_are_rejected(tmp_path):
    calls = []
    cached_molecules(tmp_path, ["A"], recording_compute(calls), STAMP)
    cached_molecules(tmp_path, ["A"], recording_compute(calls), STAMP, force=True)
    assert calls == [["A"], ["A"]]
    with pytest.raises(ValueError):
        cached_molecules(tmp_path, ["A", "A"], recording_compute(calls), STAMP)
    with pytest.raises(ValueError):
        cached_molecules(tmp_path, ["Z"], lambda missing: iter([("other", {})]), STAMP)
    with pytest.raises(RuntimeError):
        cached_molecules(tmp_path, ["Y"], lambda missing: iter([]), STAMP)
    with pytest.raises(ValueError):
        write_molecule(tmp_path, "../escape", {}, STAMP)
    with pytest.raises(ValueError):
        write_molecule(tmp_path, "N", {"value": float("nan")}, STAMP)
