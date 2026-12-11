"""scripts/make_split.py on two tiny hand-made MSnLib files."""
import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("make_split", Path(__file__).parents[1] / "scripts" / "make_split.py")
make_split = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_split)


def write(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    return str(path)   # absolute, so it does not depend on the repository root


def scan(molecule, ms_level=2, adduct="[M+H]+"):
    return {"merge_type": "SINGLE_BEST_SCAN", "ms_level": ms_level, "adduct": adduct,
            "inchikey": f"{molecule:A>14}-UHFFFAOYSA-N"}


def test_split_is_by_molecule_covers_everything_and_repeats(tmp_path):
    a = write(tmp_path / "a.json", [scan(f"M{i}") for i in range(30)] + [scan("M0"), scan("M1", ms_level=3)])
    b = write(tmp_path / "b.json", [scan(f"M{i}") for i in range(25, 40)]          # overlaps a: same molecules
                                   + [scan("NA", adduct="[M+Na]+"), scan("MS3ONLY", ms_level=3)])
    config = {"files": [a, b], "adducts": ["[M+H]+"], "fractions": {"train": 0.8, "val": 0.1, "test": 0.1}, "seed": 0}
    split = make_split.make_split(config)
    parts = [set(split[p]) for p in ("train", "val", "test")]
    assert [len(p) for p in parts] == [32, 4, 4]                                   # 40 molecules, each once
    assert set.union(*parts) == {f"{f'M{i}':A>14}" for i in range(40)}           # no Na-only or MS3-only molecule
    assert split == make_split.make_split(config) and split["config"] == config
    assert split["train"] != make_split.make_split({**config, "seed": 1})["train"]


def test_fractions_must_add_up_to_one(tmp_path):
    a = write(tmp_path / "a.json", [scan("M0")])
    with pytest.raises(ValueError, match="add up to 1"):
        make_split.make_split({"files": [a], "adducts": ["[M+H]+"], "fractions": {"train": 0.8, "val": 0.1}, "seed": 0})
