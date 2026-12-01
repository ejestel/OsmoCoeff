"""The pass/fail logic of check_boxes.py on invented measurements (no trajectories)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_boxes as cb  # noqa: E402

PURE, V_SALT, M_SALT = 0.98572, 17.4, 58.443


def replicates(kind, molality=3.5, drift=0.0, density=0.9858, salt_ends=3.0, area=23.04, n=6, noise=0.01):
    rng = np.random.default_rng(1)
    return [dict(kind=kind, replicate=i, target=3.5, molality=molality + noise * rng.standard_normal(),
                 drift=drift + noise * rng.standard_normal(), area=area, salt_ends_mM=salt_ends,
                 density=density + 1e-5 * rng.standard_normal(), barostat_bar=58.6) for i in range(n)]


def run(**kw):
    measured = {"HP": replicates("HP", **kw.get("hp", {})), "FBP": replicates("FBP", **kw.get("fbp", {}))}
    return cb.evaluate(measured, PURE, V_SALT, M_SALT, {"HP": 23.04, "FBP": 23.04})


def outcome(results, name, kind):
    return next(r for r in results if r["check"].startswith(name) and r["applies_to"] == kind)["result"]


def test_a_run_that_meets_every_limit_passes():
    assert all(r["result"] == "PASS" for r in run())


@pytest.mark.parametrize("override, name, kind", [
    (dict(hp=dict(molality=3.40)), "Concentration at the centre", "HP"),
    (dict(fbp=dict(molality=3.42)), "Concentration in the flat region", "FBP"),
    (dict(hp=dict(density=0.9828)), "Water-region density", "HP"),
    (dict(fbp=dict(density=0.9828)), "Water-region density", "FBP"),
    (dict(hp=dict(salt_ends=12.0)), "Salt in the water regions", "HP"),
    (dict(fbp=dict(drift=0.2)), "Drift", "FBP"),
    (dict(hp=dict(area=22.7)), "Box area", "HP"),
])
def test_each_limit_can_fail(override, name, kind):
    assert outcome(run(**override), name, kind) == "FAIL"


def test_salt_in_the_water_regions_is_allowed_for_in_the_density():
    # 10 mM raises the density by about 0.0004 g/cm^3: still inside 0.0005 when the salt is accounted for
    results = run(hp=dict(salt_ends=9.0, density=0.9857 + 0.00037))
    assert outcome(results, "Water-region density", "HP") == "PASS"
    assert outcome(run(hp=dict(salt_ends=0.0, density=0.9857 + 0.00037)), "Water-region density", "HP") == "PASS"
    assert outcome(run(hp=dict(salt_ends=0.0, density=0.9857 + 0.0007)), "Water-region density", "HP") == "FAIL"


def test_fbp_has_no_water_region_salt_check_and_the_table_lists_every_result():
    results = run()
    assert not [r for r in results if r["check"].startswith("Salt in") and r["applies_to"] == "FBP"]
    text = cb.table(results)
    assert text.count("**PASS**") == len(results) and "| HP |" in text and "| FBP |" in text
