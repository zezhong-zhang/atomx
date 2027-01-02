"""Scoped Fe fields and signed replay against the independent historical tree."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from atomx.config.subshell import Subshell
from atomx.methods.csf import solver
from atomx.methods.dirac_fock import DFSolver
from docs.spectra_atlas import fe_virtual as field


def test_nested_field_sweeps_do_not_replace_the_default_even_on_failure(monkeypatch):
    default = field.sd.MCDHFSolver(Z=26, csfs=field.sd.space("s"))
    fields = []

    def stop(self, **kwargs):
        fields.append(self)
        if not self.fixed:
            with pytest.raises(InterruptedError):
                field.run_live("fixed_s")
        # Observe the original DFSolver while a different field is actually active.
        assert solver.DFSolver is DFSolver
        ordinary = default._make_df_initializer(
            Z=2, subshells=[Subshell(1, -1, 2)], ns=24, ks=7
        )
        assert type(ordinary) is DFSolver and ordinary.N_electrons == 2
        raise InterruptedError("deliberate stop inside a reference sweep")

    monkeypatch.setattr(field.ReferenceField, "solve", stop)
    with pytest.raises(InterruptedError):
        field.run_live("s")
    assert [f.fixed for f in fields] == [False, True]
    assert fields[0].records is not fields[1].records
    assert fields[0].saved is not fields[1].saved
    assert solver.DFSolver is DFSolver


def test_current_sources_are_never_published_as_historical(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="expected solver"):
        field.run("s")
    with pytest.raises(ValueError, match="expected solver"):
        field.assemble(tmp_path)
    with pytest.raises(ValueError, match="unknown model"):
        field.run_live("p3")
    monkeypatch.setattr(sys, "argv", ["fe_virtual", "--live", "s", "--folder", str(tmp_path)])
    with pytest.raises(SystemExit, match="2"):
        field.main()
    assert not list(tmp_path.iterdir())


def _live(name):
    # The existing Fe scoring protocol validates single-CPU affinity in the
    # real clock record. Bind only the child, leaving the test process alone.
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    child = subprocess.run(
        ["taskset", "-c", str(min(os.sched_getaffinity(0))), sys.executable,
         "-m", field.__name__, "--live", name],
        env=env, check=True, stdout=subprocess.PIPE,
    )
    data = json.loads(child.stdout)
    assert data["live"] == name
    for label, module in (("fe_virtual", field), (solver.__name__, solver),
                          (field.sd.__name__, field.sd), (field.kb.__name__, field.kb)):
        assert data["sources"][label] == hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()
    return data["result"]


def _compare(case, expected, model, fixed):
    field.field_checks(case, fixed)
    for key in ("csf", "iterations", "n_csf", "warnings", "model"):
        assert case[key] == expected[key]
    for key in ("ground_Ha", "inner_residual", "ground_q", "largest_satellite_p", "magnetic_error"):
        np.testing.assert_allclose(case[key], expected[key], rtol=0, atol=1e-9)
    for now, old in zip(case["lines"], expected["lines"], strict=True):
        assert now["upper"] == old["upper"]
        np.testing.assert_allclose(now["energy"], old["energy"], atol=1e-8, rtol=0)
        assert now["weights"] == pytest.approx(old["weights"], abs=1e-9, rel=0)
        for gauge in ("length", "velocity"):
            # Compare the entire signed P/Q decomposition before taking a square.
            np.testing.assert_allclose(now[gauge], old[gauge], atol=1e-9, rtol=0)
    for now, old in zip(case["records"], expected["records"], strict=True):
        assert now["iterations"] == old["iterations"]
        assert now["orbital_Ha"] == pytest.approx(old["orbital_Ha"], abs=1e-9, rel=0)
        for key in ("residual", "scf_Ha" if fixed else "core_Ha"):
            assert now[key] == pytest.approx(old[key], abs=1e-9, rel=0)
        if fixed:
            assert now["optimized_electrons"] == pytest.approx(10.012, abs=1e-12, rel=0)
    if model == "s":
        field.validate_oracle(case, fixed)
        for key in ("core_Ha", "singles_Ha", "operator_Ha"):
            np.testing.assert_allclose(
                case["oracle"][key], expected["oracle"][key], atol=1e-9, rtol=0
            )


@pytest.mark.slow
@pytest.mark.parametrize("model", ["s", "d4"])
def test_live_pair_matches_archived_optics_and_endpoint_changes(model):
    archive = json.loads((field.sd.HERE / "fe_virtual.json").read_bytes())
    previous = json.loads((field.sd.HERE / "fe_double.json").read_bytes())["runs"][model]
    report = field.summary(archive)
    pair = {}
    for fixed in (False, True):
        name = ("fixed_" if fixed else "") + model
        case = _live(name)
        _compare(case, archive["runs"][name], model, fixed)
        score = field.metrics(case, model, previous)
        assert score["roots"] == report[name]["roots"]
        for key in score.keys() - {"roots", "wall"}:
            np.testing.assert_allclose(score[key], report[name][key], atol=1e-8, rtol=0)
        pair[name] = case
    other = "fixed_" + model
    assert pair[model]["radial"] != pair[other]["radial"]
    # Both signs of the field change matter, including interference channels.
    for key in ("energy", "length", "velocity"):
        def difference(runs, key=key):
            return np.subtract(
                [r[key] for r in runs[model]["lines"]],
                [r[key] for r in runs[other]["lines"]],
            )
        np.testing.assert_allclose(difference(pair), difference(archive["runs"]),
                                   rtol=0, atol=1e-8 if key == "energy" else 1e-9)
