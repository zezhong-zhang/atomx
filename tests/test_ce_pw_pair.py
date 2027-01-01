"""Synthetic SCF logs and real 160-site initialization. No production force solve."""

import numpy as np
import pytest

from docs.branch_physics import ce_pw_pair as p


@pytest.mark.parametrize("key", ["efg", "free"])
@pytest.mark.parametrize("geometry", ["original", "gfn2"])
def test_pair(key, geometry):
    c = p.cell(key, geometry)
    ce, a = p.job(c, "Ce", "/p")
    y, b = p.job(c, "Y", "/p")
    assert a["electrons"] == 961 and b["electrons"] == 960
    assert a["moment"] == 1 and b["moment"] == 0
    assert a["types"][4] == 2 and b["types"][4] == 1
    assert a["symbols"].count("Ce") == 1 and b["symbols"].count("Ce") == 0
    assert (
        ce.split("CELL_PARAMETERS")[1].replace("Ce ", "Y ")
        == y.split("CELL_PARAMETERS")[1]
    )
    for text, spec in [(ce, a), (y, b)]:
        assert f"tot_magnetization={spec['moment']}" in text
        assert "nspin=2" in text and "starting_magnetization" not in text
        assert "occupations='fixed'" in text
        assert "K_POINTS gamma" in text and "CELL_PARAMETERS angstrom" in text
        lines = (
            text.split("ATOMIC_POSITIONS angstrom\n")[1]
            .split("K_POINTS")[0]
            .splitlines()
        )
        assert [l.split()[0] for l in lines] == spec["symbols"]
        np.testing.assert_allclose(
            np.array([l.split()[1:] for l in lines], float),
            c["positions_A"],
            rtol=0,
            atol=2e-15,
        )
        assert p.digest(text.encode()) == spec["input_sha256"]
    assert p.job(c, "Ce", "/p", 100)[1]["title"] != a["title"]


def test_pinned_ce_requires_two_f_channels(monkeypatch):
    with pytest.raises(ValueError, match="unregistered"):
        p.check_upf("Ce", b"foreign")
    template = b"""<UPF><PP_HEADER element="Ce" z_valence="12" pseudo_type="PAW"
    has_so="F" relativistic="scalar" functional="SLA PW PBX PBC"/>
    <PP_PSWFC><PP_CHI.7 l="3" occupation="1"/><PP_CHI.8 l="3" occupation="0"/></PP_PSWFC></UPF>"""
    for data in [template, template.replace(b'l="3"', b'l="2"')]:
        monkeypatch.setitem(p.SPECIES, "Ce", (140.116, 12, "Ce.UPF", p.digest(data)))
        if data == template:
            assert p.check_upf("Ce", data)["reference_f_occupations"] == [1, 0]
        else:
            with pytest.raises(ValueError, match="channel"):
                p.check_upf("Ce", data)


def log(c, s):
    side = c["cell_A"][0][0]
    n = s["electrons"]
    m = s["moment"]
    lines = [
        f"""
Program PWSCF v.7.5 starts on ...
Title:
{s["title"]}
lattice parameter (alat) = {side / p.BOHR_A:.4f} a.u.
number of atoms/cell = 160
number of electrons = {n:.2f} (up: {480 + m:.2f}, down: 480.00)
number of Kohn-Sham states= 496
kinetic-energy cutoff = 80.0000 Ry
charge density cutoff = 800.0000 Ry
scf convergence threshold = 1.0E-08
a(1) = ( 1 0 0 )
a(2) = ( 0 1 0 )
a(3) = ( 0 0 1 )
site n. atom positions (alat units)"""
    ]
    for i, (symbol, v) in enumerate(
        zip(s["symbols"], np.array(c["positions_A"]) / side, strict=True), 1
    ):
        lines.append(
            f"{i} {symbol} tau( {i}) = (" + "".join(f"{x:12.7f}" for x in v) + " )"
        )
    lines.append(f"""
number of k points= 1
k(    1) = ( 0.0000000 0.0000000 0.0000000), wk = 1.0000000
!    total energy = -12345.0 Ry
estimated scf accuracy < 9.1E-09 Ry
total magnetization = {m:.2f} Bohr mag/cell
convergence has been achieved in 27 iterations
Forces acting on atoms (cartesian axes, Ry/au):""")
    for i, kind in enumerate(s["types"], 1):
        f = m * {1: -0.01, c["oxygen"][0] + 1: 0.01}.get(i, 0.0)
        lines.append(f"atom {i} type {kind} force = {f:.8f} 0.0 0.0")
    lines.append(
        f"Total force = {m * 0.014142:.6f} Total SCF correction = 0.000000\nJOB DONE."
    )
    return "\n".join(lines)


def test_collect(tmp_path, monkeypatch):
    fake = tmp_path / "qe"
    (fake / "bin").mkdir(parents=True)
    (fake / "bin/pw.x").write_bytes(b"placeholder")
    pp = fake / "share/sssp/precision"
    pp.mkdir(parents=True)
    for v in p.SPECIES.values():
        (pp / v[2]).write_bytes(b"placeholder")
    monkeypatch.setattr(p, "check_upf", lambda el, raw: {"element": el})
    directory = tmp_path / "pair"
    m = p.prepare(directory, fake)
    for name, s in m["jobs"].items():
        c = m["cells"][s["key"]]
        (directory / name / "pw.out").write_text(log(c, s))
    result = p.collect(directory)
    assert not result["localization_verified"]
    assert result["jobs"]["efg_Ce"]["force_eV_A"][0][0] == pytest.approx(-0.25711034)
    v = np.array(c["positions_A"][c["oxygen"][0]])
    assert result["contrast"]["free"]["radial_out_eV_A"][0] == pytest.approx(
        0.25711034 * v[0] / np.linalg.norm(v)
    )
    (directory / "efg_Y" / "pw.in").write_text("changed")
    with pytest.raises(ValueError, match="changed job"):
        p.verify(directory)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("atomx-", "wrong-"),
        ("481.00", "480.00"),
        ("1.00 Bohr", "0.00 Bohr"),
        ("tau( 1)", "tau( 2)"),
        ("tau( 1) = (", "tau( 1) = (0.1234567 "),
        ("Ry/au", "eV/A"),
        ("9.1E-09", "9.1E-07"),
        ("atom 5 type 2", "atom 5 type 1"),
        ("atom 1 type 1", "atom 2 type 1"),
        ("0.014142", "0.028284"),
        ("0.014142", "NaN"),
        ("JOB DONE.", ""),
        ("JOB DONE.", "JOB DONE.\nJOB DONE."),
        ("JOB DONE.", "convergence NOT achieved\nJOB DONE."),
    ],
)
def test_reject(old, new):
    c = p.cell("efg", "original")
    _, s = p.job(c, "Ce", "/p")
    text = log(c, s)
    assert old in text
    with pytest.raises(ValueError):
        p.parse(text.replace(old, new), c, s)


def test_real_initialization_records_are_not_scf_results():
    import json

    result = json.loads((p.ROOT / "docs/branch_physics/ce_pw_init.json").read_bytes())
    assert result["nstep"] == 0 and len(result["logs"]) == 8
    for name, h in result["sha256"].items():
        assert p.base.sha(p.ROOT / name) == h
    for name, r in result["logs"].items():
        assert r["electrons"] == 960 + int(name.endswith("_Ce"))
        assert r["electrons"] == 960 + r["moment"]
        assert r["input_sha256"] != r["dry_sha256"]
        assert r["predicted_GB_lower"] > 0 and r["init_s"] > 0
        assert "force_eV_A" not in r
