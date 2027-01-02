"""Joint human/agent review should surface conflicting plans before publication."""

from __future__ import annotations

import json
import subprocess

import pytest

from scripts import agent_work as work

AREAS = work.load(work.MAP)
EXAMPLE = work.MAP.with_name("cu_k.json")


@pytest.fixture
def plan():
    return work.load(EXAMPLE)


def test_checked_in_plan_and_guidance(capsys):
    doc = (work.ROOT / "AGENTS.md").read_bytes()
    assert len(doc.splitlines()) <= 150 and len(doc) <= 12 * 1024
    assert work.main(["check", str(EXAMPLE)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert set(report["states"]["runnable"]) == {"solver", "control"}
    assert report["states"]["waiting"] == ["replay"]
    assert not report["unmet"]
    assert (
        "control: review tests/test_cu_k_heldout.py with observables"
        in report["review_flags"]
    )
    assert (
        work.main(
            [
                "route",
                "src/atomx/data/qed.py",
                "data/experimental_spectra/catalog.json",
                "scripts/unmapped.py",
            ]
        )
        == 0
    )
    areas = json.loads(capsys.readouterr().out)
    assert set(areas) == {"physics", "evidence", "by-topic"}
    assert "tests/test_spectra_atlas.py" in areas["evidence"]["tests"]


def test_shared_probe_workflow_routes_to_observables():
    paths = [
        "src/atomx/workflows/l23.py",
        "src/atomx/embedding/l23_ionization.py",
        "src/atomx/embedding/l23_loss.py",
    ]
    routes = work.route(AREAS, paths)
    assert set(routes) == {"observables"}
    assert {
        "tests/test_l23_workflow.py",
        "tests/test_l23_ionization.py",
        "tests/test_l23_loss.py",
        "tests/test_nio_radial.py",
    } <= set(routes["observables"]["tests"])


def test_tracked_area_coverage(capsys):
    if not (work.ROOT / ".git").exists():
        pytest.skip("The tracked file inventory requires a Git checkout")
    assert work.main(["audit"]) == 0
    assert json.loads(capsys.readouterr().out)["source_files"] > 0


def test_map_requires_unique_assignment_and_real_tests():
    areas = {
        "integration": dict(
            owns="tests", consult=[], paths=["tests/"], tests=["tests/test_x.py"]
        )
    }
    tracked = {"src/atomx/new.py", "tests/test_x.py"}
    with pytest.raises(ValueError, match="unassigned"):
        work.audit(areas, tracked)
    areas["integration"]["paths"].append("src/atomx/")
    work.audit(areas, tracked)
    areas["other"] = dict(
        owns="new",
        consult=["integration"],
        tests=["tests/test_y.py"],
        paths=["src/atomx/new.py", "tests/test_y.py"],
    )
    with pytest.raises(ValueError, match="ambiguous"):
        work.area_for(areas, "src/atomx/new.py")
    with pytest.raises(ValueError, match="ambiguous"):
        work.audit(areas, tracked | {"tests/test_y.py"})
    with pytest.raises(ValueError, match="missing test"):
        work.audit(areas, {"src/atomx/new.py"})


@pytest.mark.parametrize(
    "path",
    [
        "../other",
        "/tmp/x",
        "C:/x",
        "a//b",
        "a/./b",
        "src/*",
        ".git/index",
        "src/atomx/physics",
    ],
)
def test_exact_file_claims(plan, path):
    plan["work"][0]["reads"].append(path)
    with pytest.raises(ValueError, match="exact"):
        work.check(plan, AREAS)


def test_scope_alias_and_parent_file(plan, tmp_path):
    (tmp_path / "alias").symlink_to(tmp_path / "file")
    item = plan["work"][1]
    item["writes"] = ["alias"]
    with pytest.raises(ValueError, match="symlinks"):
        work.check(plan, AREAS, tmp_path)
    item["writes"] = ["new/child"]
    plan["work"][0]["reads"] = ["new"]
    with pytest.raises(ValueError, match="parent"):
        work.check(plan, AREAS, tmp_path)


def test_exclusive_outputs_and_integration(plan):
    _, solver, control, _ = plan["work"]
    control["writes"] += solver["writes"]
    with pytest.raises(ValueError, match="writers"):
        work.check(plan, AREAS)
    control["writes"] = ["docs/README.md"]
    with pytest.raises(ValueError, match="integrator"):
        work.check(plan, AREAS)
    control["writes"] = ["PROJECT_INDEX.md"]
    with pytest.raises(ValueError, match="generated"):
        work.check(plan, AREAS)


def test_consumer_waits_and_cannot_use_failed_evidence(plan):
    baseline, solver, _, replay = plan["work"]
    baseline["gates"]["physics"]["status"] = "fail"
    report = work.check(plan, AREAS)
    assert report["unmet"] == {"baseline": ["baseline/physics: fail"]}
    assert report["states"]["runnable"] == []
    solver["status"] = "active"
    with pytest.raises(ValueError, match="dependency"):
        work.check(plan, AREAS)
    solver["status"] = "planned"
    replay["after"] = ["control"]
    with pytest.raises(ValueError, match="add dependency"):
        work.check(plan, AREAS)


def test_dependency_graph(plan):
    _, solver, control, replay = plan["work"]
    control["after"] = ["solver"]
    replay["after"] = ["control"]
    work.check(plan, AREAS)
    solver["after"] = ["replay"]
    with pytest.raises(ValueError, match="cycle"):
        work.check(plan, AREAS)
    solver["after"] = ["absent"]
    with pytest.raises(ValueError, match="unknown dependencies"):
        work.check(plan, AREAS)


def test_bad_handoff_or_blocked_state(plan):
    baseline, solver, *_ = plan["work"]
    baseline["gates"]["physics"]["evidence"] = " "
    with pytest.raises(ValueError, match="evidence"):
        work.check(plan, AREAS)
    baseline["status"] = "planned"
    with pytest.raises(ValueError, match="stale"):
        work.check(plan, AREAS)
    del baseline["gates"]
    solver["status"] = "blocked"
    solver["next"] = "measure at fixed resolution"
    with pytest.raises(ValueError, match="reason"):
        work.check(plan, AREAS)
    solver["reason"] = "missing inputs"
    assert work.check(plan, AREAS)["states"]["blocked"] == ["solver"]


def test_no_duplicate_keys(tmp_path, capsys):
    path = tmp_path / "duplicate.json"
    path.write_text('{"owner":"one","owner":"another"}')
    assert work.main(["check", str(path)]) == 1
    assert "duplicate" in json.loads(capsys.readouterr().err)["error"]


@pytest.fixture
def staged(tmp_path, plan):
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=tmp_path)

    git("init", "-q")
    (tmp_path / "old").write_text("before")
    git("add", "old")
    git(
        "-c",
        "user.name=fixture",
        "-c",
        "user.email=test@example.invalid",
        "-c",
        "commit.gpgsign=false",
        "-c",
        "core.hooksPath=/dev/null",
        "commit",
        "-qm",
        "base",
    )
    plan["base"] = git("rev-parse", "HEAD").decode().strip()
    item = plan["work"][0]
    item.update(reads=[], writes=["old", "new"], reviewer=item["owner"])
    plan["work"] = [item]
    return git


def test_staged_rename_unknown_and_partial_changes(staged, tmp_path, plan):
    def check():
        result = work.check(plan, AREAS, tmp_path)
        work.check_snapshot(tmp_path, plan, result)
        return result

    staged("mv", "old", "new")
    (tmp_path / "unrelated").write_text("other session")
    result = check()
    assert set(result["staged"]) == {"old", "new"} and result["review_flags"]
    assert len(result["index_sha256"]) == 64
    plan["work"][0]["writes"] = ["new"]
    with pytest.raises(ValueError, match="outside declared writes"):
        check()
    plan["work"][0]["writes"].append("old")
    (tmp_path / "new").write_text("partial")
    with pytest.raises(ValueError, match="unstaged"):
        check()
    staged("add", "new")
    assert result["index_sha256"] != check()["index_sha256"]
    assert "unrelated" in staged("status", "--short").decode()
    plan["base"] = "0" * 40
    with pytest.raises(ValueError, match="base differs"):
        check()


def test_reject_index_only_and_failed_gate(staged, tmp_path, plan):
    def check():
        work.check_snapshot(tmp_path, plan, work.check(plan, AREAS, tmp_path))

    (tmp_path / "PROJECT_INDEX.md").write_text("generated")
    staged("add", "PROJECT_INDEX.md")
    with pytest.raises(ValueError, match="expected staged"):
        check()
    (tmp_path / "new").write_text("changed")
    staged("add", "new")
    gates = plan["work"][0]["gates"]
    gates["physics"]["status"] = "unmeasured"
    with pytest.raises(ValueError, match="unmet"):
        check()
    for gate in gates.values():
        gate["status"] = "na"
    with pytest.raises(ValueError, match="code gate"):
        check()
