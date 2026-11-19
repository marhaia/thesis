"""Privacy and provenance contracts for the history-free handoff."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_excluded_workspace_and_participant_surfaces_are_absent():
    for relative in (
        "Audit",
        "Literature",
        "planning",
        "User Study",
        "VAS",
        "ViCoP_transfer_2026-10-14",
        "hceye/gaze",
        "hceye/saliency_pred",
        "saliency/output",
    ):
        assert not (ROOT / relative).exists(), relative


def test_release_contains_no_developer_machine_identity():
    institutional_id = "Q" + "682780"
    forbidden = ("/Users/" + institutional_id, institutional_id)
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".git" in path.parts:
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if path == ROOT / "tests" / "test_stage1_cleanup.py":
            continue  # This upstream regression test contains its own sentinel.
        assert all(token not in text for token in forbidden), path


def test_sanitized_score_bundle_is_self_consistent():
    result = ROOT / "stage1/data/results/study_scores_75_2026-10-14"
    manifest = json.loads((result / "vicop_study_scores_75_manifest.json").read_text())
    for filename, identity in manifest["outputs"].items():
        artifact = result / filename
        assert artifact.stat().st_size == identity["bytes"]
        assert _sha256(artifact) == identity["sha256"]
    assert manifest["inputs"]["stimulus_zip"].startswith("external-inputs/")


def test_handoff_pins_the_resolvable_upstream_tree():
    manifest = json.loads((ROOT / "provenance/release_manifest.json").read_text())
    assert manifest["upstream"]["commit"] == (
        "e2c92fe7ec65df66bf18fe2a97d17a4e15b040ee"
    )
    assert manifest["upstream"]["tree"] == (
        "c024d5d0de51911db10f79cc90206b48139f403c"
    )
    assert manifest["publication"] == {
        "github_repository_created": False,
        "pushed": False,
        "requires_explicit_confirmation": True,
    }
