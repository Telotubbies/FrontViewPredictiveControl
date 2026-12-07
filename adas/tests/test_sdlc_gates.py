"""Automated SDLC G4 compliance gate tests for the ADAS stack.

Purpose:
    Enforces ``docs/process/SDLC.md`` governance, artifact completeness,
    MLOps/data YAML validity, ADR structure, deterministic flags-off identity,
    and surrogate loop p99 latency budget (< 45 ms).

Units & Frames:
    Latency assertions use milliseconds (ms); simulation parity uses SI units
    in the path Frenet frame (``s`` forward, ``e_y`` right positive).

Status:
    [SIM-SURROGATE]
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_FILES: tuple[str, ...] = (
    "docs/process/SDLC.md",
    "docs/process/FLAKY_TESTS.md",
    "docs/reports/TEMPLATE.md",
    "CHANGELOG.md",
    "models/manifest.yaml",
    "data/recipes/carla_det_v1.yaml",
)

REQUIRED_NONEMPTY_MD_DIRS: tuple[str, ...] = (
    "docs/requirements",
    "docs/adr",
    "docs/safety",
    "docs/runbooks",
)

REQUIRED_ADR_SECTIONS: tuple[str, ...] = (
    "context",
    "decision",
    "alternatives",
    "consequences",
)

MODEL_ID_PATTERN = re.compile(r"^[a-z0-9_]+-[a-z0-9_]+-[a-z0-9_]+-v[0-9]+$")
DISALLOWED_ONLINE_LICENSE_PATTERN = re.compile(r"(?<![A-Za-z])(A?GPL)\b", re.IGNORECASE)
NON_ONLINE_STATUS_MARKERS: tuple[str, ...] = ("deprecated", "sim_only", "offline", "retired")


def _load_yaml(rel_path: str) -> Any:
    path = REPO_ROOT / rel_path
    assert path.is_file(), f"Missing required YAML file: {rel_path}"
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert data is not None, f"Empty YAML file: {rel_path}"
    return data


def _extract_models(manifest: Any) -> list[dict[str, Any]]:
    if isinstance(manifest, list):
        return manifest
    if isinstance(manifest, dict) and isinstance(manifest.get("models"), list):
        return manifest["models"]
    raise AssertionError("models/manifest.yaml must be a list or a mapping with a 'models' list")


def _is_online_status(status: str) -> bool:
    lowered = status.lower()
    return not any(marker in lowered for marker in NON_ONLINE_STATUS_MARKERS)


@pytest.mark.parametrize("rel_path", REQUIRED_FILES)
def test_required_sdlc_files_exist(rel_path: str) -> None:
    """SDLC §15: required process, changelog, report template, and MLOps files exist."""
    target = REPO_ROOT / rel_path
    assert target.is_file(), f"Missing required SDLC file: {rel_path}"
    assert target.stat().st_size > 0, f"Required SDLC file is empty: {rel_path}"


@pytest.mark.parametrize("rel_dir", REQUIRED_NONEMPTY_MD_DIRS)
def test_required_sdlc_doc_directories_populated(rel_dir: str) -> None:
    """SDLC §15: required documentation directories exist and contain Markdown docs."""
    target = REPO_ROOT / rel_dir
    assert target.is_dir(), f"Missing required SDLC directory: {rel_dir}"
    md_files = sorted(target.glob("*.md"))
    assert len(md_files) >= 1, f"SDLC directory has no Markdown files: {rel_dir}"


def test_model_manifest_schema_and_licensing() -> None:
    """SDLC §9 & §10: models/manifest.yaml has valid schema, required fields, and no GPL online."""
    manifest = _load_yaml("models/manifest.yaml")
    models = _extract_models(manifest)
    assert len(models) >= 1, "models/manifest.yaml must declare at least one model"

    seen_ids: set[str] = set()
    for entry in models:
        assert isinstance(entry, dict), f"Model entry must be a mapping: {entry!r}"
        for req_key in ("id", "license", "status"):
            assert req_key in entry and entry[req_key], (
                f"Model entry missing required non-empty field {req_key!r}: {entry!r}"
            )
        model_id = str(entry["id"])
        assert MODEL_ID_PATTERN.match(model_id), (
            f"Model id {model_id!r} violates SDLC §9 '<task>-<arch>-<data>-v<N>' format"
        )
        assert model_id not in seen_ids, f"Duplicate model id in manifest: {model_id}"
        seen_ids.add(model_id)

        license_str = str(entry["license"])
        status_str = str(entry["status"])
        if _is_online_status(status_str):
            assert not DISALLOWED_ONLINE_LICENSE_PATTERN.search(license_str), (
                f"Online model {model_id!r} (status={status_str!r}) has disallowed "
                f"GPL/AGPL license {license_str!r} per SDLC §10"
            )


def test_data_recipe_carla_det_v1_schema() -> None:
    """SDLC §9: data/recipes/carla_det_v1.yaml defines towns, weather, sensors, and split rules."""
    recipe = _load_yaml("data/recipes/carla_det_v1.yaml")
    assert isinstance(recipe, dict), "carla_det_v1.yaml must be a YAML mapping"
    assert recipe.get("recipe_id") == "carla_det_v1"

    collection = recipe.get("collection")
    assert isinstance(collection, dict), "carla_det_v1.yaml missing 'collection' mapping"
    assert collection.get("towns"), "collection.towns must be non-empty"
    assert collection.get("seeds_per_town"), "collection.seeds_per_town must be non-empty"
    assert collection.get("weather_presets"), "collection.weather_presets must be non-empty"

    spawn_policy = collection.get("spawn_policy")
    assert isinstance(spawn_policy, dict), "collection.spawn_policy must be present"
    assert spawn_policy.get("exclude_eval_spawns") is True
    assert spawn_policy.get("exclude_holdout_routes") is True

    sensors = recipe.get("sensors")
    assert isinstance(sensors, dict) and len(sensors) >= 1, "sensors mapping must be non-empty"

    split = recipe.get("split")
    assert isinstance(split, dict) and split.get("strategy") == "by_drive"


def test_adr_files_have_required_sections() -> None:
    """SDLC §4: every numbered ADR contains Context, Decision, Alternatives, and Consequences."""
    adr_dir = REPO_ROOT / "docs" / "adr"
    assert adr_dir.is_dir(), "Missing docs/adr directory"
    adr_files = sorted(adr_dir.glob("[0-9][0-9][0-9][0-9]-*.md"))
    assert len(adr_files) >= 1, "Expected at least one numbered ADR file in docs/adr/"

    for adr_path in adr_files:
        text = adr_path.read_text(encoding="utf-8")
        headings = [
            line.lstrip("#").strip().lower()
            for line in text.splitlines()
            if line.lstrip().startswith("#")
        ]
        for section in REQUIRED_ADR_SECTIONS:
            assert any(section in h for h in headings), (
                f"ADR {adr_path.name} missing required section heading matching {section!r}"
            )


def test_deterministic_parity_identity_gate(tmp_path: Path) -> None:
    """SDLC §7: flags-off ident.py run twice is bit-identical and cmp_ident.py catches drift."""
    base_out = tmp_path / "ident_base.json"
    cand_out = tmp_path / "ident_cand.json"

    for out_file in (base_out, cand_out):
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "tools.parity.ident",
                "--scenarios",
                "LK-straight-30",
                "LK-arc-R100-50",
                "--t-end",
                "2.0",
                "--out",
                str(out_file),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"ident.py failed: {proc.stderr}\n{proc.stdout}"
        assert out_file.is_file()

    cmp_ok = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.parity.cmp_ident",
            "--base",
            str(base_out),
            "--cand",
            str(cand_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cmp_ok.returncode == 0, f"cmp_ident.py mismatch: {cmp_ok.stderr}\n{cmp_ok.stdout}"

    # Verify cmp_ident.py fails with non-zero exit when candidate output drifts.
    perturbed = json.loads(cand_out.read_text(encoding="utf-8"))
    perturbed["scenarios"][0]["e_y_max_m"] = float(perturbed["scenarios"][0]["e_y_max_m"]) + 1e-3
    perturbed_out = tmp_path / "ident_perturbed.json"
    perturbed_out.write_text(json.dumps(perturbed, indent=2), encoding="utf-8")

    cmp_fail = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.parity.cmp_ident",
            "--base",
            str(base_out),
            "--cand",
            str(perturbed_out),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert cmp_fail.returncode != 0, "cmp_ident.py should return non-zero on perturbed candidate"


def test_profile_loop_within_p99_budget(tmp_path: Path) -> None:
    """SDLC §3 & §7: tools/profile_loop.py runs cleanly and reports loop p99 < 45 ms."""
    out_json = tmp_path / "profile.json"
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "tools.profile_loop",
            "--ticks",
            "50",
            "--warmup",
            "5",
            "--budget-ms",
            "45.0",
            "--out",
            str(out_json),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"profile_loop.py failed: {proc.stderr}\n{proc.stdout}"
    assert out_json.is_file()

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["within_budget"] is True
    assert report["measured_ticks"] == 50
    assert report["loop"]["p99_ms"] < 45.0
    assert "lateral_control" in report["stages"]
