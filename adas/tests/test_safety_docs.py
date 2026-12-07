"""DOC-01: every draft safety document says so on its first line."""
from pathlib import Path

DOCS = Path(__file__).parents[1] / "safety" / "docs"


def test_every_safety_draft_carries_the_banner() -> None:
    docs = sorted(DOCS.glob("*.md"))
    assert len(docs) >= 4
    for doc in docs:
        first = doc.read_text(encoding="utf-8").splitlines()[0]
        assert first.startswith("DRAFT - NOT REVIEWED - NOT A SAFETY CASE"), doc.name


ROOT = Path(__file__).parents[2]
TRACE = (DOCS / "REQUIREMENTS_TRACE.md").read_text(encoding="utf-8")
CARD = (ROOT / "docs" / "project_design" / "MODEL_CARD.md").read_text(encoding="utf-8")
DESIGN = (ROOT / "docs" / "project_design" / "AI_PERCEPTION_DESIGN.md").read_text(encoding="utf-8")
STATUSES = {"PASS", "MISS", "PENDING", "PARKED", "NOT-IMPLEMENTED"}
PENDING_FILES = {"m7", "p56", "pacc", "p47", "p8"}


def _exit_rows() -> list[list[str]]:
    rows = [ln for ln in TRACE.splitlines() if ln.startswith("| EX-P")]
    return [[c.strip() for c in ln.strip("|").split("|")] for ln in rows]


def test_every_exit_row_has_a_status_and_cites_a_report() -> None:
    rows = _exit_rows()
    assert {r[0].split("-")[1] for r in rows} >= {f"P{i}" for i in range(1, 9)}
    for r in rows:
        assert len(r) == 6, r[0]
        assert r[5] in STATUSES, r[0]
        assert "-report.md" in r[4] or "progress.md" in r[4], r[0]
        if r[5] == "PENDING":
            assert "PENDING(" in r[4], r[0]


def test_pending_tokens_name_a_known_report() -> None:
    import re

    for text in (TRACE, CARD, DESIGN):
        for name in re.findall(r"PENDING\(([\w-]+\.md)\)", text):
            assert name.endswith("-report.md") and name[: -len("-report.md")] in PENDING_FILES, name


def test_every_model_card_has_licence_and_latency() -> None:
    cards = CARD.split("## Model:")[1:]
    assert len(cards) >= 3
    for card in cards:
        assert "* Licence:" in card, card.splitlines()[0]
        assert "* Measured latency:" in card, card.splitlines()[0]


def test_hara_links_new_hazards_to_mechanisms() -> None:
    hara = (DOCS / "HARA_DRAFT.md").read_text(encoding="utf-8")
    for hid in ("H-09", "H-10", "H-11", "H-12"):
        row = next(ln for ln in hara.splitlines() if ln.startswith(f"| {hid} "))
        assert "adas/" in row and "-report.md" in row, hid


def test_every_cited_test_exists() -> None:
    """A `path::name` citation (also `::a`, `b` lists) must name a real test function."""
    import re

    hara = (DOCS / "HARA_DRAFT.md").read_text(encoding="utf-8")
    pat = re.compile(r"(adas/tests/\w+\.py)::(\w+)((?:`,\s*`\w+)*)")
    n = 0
    for text in (TRACE, hara, CARD, DESIGN):
        for path, first, rest in pat.findall(text):
            src = (ROOT / path).read_text(encoding="utf-8")
            for name in [first, *re.findall(r"\w+", rest)]:
                assert f"def {name}(" in src, f"{path}::{name}"
                n += 1
    assert n >= 10
