"""Test the drawing of a project's linkage settings in the final report."""

import pytest

from pprl_kit import _report
from pprl_kit._linkage_diagram import linkage_diagram
from pprl_kit._people import read_people
from pprl_kit._shared import now
from pprl_kit._typst import literal, pdf
from tests.helpers.project import PROJECT_SETTINGS, REPORT_SETTINGS


def _settings(
    shares: dict[str, float], threshold: float = 0.9, **hashing: object
) -> dict:
    """Return the settings that are drawn. Every field is required for hashing."""
    return {
        "fields": {
            name: {"type": "text", "share": share, "required_for_hashing": True}
            for name, share in shares.items()
        },
        "hashing": {"bits": 4096, "fill": 0.2, "xor_folds": 1, "record_salt": None}
        | hashing,
        "linkage": {"threshold": threshold},
    }


USUAL = _settings({"name": 0.6, "dob": 0.4})
OPTIONAL = USUAL | {
    "fields": USUAL["fields"]
    | {"dob": USUAL["fields"]["dob"] | {"required_for_hashing": False}}
}
DATED = USUAL | {
    "fields": USUAL["fields"] | {"dob": USUAL["fields"]["dob"] | {"type": "date"}}
}


@pytest.mark.parametrize(
    "changed",
    [
        _settings({"name": 0.6, "zip": 0.4}),
        _settings({"name": 0.7, "dob": 0.3}),
        _settings({"dob": 0.4, "name": 0.6}),
        OPTIONAL,
        DATED,
        _settings({"name": 0.6, "dob": 0.4}, bits=2048),
        _settings({"name": 0.6, "dob": 0.4}, fill=0.3),
        _settings({"name": 0.6, "dob": 0.4}, xor_folds=2),
        _settings({"name": 0.6, "dob": 0.4}, record_salt={"field": "dob", "length": 4}),
        _settings({"name": 0.6, "dob": 0.4}, threshold=0.8),
    ],
    ids=[
        "name",
        "share",
        "order",
        "required",
        "type",
        "bits",
        "fill",
        "folds",
        "salt",
        "threshold",
    ],
)
def test_shows_each_setting(changed: dict) -> None:
    """The same settings give the same drawing, and any other settings another one."""
    assert linkage_diagram(USUAL) == linkage_diagram(USUAL)
    assert linkage_diagram(changed) != linkage_diagram(USUAL)


@pytest.mark.parametrize(
    "settings",
    [
        _settings({"x" * 64: 1.0}, threshold=0, bits=65_536, xor_folds=10),
        _settings({f"field_{n}": 0.02 for n in range(50)}, threshold=1, fill=0.98),
        _settings({"y" * 63 + str(n): 0.1 for n in range(10)}, xor_folds=0),
        _settings(
            {"name": 0.999, "zip": 0.001}, record_salt={"field": "zip", "length": None}
        ),
        _settings({"<b>&\"'": 0.5, "Prénom": 0.5}),
    ],
    ids=["one field", "most fields", "long names", "small share", "markup"],
)
def test_extremes(settings: dict) -> None:
    """Every field is named in full, and the drawing suits an archival PDF."""
    svg = linkage_diagram(settings)
    for name in settings["fields"]:
        escaped = name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        escaped = escaped.replace('"', "&quot;").replace("'", "&#x27;")
        assert escaped in svg, name
    pdf(f'#image(bytes({literal(svg)}), format: "svg")', now())


@pytest.mark.parametrize(
    "project", [PROJECT_SETTINGS, REPORT_SETTINGS], ids=lambda p: p["output"]
)
def test_without_receipts(project: dict) -> None:
    """The report shows the settings even if no receipt was received."""
    data = _report._Data(
        project=project,
        people=read_people(project),
        known={},
        received=_report._Received({}, [], []),
        coordinator=_report._read_runs([]),
    )
    link = _report._write_sections(data, _report._Cells({}, set()))["link"]
    assert literal(linkage_diagram(project)) in link
    assert "#missing" in link
