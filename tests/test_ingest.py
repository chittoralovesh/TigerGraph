"""Offline tests for the deterministic ingest layer (no TigerGraph, no LLM).

    .venv/Scripts/python -m pytest -q tests   (or: python tests/test_ingest.py)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tgrag.ingest.normalize import parse_money, split_gender, split_names  # noqa: E402
from tgrag.ingest.parse import classify_source, parse_infobox, parse_medals, parse_published, parse_results  # noqa: E402


def test_split_gender_units():
    assert split_gender("Men's 50-metre freestyle") == ("men", "50 m freestyle")
    assert split_gender("Men's 1,500 metre freestyle") == ("men", "1500 m freestyle")
    assert split_gender("Men's +100kg") == ("men", "+100 kg")
    assert split_gender("Women's 4 × 100 metres relay") == ("women", "4 x 100 m relay")


def test_split_names():
    assert split_names("Kim Je-deokKim Woo-jinLee Woo-seok") == ["Kim Je-deok", "Kim Woo-jin", "Lee Woo-seok"]
    assert split_names("John R. McKernan Jr.") == ["John R. McKernan Jr."]
    assert split_names("Andre De Grasse") == ["Andre De Grasse"]


def test_money():
    assert parse_money("$12.8 million") == (12_800_000.0, "USD")
    assert parse_money("50.9 crore")[1] == "INR"


def test_medals_team_by_noc():
    m = parse_medals({"gold": "CAN (4th title)", "goldNOC": "", "silver": "A BC D", "silverNOC": "USA"})
    assert m[0].noc == "CAN" and m[0].athletes == []
    assert m[1].noc == "USA"


def test_results_table():
    prose = "Results table\nRank | Athlete | Nation | Mark\n1 | A B | FIN | 14.92 m\nDSQ | C D | CZE | 15.19 m\n"
    r = parse_results(prose)
    assert r[0].rank == 1 and r[1].status == "DSQ" and r[1].noc == "CZE"


def test_authority_and_time():
    assert classify_source("LA28 shooting jury (signed certificate)")[0] == 4
    assert classify_source("Cycling stats blog")[0] == 1
    assert classify_source("Venue scoreboard operator")[0] == 2
    assert classify_source("Shooting federation (registration system)")[0] == 3
    assert classify_source("LA28 competition director (binding safety bulletin)")[0] == 4
    assert parse_published("2028-07-23 22:15 PDT (UTC−07:00)") == "2028-07-24T05:15Z"


def test_infobox():
    t, kv, rest = parse_infobox("[Infobox film]\n  name: X\n  director: Y\n\nProse here.")
    assert t == "film" and kv == {"name": "X", "director": "Y"} and "Prose" in rest


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
