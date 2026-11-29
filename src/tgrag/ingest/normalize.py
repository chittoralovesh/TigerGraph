"""Deterministic text normalisation shared by ingest and the query-time tools.

Everything that turns free text into a graph key lives here, so the build and
the agent's tool layer always agree on what a name, an event or a sport is.
"""

from __future__ import annotations

import re
import unicodedata

_DASHES = "‐‑‒–—―−"
_STOP = set(
    """a an and are as at be been but by did do does for from had has have he her his
    how i if in into is it its of on or she so than that the their them then there
    these they this those to was were what when where which who whom why will with
    would you your about after before also any each more most no not only other our
    out over same such up all can could may might should s""".split()
)


def strip_accents(s: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))


def fold(s: str | None) -> str:
    """Lower-case, accent-free, punctuation-light form used for matching."""
    if not s:
        return ""
    s = strip_accents(str(s))
    for d in _DASHES:
        s = s.replace(d, "-")
    s = s.replace("×", " x ").replace("’", "'").replace("`", "'")
    s = s.lower()
    s = re.sub(r"'s\b", "", s)                 # men's -> men
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)  # 1,500 -> 1500
    s = re.sub(r"[^a-z0-9+.\s-]", " ", s)
    s = re.sub(r"(?<![0-9])\.|\.(?![0-9])", " ", s)  # keep decimals only
    s = re.sub(r"(?<=[a-z0-9])-(?=[a-z0-9])", " ", s)  # 50-metre -> 50 metre
    s = s.replace("-", " ")
    s = re.sub(r"(?<=\d)(?=[a-z])|(?<=[a-z])(?=\d)", " ", s)  # 100kg -> 100 kg
    return re.sub(r"\s+", " ", s).strip()


_UNIT = {
    "metres": "m", "metre": "m", "meters": "m", "meter": "m",
    "kilometres": "km", "kilometre": "km", "kilometers": "km", "kilometer": "km",
    "kilograms": "kg", "kilogram": "kg", "miles": "mile",
}
_GENDER_WORDS = {
    "men": "men", "mens": "men", "man": "men", "male": "men", "boys": "men",
    "women": "women", "womens": "women", "woman": "women", "female": "women",
    "ladies": "women", "girls": "women", "mixed": "mixed", "open": "open",
}


def unit_fold(s: str | None) -> str:
    return " ".join(_UNIT.get(t, t) for t in fold(s).split())


def split_gender(event_name: str | None) -> tuple[str, str]:
    """Return (gender, core) for an event name: "Men's 50-metre freestyle" -> ("men", "50 m freestyle")."""
    toks = unit_fold(event_name).split()
    gender = ""
    core = []
    for t in toks:
        g = _GENDER_WORDS.get(t)
        if g and not gender and g != "open":
            gender = g
            continue
        if g == "open" and not gender and not core:
            gender = "open"
            continue
        core.append(t)
    return gender or "open", " ".join(core)


_FILLER = {"category", "event", "events", "competition", "class", "division", "olympic", "olympics"}


def event_core(event_name: str | None, sport: str | None = "") -> tuple[str, str]:
    """(gender, core) with the sport's own words and filler removed.

    Wikipedia infoboxes name the same event differently across editions
    ("Women's judo 78 kg category" / "Women's 78 kg"); dropping the sport name and
    filler words gives one key per event across all Games.
    """
    gender, core = split_gender(event_name)
    sport_toks = set(unit_fold(sport).split())
    stems = {t[:-3] for t in sport_toks if t.endswith("ing") and len(t) > 6}
    toks = [t for t in core.split() if t not in sport_toks and t not in _FILLER and t not in stems]
    return gender, " ".join(toks) or core


def sport_key(sport: str | None) -> str:
    return fold(sport)


def name_key(name: str | None) -> str:
    """Key for people: accents, case and parentheticals ignored."""
    if not name:
        return ""
    name = re.sub(r"\([^)]*\)", " ", name)
    return fold(name)


def tokens(s: str | None, keep_stop: bool = False) -> list[str]:
    toks = unit_fold(s).split()
    if keep_stop:
        return toks
    return [t for t in toks if t not in _STOP and len(t) > 1 or t.isdigit()]


# ---------------------------------------------------------------- names
_NOSPLIT_PREFIX = re.compile(r"(?:\b|^)(Mc|Mac|De|Di|Da|Du|La|Le|Van|Von|O'|D')$")
_BOUNDARY = re.compile(r"(?<=[a-zß-ÿā-ſ\)])(?=[A-ZÀ-ÞĀ-ž])")


def split_names(raw: str | None) -> list[str]:
    """Split an infobox list such as "Kim Je-deokKim Woo-jinLee Woo-seok".

    Wikipedia list templates lose their separators when flattened, so names are
    glued together. A lower->upper transition inside a token marks the seam,
    except after prefixes such as Mc/Mac/De that legitimately precede capitals.
    """
    if not raw:
        return []
    parts = re.split(r"\n|;|\s/\s|•|·|,\s+(?!Jr\b|Sr\b|II\b|III\b)", raw)
    out: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        pieces: list[str] = []
        start = 0
        for i in range(1, len(p)):
            prev, cur = p[i - 1], p[i]
            if not (cur.isupper() and (prev.islower() or prev == ")")):
                continue
            left = p[start:i]
            if _NOSPLIT_PREFIX.search(left):
                continue
            pieces.append(left)
            start = i
        pieces.append(p[start:])
        for q in pieces:
            for r in re.split(r"(?<=\b(?:Jr|Sr)\.)(?=[A-Z])", q):
                r = r.strip(" ,")
                if r and r.lower() not in {"none", "n/a", "-", "unknown"}:
                    out.append(r)
    return out


def clean_person(name: str) -> str:
    """Strip qualifiers like "(acting)" and list bullets for the canonical display name."""
    name = re.sub(r"\s+", " ", re.sub(r"\([^)]*\)", " ", name)).strip(" ,")
    return re.sub(r"^[*•\-\s]+", "", name)


# ---------------------------------------------------------------- numbers
def first_int(s: str | None) -> int | None:
    if not s:
        return None
    m = re.search(r"\d[\d,]*", str(s))
    if not m:
        return None
    try:
        return int(m.group(0).replace(",", ""))
    except ValueError:
        return None


def first_year(s: str | None) -> int | None:
    if not s:
        return None
    m = re.search(r"\b(1[6-9]\d\d|20\d\d)\b", str(s))
    return int(m.group(1)) if m else None


_SCALE = {"thousand": 1e3, "million": 1e6, "billion": 1e9, "crore": 1e7, "lakh": 1e5, "m": 1e6, "bn": 1e9}
_CURRENCY = [("US$", "USD"), ("$", "USD"), ("£", "GBP"), ("€", "EUR"), ("₹", "INR"),
             ("¥", "JPY"), ("rs", "INR"), ("crore", "INR"), ("lakh", "INR")]


def parse_money(s: str | None) -> tuple[float | None, str]:
    """Parse "$12.8 million", "50.9 crore", "$10-12 million" -> (amount, currency)."""
    if not s:
        return None, ""
    raw = str(s)
    low = raw.lower()
    m = re.search(r"(\d[\d,]*(?:\.\d+)?)\s*(?:[" + _DASHES + r"-]\s*\d[\d,]*(?:\.\d+)?)?\s*(thousand|million|billion|crore|lakh|bn|m)?\b", low)
    if not m:
        return None, ""
    val = float(m.group(1).replace(",", ""))
    scale = m.group(2)
    if scale:
        val *= _SCALE[scale]
    cur = ""
    for sym, code in _CURRENCY:
        if sym in low[: m.end() + 8]:
            cur = code
            break
    return val, cur or "USD"
