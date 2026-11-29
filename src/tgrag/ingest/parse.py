"""Parse corpus.jsonl into typed records, deterministically and without an LLM.

Every document becomes a ``Document``. On top of that:
  * ``[Infobox Olympic event]`` articles (and event articles that lost their
    infobox but keep the "<Sport> at the <year> <season> Olympics - <event>"
    title) become ``OlympicEvent`` records with medallists and NOCs;
  * a "Results table" section becomes per-athlete ``Result`` rows (rank, mark,
    DSQ/DNS status);
  * films, officeholders (one ``OfficeTerm`` per numbered office) and people
    become their own records;
  * provenance records ("Source:" / "Published:" headers) become
    ``SourceRecord``s with an authority tier and a UTC publication time;
  * every document is split into passage chunks for the term index.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Iterator

from .normalize import (
    clean_person, event_core, first_int, first_year, parse_money, split_gender, split_names,
    sport_key, tokens,
)

TITLE_RE = re.compile(
    r"^(?P<sport>.+?) at the (?P<year>\d{4}) (?P<season>Summer|Winter) (?:Olympics|Olympic Games)"
    r"(?:\s*[–—-]\s*(?P<event>.+))?$"
)
INFOBOX_RE = re.compile(r"\s*\[Infobox (?P<type>[^\]]+)\]\n(?P<body>(?:[ \t]+[^\n]*(?:\n|$))*)")
KV_RE = re.compile(r"^[ \t]+([A-Za-z0-9_ ]+?):[ \t]?(.*)$")
NOC_RE = re.compile(r"\b([A-Z]{3})\b")


@dataclass
class Document:
    doc_id: str
    title: str
    kind: str
    infobox_type: str
    synthetic: bool
    approx_tokens: int
    text: str
    infobox: dict
    lead: str


@dataclass
class Medal:
    medal: str           # gold / silver / bronze
    athletes: list[str]  # empty for a team listed only by NOC
    noc: str
    raw: str


@dataclass
class Result:
    rank: int            # 0 when not ranked (DSQ, DNS, DNF ...)
    rank_raw: str
    athlete: str
    noc: str
    mark: str
    status: str          # "" | DSQ | DNS | DNF | ...


@dataclass
class OlympicEvent:
    doc_id: str
    title: str
    sport: str
    year: int
    season: str
    event_name: str
    gender: str
    core: str
    venue: str = ""
    date: str = ""
    competitors: int = -1
    nations: int = -1
    win_value: str = ""
    prev_year: int = 0
    next_year: int = 0
    synthetic: bool = False
    medals: list[Medal] = field(default_factory=list)
    results: list[Result] = field(default_factory=list)

    @property
    def games(self) -> str:
        return f"{self.year} {self.season}"

    @property
    def family(self) -> str:
        return f"{sport_key(self.sport)}|{self.season.lower()}|{self.gender}|{self.core}"


@dataclass
class Film:
    doc_id: str
    title: str
    year: int
    directors: list[str]
    producers: list[str]
    writers: list[str]
    starring: list[str]
    starring_raw: str
    gross: float
    gross_cur: str
    gross_raw: str
    budget: float
    budget_cur: str
    budget_raw: str
    runtime: str
    country: str
    language: str
    studio: str
    based_on: str


@dataclass
class OfficeTerm:
    term_id: str
    doc_id: str
    holder: str
    office: str
    order: str
    term_start: str
    term_end: str
    start_year: int
    end_year: int
    predecessors: list[str]
    successors: list[str]
    slot: int


@dataclass
class SourceRecord:
    doc_id: str
    title: str
    source: str
    published_raw: str
    published_utc: str
    authority_rank: int
    authority_label: str
    body: str
    version_refs: list[str]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    ordinal: int
    text: str
    terms: dict[str, int]
    length: int


@dataclass
class Corpus:
    documents: list[Document] = field(default_factory=list)
    events: list[OlympicEvent] = field(default_factory=list)
    films: list[Film] = field(default_factory=list)
    terms: list[OfficeTerm] = field(default_factory=list)
    sources: list[SourceRecord] = field(default_factory=list)
    chunks: list[Chunk] = field(default_factory=list)
    persons: dict[str, dict] = field(default_factory=dict)  # doc_id -> infobox of person-like docs


# ------------------------------------------------------------------ helpers
def read_jsonl(path: str) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                yield json.loads(line)


def parse_infobox(text: str) -> tuple[str, dict, str]:
    """Return (infobox_type, key->value, remaining prose)."""
    m = INFOBOX_RE.match(text)
    if not m:
        return "", {}, text
    kv: dict[str, str] = {}
    last = None
    for line in m.group("body").splitlines():
        mm = KV_RE.match(line)
        if mm:
            last = mm.group(1).strip()
            kv[last] = mm.group(2).strip()
        elif last and line.strip():
            kv[last] += "\n" + line.strip()
    return m.group("type").strip(), kv, text[m.end():]


SYN_NOTICE_RE = re.compile(r"^\s*\[Synthetic document:[^\]]*\]\s*", re.S)


def strip_notice(text: str) -> str:
    return SYN_NOTICE_RE.sub("", text, count=1)


def lead_paragraph(prose: str) -> str:
    for p in re.split(r"\n\s*\n", strip_notice(prose)):
        p = p.strip()
        if len(p) > 40 and not p.startswith("Source:"):
            return p[:600]
    return prose.strip()[:600]


def _noc(v: str | None) -> str:
    if not v:
        return ""
    m = NOC_RE.search(v)
    return m.group(1) if m else ""


# ------------------------------------------------------------------ events
_MEDAL_SLOTS = [
    ("gold", ["gold"], ["goldNOC"]),
    ("gold", ["gold2"], ["goldNOC2", "gold2NOC"]),
    ("silver", ["silver"], ["silverNOC"]),
    ("silver", ["silver2"], ["silverNOC2", "silver2NOC"]),
    ("silver", ["silver3"], ["silverNOC3", "silver3NOC"]),
    ("bronze", ["bronze"], ["bronzeNOC"]),
    ("bronze", ["bronze2"], ["bronzeNOC2", "bronze2NOC"]),
    ("bronze", ["bronze3"], ["bronzeNOC3", "bronze3NOC"]),
]


def parse_medals(kv: dict) -> list[Medal]:
    out = []
    for medal, nkeys, ckeys in _MEDAL_SLOTS:
        raw = next((kv[k] for k in nkeys if kv.get(k)), "")
        noc_raw = next((kv[k] for k in ckeys if kv.get(k)), "")
        if not raw and not noc_raw:
            continue
        noc = _noc(noc_raw)
        athletes: list[str] = []
        if raw and re.fullmatch(r"[A-Z]{3}(\s*\(.*\))?", raw.strip()):
            noc = noc or _noc(raw)  # team listed only by its NOC
        else:
            athletes = [clean_person(a) for a in split_names(raw)]
            athletes = [a for a in athletes if a and a.lower() != "cox"]
        out.append(Medal(medal, athletes, noc, raw))
    return out


_RESULT_HDR = re.compile(r"^Results table\s*$", re.M)
_STATUS = {"DSQ", "DNS", "DNF", "DQ", "NM", "WD", "AC", "DNQ", "NH"}


def parse_results(prose: str) -> list[Result]:
    """Parse the "Results table" section (final standings)."""
    m = _RESULT_HDR.search(prose)
    if not m:
        return []
    lines = prose[m.end():].strip().splitlines()
    if not lines or not lines[0].startswith("Rank"):
        return []
    header = [h.strip().lower() for h in lines[0].split("|")]

    def col(*names: str) -> int:
        for i, h in enumerate(header):
            if any(n in h for n in names):
                return i
        return -1

    ia = col("athlete", "name", "rower", "cyclist", "team", "player", "pair", "boxer", "fencer")
    ino = col("nation", "noc", "country")
    im = next((i for i in range(1, len(header)) if i not in (ia, ino)), -1)
    out = []
    for ln in lines[1:]:
        if "|" not in ln:
            break
        cells = [c.strip() for c in ln.split("|")]
        rr = cells[0]
        status = rr.upper() if rr.upper() in _STATUS else ""
        rank = 0 if status else (first_int(rr) or 0)
        out.append(Result(
            rank=rank, rank_raw=rr,
            athlete=cells[ia] if 0 <= ia < len(cells) else "",
            noc=_noc(cells[ino]) if 0 <= ino < len(cells) else "",
            mark=cells[im] if 0 <= im < len(cells) else "",
            status=status,
        ))
    return out


def parse_event(doc: dict, kv: dict, prose: str) -> OlympicEvent | None:
    tm = TITLE_RE.match(doc["title"].strip())
    games = kv.get("games", "")
    gy = first_year(games)
    season = "Winter" if "winter" in games.lower() else ("Summer" if "summer" in games.lower() else "")
    key_name = ""
    if tm:
        sport = tm.group("sport").strip()
        year = gy or int(tm.group("year"))
        season = season or tm.group("season")
        ev_name = kv.get("event") or tm.group("event") or ""
        key_name = tm.group("event") or ""   # article titles name events consistently across editions
    else:
        if not kv:
            return None
        sport, year, ev_name = "", gy or 0, kv.get("event", "")
    if not year:
        return None
    gender, core = event_core(key_name or ev_name, sport)
    if gender == "open":
        gender = event_core(ev_name, sport)[0]
    ev = OlympicEvent(
        doc_id=doc["doc_id"], title=doc["title"], sport=sport, year=year, season=season,
        event_name=ev_name.strip(), gender=gender, core=core,
        venue=(kv.get("venue") or kv.get("venues") or "").replace("\n", "; "),
        date=(kv.get("date") or kv.get("dates") or "").replace("\n", " "),
        competitors=first_int(kv.get("competitors")) or -1,
        nations=first_int(kv.get("nations")) or -1,
        win_value=kv.get("win_value", ""),
        prev_year=first_year(kv.get("prev")) or 0,
        next_year=first_year(kv.get("next")) or 0,
        synthetic=bool(doc.get("synthetic")),
    )
    ev.medals = parse_medals(kv)
    ev.results = parse_results(prose)
    return ev


# ------------------------------------------------------------------ films / offices
def parse_film(doc: dict, kv: dict) -> Film:
    gross, gcur = parse_money(kv.get("gross"))
    budget, bcur = parse_money(kv.get("budget"))
    writers = split_names(kv.get("writer")) + split_names(kv.get("screenplay")) + split_names(kv.get("story"))
    return Film(
        doc_id=doc["doc_id"],
        title=kv.get("name") or re.sub(r"\s*\((?:\d{4} )?film\)$", "", doc["title"]),
        year=first_year(kv.get("released")) or 0,
        directors=[clean_person(x) for x in split_names(kv.get("director"))],
        producers=[clean_person(x) for x in split_names(kv.get("producer"))],
        writers=[clean_person(x) for x in dict.fromkeys(writers)],
        starring=[clean_person(x) for x in split_names(kv.get("starring"))],
        starring_raw=kv.get("starring", ""),
        gross=gross if gross is not None else -1.0, gross_cur=gcur, gross_raw=kv.get("gross", ""),
        budget=budget if budget is not None else -1.0, budget_cur=bcur, budget_raw=kv.get("budget", ""),
        runtime=kv.get("runtime", ""), country=kv.get("country", ""), language=kv.get("language", ""),
        studio=kv.get("studio") or kv.get("production_companies") or "", based_on=kv.get("based_on", ""),
    )


_OFFICE_FALLBACK = ("state_house", "state_senate", "state_assembly", "constituency_mp", "constituency_am", "riding")


def parse_offices(doc: dict, kv: dict, holder: str) -> list[OfficeTerm]:
    out = []
    for slot in [""] + [str(i) for i in range(1, 10)]:
        keys = [f"office{slot}", f"term_start{slot}", f"predecessor{slot}", f"successor{slot}"]
        if not any(kv.get(k) for k in keys):
            continue
        office = kv.get(f"office{slot}", "")
        if not office and kv.get(f"order{slot}"):
            # "72nd Governor of Maine": the order line names the office
            office = re.sub(r"^\s*\d+(?:st|nd|rd|th)\s+", "", kv[f"order{slot}"])
        if not office:
            for base in _OFFICE_FALLBACK:
                v = kv.get(f"{base}{slot}")
                if v:
                    office = f"{base.replace('_', ' ')}: {v}"
                    break
        ts, te = kv.get(f"term_start{slot}", ""), kv.get(f"term_end{slot}", "")
        out.append(OfficeTerm(
            term_id=f"{doc['doc_id']}#{slot or 0}", doc_id=doc["doc_id"], holder=holder,
            office=office.replace("\n", " "), order=kv.get(f"order{slot}", ""),
            term_start=ts, term_end=te or ("present" if ts else ""),
            start_year=first_year(ts) or 0, end_year=first_year(te) or 0,
            predecessors=[clean_person(x) for x in split_names(kv.get(f"predecessor{slot}"))],
            successors=[clean_person(x) for x in split_names(kv.get(f"successor{slot}"))
                        if "other offices" not in x.lower()],
            slot=int(slot or 0),
        ))
    return out


# ------------------------------------------------------------------ source records
# Authority is judged from the self-described channel (the "Source:" line), never
# from the claims inside: a record that repeats an official decision is still only
# as authoritative as the channel that published it. Tiers, strongest first:
#   4 official_decision  signed / certified / jury / binding decisions
#   3 official_record    operational systems of record (registration, schedules, logs)
#   2 provisional        scoreboards, drafts, automated notices, interested parties
#   1 unverified         blogs, newsletters, aggregators, fans, spectators, volunteers
_TIER_PATTERNS = [
    (4, "official_decision",
     r"\bsigned\b|\bcertified\b|certificate|\bjury\b|\bbinding\b|\bdecision\b|photo.?finish|transfer notice|\bapproved\b"),
    (1, "unverified_secondary",
     r"blog|newsletter|bulletin|aggregator|headline|\bfan\b|spectator|volunteer|tourism|third.party|"
     r"social media|notebook|voice note|\bmemo\b|website|\bsite\b|media feed|roundup"),
    (2, "provisional_or_derivative",
     r"scoreboard|provisional|\bdraft\b|planning office|automated|ticketing|media desk|delegation|"
     r"data feed|contractor|export|analytics"),
    (3, "official_record",
     r"registration|official timing|schedule|operations|\blog\b|gate access|security desk|federation|"
     r"race director|competition director|\bofficial\b|\bcontrol desk\b|inspector|\bofficer\b"),
]


def classify_source(source: str, title: str = "") -> tuple[int, str]:
    s = source.lower()
    for rank, label, pat in _TIER_PATTERNS:
        if re.search(pat, s):
            return rank, label
    if re.search(r"draft|provisional", title.lower()):
        return 2, "provisional_or_derivative"
    return 1, "unverified_secondary"


_TZ = {"PDT": -7, "PST": -8, "CET": 1, "CEST": 2, "UTC": 0, "GMT": 0, "EDT": -4, "EST": -5, "BST": 1}


def parse_published(raw: str) -> str:
    m = re.match(r"(\d{4}-\d{2}-\d{2})[ T](\d{1,2}:\d{2})", raw)
    if not m:
        return ""
    dt = datetime.strptime(f"{m.group(1)} {m.group(2)}", "%Y-%m-%d %H:%M")
    off = None
    mo = re.search(r"UTC\s*([+\-−])\s*(\d{1,2}):?(\d{2})?", raw)
    if mo:
        sign = -1 if mo.group(1) in "-−" else 1
        off = sign * (int(mo.group(2)) + int(mo.group(3) or 0) / 60)
    else:
        for k, v in _TZ.items():
            if re.search(rf"\b{k}\b", raw):
                off = v
                break
    utc = dt - timedelta(hours=off or 0)
    return utc.replace(tzinfo=timezone.utc).strftime("%Y-%m-%dT%H:%MZ")


def parse_source(doc: dict) -> SourceRecord | None:
    text = strip_notice(doc["text"])
    ms = re.search(r"^Source:\s*(.+)$", text, re.M)
    mp = re.search(r"^Published:\s*(.+)$", text, re.M)
    if not ms or not mp:
        return None
    body = text[max(ms.end(), mp.end()):].strip()
    rank, label = classify_source(ms.group(1), doc["title"])
    vrefs = sorted({m.group(0).lower() for m in re.finditer(r"\bv\d+(?:\.\d+)+\b", body + " " + doc["title"])})
    return SourceRecord(
        doc_id=doc["doc_id"], title=doc["title"].strip(), source=ms.group(1).strip(),
        published_raw=mp.group(1).strip(), published_utc=parse_published(mp.group(1)),
        authority_rank=rank, authority_label=label, body=body, version_refs=vrefs,
    )


# ------------------------------------------------------------------ chunks
CHUNK_WORDS = 110


def make_chunks(doc_id: str, title: str, infobox_type: str, kv: dict, prose: str) -> list[Chunk]:
    pieces: list[str] = []
    if kv:
        pieces.append(f"[{infobox_type}] " + "; ".join(f"{k}: {v}" for k, v in kv.items() if v))
    paras = [p.strip() for p in re.split(r"\n\s*\n", strip_notice(prose)) if p.strip()]
    buf: list[str] = []
    n = 0
    for p in paras:
        w = len(p.split())
        if buf and n + w > CHUNK_WORDS:
            pieces.append("\n".join(buf))
            buf, n = [], 0
        if w > CHUNK_WORDS * 2:  # very long paragraph: split by sentences
            cur: list[str] = []
            cn = 0
            for s in re.split(r"(?<=[.!?])\s+|\n", p):
                sw = len(s.split())
                if cur and cn + sw > CHUNK_WORDS:
                    pieces.append(" ".join(cur))
                    cur, cn = [], 0
                cur.append(s)
                cn += sw
            buf, n = (cur, cn) if cur else ([], 0)
            continue
        buf.append(p)
        n += w
    if buf:
        pieces.append("\n".join(buf))
    title_terms = tokens(title)
    out = []
    for i, txt in enumerate(pieces):
        tf: dict[str, int] = {}
        for t in tokens(txt) + title_terms:  # every passage knows its article's title
            tf[t] = tf.get(t, 0) + 1
        out.append(Chunk(f"{doc_id}#{i}", doc_id, i, txt, tf, sum(tf.values())))
    return out


# ------------------------------------------------------------------ driver
def parse_corpus(path: str) -> Corpus:
    c = Corpus()
    for doc in read_jsonl(path):
        text = doc["text"]
        ib_type, kv, prose = parse_infobox(text)
        title = doc["title"].strip()
        kind = "other"
        src = None if kv else parse_source(doc)
        tm = TITLE_RE.match(title)
        if src:
            kind = "source_record"
            c.sources.append(src)
        elif ib_type == "Olympic event" or (not kv and tm and tm.group("event")):
            ev = parse_event(doc, kv, prose)
            if ev:
                kind = "olympic_event"
                c.events.append(ev)
        elif ib_type == "film":
            kind = "film"
            c.films.append(parse_film(doc, kv))
        elif ib_type == "officeholder":
            kind = "officeholder"
            holder = kv.get("name", "")
            if not holder or ":" in holder or "/" in holder:
                holder = title
            c.terms.extend(parse_offices(doc, kv, clean_person(holder)))
            c.persons[doc["doc_id"]] = kv
        elif ib_type in ("person", "writer", "scientist"):
            kind = "person"
            c.persons[doc["doc_id"]] = kv
        c.documents.append(Document(
            doc_id=doc["doc_id"], title=title, kind=kind, infobox_type=ib_type,
            synthetic=bool(doc.get("synthetic")), approx_tokens=int(doc.get("approx_tokens") or 0),
            text=text, infobox=kv, lead=lead_paragraph(prose if kv else text),
        ))
        c.chunks.extend(make_chunks(doc["doc_id"], title, ib_type, kv, prose))
    c.documents.sort(key=lambda d: d.doc_id)
    return c
