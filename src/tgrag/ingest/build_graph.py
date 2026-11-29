"""Turn parsed records into vertex/edge CSV files for TigerGraph loading jobs.

The output is fully deterministic: rows are sorted, so two builds of the same
corpus produce byte-identical files (and therefore identical graph counts).
"""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from .normalize import fold, name_key, sport_key, tokens, unit_fold
from .parse import Corpus, OlympicEvent, SourceRecord, parse_corpus

# vertex/edge file name -> header (loading jobs map columns by position)
VERTEX_FILES = {
    "Document": ["doc_id", "title", "title_norm", "kind", "infobox_type", "synthetic", "approx_tokens", "lead", "infobox_json", "body"],
    "Games": ["games_id", "year", "season"],
    "Sport": ["sport_id", "name"],
    "EventFamily": ["family_id", "sport", "season", "gender", "core"],
    "OlympicEvent": ["doc_id", "title", "sport", "sport_key", "year", "season", "event_name", "gender", "core",
                     "venue", "date_raw", "competitors", "nations", "win_value", "prev_year", "next_year",
                     "synthetic", "family", "medals_json"],
    "MedalAward": ["award_id", "medal", "noc", "team", "athletes", "year", "event_name"],
    "NOC": ["code"],
    "Athlete": ["akey", "name"],
    "Venue": ["vkey", "name"],
    "Film": ["doc_id", "title", "title_norm", "year", "gross", "gross_cur", "gross_raw", "budget", "budget_cur",
             "budget_raw", "runtime", "country", "language", "studio", "based_on", "starring_raw", "credits_norm"],
    "Person": ["pkey", "name", "doc_id"],
    "OfficeTerm": ["term_id", "doc_id", "holder", "office", "office_norm", "ord", "term_start", "term_end",
                   "start_year", "end_year", "slot"],
    "SourceRecord": ["doc_id", "title", "source", "published_raw", "published_utc", "authority_rank",
                     "authority_label", "body"],
    "Chunk": ["chunk_id", "doc_id", "ordinal", "passage", "clen"],
    "Term": ["term", "df"],
}
EDGE_FILES = {
    "EVENT_DOC": ["from", "to"],
    "FILM_DOC": ["from", "to"],
    "SOURCE_DOC": ["from", "to"],
    "TERM_DOC": ["from", "to"],
    "PERSON_DOC": ["from", "to"],
    "IN_GAMES": ["from", "to"],
    "OF_SPORT": ["from", "to"],
    "IN_FAMILY": ["from", "to"],
    "AT_VENUE": ["from", "to"],
    "NEXT_GAMES": ["from", "to"],
    "HAS_AWARD": ["from", "to"],
    "AWARDED_TO": ["from", "to"],
    "AWARD_NOC": ["from", "to"],
    "RESULT": ["from", "to", "place", "rank_raw", "noc", "mark", "status"],
    "DIRECTED": ["from", "to"],
    "ACTED_IN": ["from", "to"],
    "PRODUCED": ["from", "to"],
    "WROTE": ["from", "to"],
    "HELD_OFFICE": ["from", "to"],
    "PRECEDED_BY": ["from", "to"],
    "SUCCEEDED_BY": ["from", "to"],
    "ABOUT_EVENT": ["from", "to", "score", "basis"],
    "REFERS_TO": ["from", "to", "via"],
    "HAS_CHUNK": ["from", "to"],
    "HAS_TERM": ["from", "to", "tf"],
}


def _b(x: bool) -> str:
    return "true" if x else "false"


def _clean(s) -> str:
    """CSV-safe single-line text (loading jobs use a tab separator and no quoting)."""
    if s is None:
        return ""
    return str(s).replace("\t", " ").replace("\r", " ").replace("\n", "\\n")


# ------------------------------------------------------------------ source -> event linking
def link_sources(sources: list[SourceRecord], events: list[OlympicEvent]) -> list[tuple[str, str, float, str]]:
    """Link each provenance record to the event(s) it talks about.

    Scored on generic signals only: athlete names from the event's medal list
    and results table, the event's distinctive name tokens, its sport, gender
    and venue. Every record links to its best-scoring event(s).
    """
    by_year: dict[int, list[OlympicEvent]] = defaultdict(list)
    for e in events:
        by_year[e.year].append(e)
    links = []
    for s in sources:
        text = f"{s.title} {s.body}"
        tset = set(unit_fold(text).split())
        tfold = " " + fold(text) + " "
        pub_year = int(s.published_utc[:4]) if s.published_utc else 0
        years = {int(y) for y in re.findall(r"\b(?:19|20)\d\d\b", text)} | {pub_year, pub_year - 1}
        text_gender = ""
        if "women" in tset:
            text_gender = "women"
        elif "men" in tset:
            text_gender = "men"
        elif "mixed" in tset:
            text_gender = "mixed"
        scored = []
        for y in sorted(years):
            for e in by_year.get(y, []):
                score, basis = 0.0, []
                names = {a for m in e.medals for a in m.athletes} | {r.athlete for r in e.results if r.athlete}
                full = [n for n in names if len(name_key(n)) > 4 and f" {name_key(n)} " in tfold]
                if full:
                    score += 3
                    basis.append("athlete:" + ",".join(sorted(full)[:3]))
                else:
                    sur = [n for n in names if len(name_key(n).split()[-1]) >= 5
                           and f" {name_key(n).split()[-1]} " in tfold]
                    if sur:
                        score += 1.5
                        basis.append("surname:" + ",".join(sorted(sur)[:3]))
                core = [t for t in e.core.split() if t not in {"individual", "team"}] or e.core.split()
                if core and all(t in tset for t in core):
                    score += 2
                    basis.append("event")
                sk = sport_key(e.sport).split()
                if sk and all(t in tset for t in sk):
                    score += 1.5
                    basis.append("sport")
                if e.venue:
                    vt = [t for t in unit_fold(e.venue).split() if len(t) > 3]
                    if vt and sum(t in tset for t in vt) >= max(1, len(vt) - 1):
                        score += 1
                        basis.append("venue")
                if text_gender:
                    if e.gender == text_gender:
                        score += 1
                    elif e.gender in ("men", "women", "mixed"):
                        score -= 3
                if score > 0:
                    scored.append((score, e.doc_id, ";".join(basis)))
        if not scored:
            continue
        best = max(sc for sc, _, _ in scored)
        if best < 3:
            continue
        for sc, did, basis in sorted(scored, key=lambda x: (-x[0], x[1])):
            if sc >= best - 0.5:
                links.append((s.doc_id, did, sc, basis))
    return links


def link_references(sources: list[SourceRecord]) -> list[tuple[str, str, str]]:
    """A record that cites a version token (e.g. "v0.7") refers to the record titled with it."""
    titled: dict[str, list[str]] = defaultdict(list)
    for s in sources:
        for v in re.findall(r"\bv\d+(?:\.\d+)+\b", s.title.lower()):
            titled[v].append(s.doc_id)
    out = []
    for s in sources:
        for v in s.version_refs:
            for tgt in titled.get(v, []):
                if tgt != s.doc_id:
                    out.append((s.doc_id, tgt, v))
    return sorted(set(out))


# ------------------------------------------------------------------ build
def build_rows(c: Corpus) -> tuple[dict[str, list[list]], dict]:
    V: dict[str, list[list]] = {k: [] for k in VERTEX_FILES}
    E: dict[str, list[list]] = {k: [] for k in EDGE_FILES}
    persons: dict[str, list] = {}

    def person(name: str, doc_id: str = "") -> str:
        k = name_key(name)
        if not k:
            return ""
        if k not in persons:
            persons[k] = [k, name, doc_id]
        elif doc_id and not persons[k][2]:
            persons[k][2] = doc_id
        return k

    title_to_doc = {name_key(d.title): d.doc_id for d in c.documents}
    for d in c.documents:
        V["Document"].append([d.doc_id, d.title, fold(d.title), d.kind, d.infobox_type, _b(d.synthetic),
                              d.approx_tokens, _clean(d.lead), _clean(json.dumps(d.infobox, ensure_ascii=False)),
                              _clean(d.text)])

    # ---- Olympics
    games, sports, fams, athletes, venues = {}, {}, {}, {}, {}
    nocs_all: set[str] = set()
    for e in c.events:
        gid = e.games
        games[gid] = [gid, e.year, e.season]
        sk = sport_key(e.sport)
        sports[sk] = [sk, e.sport]
        fams[e.family] = [e.family, e.sport, e.season, e.gender, e.core]
        medals_json = json.dumps([{"medal": m.medal, "athletes": m.athletes, "noc": m.noc} for m in e.medals],
                                 ensure_ascii=False)
        V["OlympicEvent"].append([e.doc_id, e.title, e.sport, sk, e.year, e.season, e.event_name, e.gender, e.core,
                                  _clean(e.venue), _clean(e.date), e.competitors, e.nations, _clean(e.win_value),
                                  e.prev_year, e.next_year, _b(e.synthetic), e.family, _clean(medals_json)])
        E["EVENT_DOC"].append([e.doc_id, e.doc_id])
        E["IN_GAMES"].append([e.doc_id, gid])
        E["OF_SPORT"].append([e.doc_id, sk])
        E["IN_FAMILY"].append([e.doc_id, e.family])
        for vname in [v.strip() for v in re.split(r";|\n", e.venue) if v.strip()]:
            vk = fold(vname)
            venues[vk] = [vk, vname]
            E["AT_VENUE"].append([e.doc_id, vk])
        for i, m in enumerate(e.medals):
            aid = f"{e.doc_id}#{i}"
            V["MedalAward"].append([aid, m.medal, m.noc, _b(len(m.athletes) > 1), _clean("; ".join(m.athletes)),
                                    e.year, e.event_name])
            E["HAS_AWARD"].append([e.doc_id, aid])
            if m.noc:
                nocs_all.add(m.noc)
                E["AWARD_NOC"].append([aid, m.noc])
            for a in m.athletes:
                ak = name_key(a)
                if ak:
                    athletes.setdefault(ak, [ak, a])
                    E["AWARDED_TO"].append([aid, ak])
        for r in e.results:
            ak = name_key(r.athlete)
            if not ak:
                continue
            athletes.setdefault(ak, [ak, r.athlete])
            E["RESULT"].append([e.doc_id, ak, r.rank, r.rank_raw, r.noc, _clean(r.mark), r.status])
    V["Games"] = sorted(games.values())
    by_season = defaultdict(list)
    for gid, y, s in V["Games"]:
        by_season[s].append((y, gid))
    for s, lst in by_season.items():
        lst.sort()
        for (_, a), (_, b) in zip(lst, lst[1:]):
            E["NEXT_GAMES"].append([a, b])
    V["Sport"] = sorted(sports.values())
    V["EventFamily"] = sorted(fams.values())
    V["Athlete"] = sorted(athletes.values())
    V["Venue"] = sorted(venues.values())
    V["NOC"] = sorted([n] for n in nocs_all)

    # ---- films
    for f in c.films:
        V["Film"].append([f.doc_id, f.title, fold(f.title), f.year, f.gross, f.gross_cur, _clean(f.gross_raw),
                          f.budget, f.budget_cur, _clean(f.budget_raw), _clean(f.runtime), _clean(f.country),
                          _clean(f.language), _clean(f.studio), _clean(f.based_on), _clean(f.starring_raw),
                          fold(" | ".join(f.directors + f.starring + f.producers + f.writers + [f.starring_raw]))])
        E["FILM_DOC"].append([f.doc_id, f.doc_id])
        for etype, names in (("DIRECTED", f.directors), ("ACTED_IN", f.starring),
                             ("PRODUCED", f.producers), ("WROTE", f.writers)):
            for n in names:
                pk = person(n, title_to_doc.get(name_key(n), ""))
                if pk:
                    E[etype].append([pk, f.doc_id])

    # ---- officeholders
    for t in c.terms:
        hk = person(t.holder, t.doc_id)
        V["OfficeTerm"].append([t.term_id, t.doc_id, t.holder, _clean(t.office), fold(t.office), _clean(t.order),
                                _clean(t.term_start), _clean(t.term_end), t.start_year, t.end_year, t.slot])
        E["HELD_OFFICE"].append([hk, t.term_id])
        E["TERM_DOC"].append([t.term_id, t.doc_id])
        for p in t.predecessors:
            pk = person(p, title_to_doc.get(name_key(p), ""))
            if pk:
                E["PRECEDED_BY"].append([t.term_id, pk])
        for p in t.successors:
            pk = person(p, title_to_doc.get(name_key(p), ""))
            if pk:
                E["SUCCEEDED_BY"].append([t.term_id, pk])
    for doc_id, kv in c.persons.items():
        d = next((x for x in c.documents if x.doc_id == doc_id), None)
        if d:
            person(re.sub(r"\s*\([^)]*\)$", "", d.title), doc_id)
    V["Person"] = sorted(persons.values())
    for pk, _, did in V["Person"]:
        if did:
            E["PERSON_DOC"].append([pk, did])

    # ---- provenance records
    for s in c.sources:
        V["SourceRecord"].append([s.doc_id, s.title, s.source, s.published_raw, s.published_utc, s.authority_rank,
                                  s.authority_label, _clean(s.body)])
        E["SOURCE_DOC"].append([s.doc_id, s.doc_id])
    links = link_sources(c.sources, c.events)
    for a, b, sc, basis in links:
        E["ABOUT_EVENT"].append([a, b, round(sc, 2), basis])
    for a, b, via in link_references(c.sources):
        E["REFERS_TO"].append([a, b, via])

    # ---- passage index
    df: Counter = Counter()
    for ch in c.chunks:
        V["Chunk"].append([ch.chunk_id, ch.doc_id, ch.ordinal, _clean(ch.text), ch.length])
        E["HAS_CHUNK"].append([ch.doc_id, ch.chunk_id])
        for t, n in sorted(ch.terms.items()):
            df[t] += 1
            E["HAS_TERM"].append([ch.chunk_id, t, n])
    V["Term"] = sorted([t, n] for t, n in df.items())

    for k in V:
        V[k].sort(key=lambda r: str(r[0]))
    for k in E:
        E[k] = sorted({tuple(map(str, r)) for r in E[k]})
    stats = {
        "n_chunks": len(c.chunks),
        "avg_chunk_len": round(sum(ch.length for ch in c.chunks) / max(1, len(c.chunks)), 3),
        "source_links": [{"source": a, "event": b, "score": sc, "basis": basis} for a, b, sc, basis in links],
    }
    return {**V, **E}, stats


def write_csvs(path_corpus: str, out_dir: Path) -> dict:
    c = parse_corpus(path_corpus)
    rows, stats = build_rows(c)
    out_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, data in rows.items():
        with open(out_dir / f"{name}.tsv", "w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh, delimiter="\t", quoting=csv.QUOTE_NONE, escapechar=None, quotechar="\x01",
                           lineterminator="\n")
            for r in data:
                w.writerow([_clean(x) for x in r])
        counts[name] = len(data)
    (out_dir / "build_stats.json").write_text(json.dumps({"rows": counts, **stats}, indent=1, ensure_ascii=False),
                                              encoding="utf-8")
    return {"rows": counts, **stats}


if __name__ == "__main__":
    import sys
    res = write_csvs(sys.argv[1], Path(sys.argv[2] if len(sys.argv) > 2 else "artifacts/build"))
    print(json.dumps(res["rows"], indent=1))
    print("avg_chunk_len", res["avg_chunk_len"])
