"""Agent tools: thin, schema-checked wrappers over the installed GSQL queries.

Each tool turns the planner's loosely worded arguments into exact query
parameters (normalised with the same functions used at build time), runs one or
more installed queries through the instrumented client, and returns a compact
JSON result for the LLM plus the doc_ids it surfaced. No tool knows about any
particular question.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable

from ..graph.client import TigerGraphClient
from ..ingest.normalize import event_core, fold, name_key, split_gender, tokens, unit_fold

GENERIC_CORE = {"individual", "team", "final", "event", "events", "competition", "race", "s"}


def _pat(text: str) -> str:
    toks = fold(text).split()
    return "%" + "%".join(toks) + "%" if toks else ""


def _unesc(s: str) -> str:
    return (s or "").replace("\\n", "\n")


def _season(v: str | None) -> str:
    v = (v or "").strip().lower()
    return "Summer" if v.startswith("s") else ("Winter" if v.startswith("w") else "")


def _year(v) -> int:
    try:
        return int(str(v)[:4]) if v not in (None, "", 0) else 0
    except ValueError:
        return 0


def _vertices(block: list, key: str) -> list[dict]:
    """Vertex rows of a PRINT block, with projected keys ("E.title", "S.@x") reduced to "title"/"@x"."""
    for b in block:
        if key in b:
            rows = []
            for v in b[key]:
                if isinstance(v, dict) and "attributes" in v:
                    v = {**v, "attributes": {k.split(".")[-1]: x for k, x in v["attributes"].items()}}
                rows.append(v)
            return rows
    return []


def _val(block: list, key: str):
    for b in block:
        if key in b:
            return b[key]
    return None


def _trim(s: str, n: int) -> str:
    s = _unesc(s)
    return s if len(s) <= n else s[:n] + " ...[truncated]"


class ToolContext:
    """Runs installed queries for one question and remembers every doc_id seen."""

    def __init__(self, client: TigerGraphClient, on_tg: Callable[[dict], None]):
        self.client = client
        self.on_tg = on_tg
        self.seen_docs: set[str] = set()

    def q(self, name: str, params: dict) -> list:
        res, rec = self.client.run(name, params)
        self.on_tg(rec)
        return res

    def saw(self, *ids: str) -> None:
        for i in ids:
            if i:
                self.seen_docs.add(i)


# ------------------------------------------------------------------ Olympic tools
def _event_filter(args: dict) -> dict:
    gender, core = event_core(args.get("event") or "", args.get("sport") or "")
    g = args.get("gender") or ("" if gender == "open" else gender)
    if g:
        g = split_gender(g + " x")[0]
        g = "" if g == "open" else g
    return {
        "sport_pat": _pat(args.get("sport") or ""),
        "yr": _year(args.get("year")),
        "season": _season(args.get("season")),
        "gender": g,
        "core": core,
    }


def _medals(js: str) -> list:
    try:
        return [{"medal": m["medal"], "athletes": m["athletes"], "noc": m["noc"]} for m in json.loads(_unesc(js))]
    except (ValueError, KeyError, TypeError):
        return []


def tool_olympic_events(ctx: ToolContext, args: dict) -> dict:
    f = _event_filter(args)
    base = {"sport_pat": f["sport_pat"], "yr": f["yr"], "season": f["season"], "gender": f["gender"],
            "noc": (args.get("noc") or "").upper()[:3], "medal": (args.get("medal") or "").lower(), "lim": 500}
    match = "all events matching the filters"
    rows: list = []
    core = f["core"]
    if core:
        rows = _vertices(ctx.q("find_events", {**base, "core_exact": core, "core_pat": ""}), "events")
        if rows:
            match = "exact event name"
        else:
            rows = _vertices(ctx.q("find_events", {**base, "core_exact": "", "core_pat": "%" + "%".join(core.split()) + "%"}), "events")
            match = "event name contains all requested words"
        if not rows and (f["sport_pat"] or f["yr"]):
            # Closest event names: scan the sport/Games once, keep the cores sharing most words.
            pool = _vertices(ctx.q("find_events", {**base, "core_exact": "", "core_pat": ""}), "events")
            want = set(core.split()) - GENERIC_CORE
            best, scored = 0.0, []
            for v in pool:
                have = set(v["attributes"]["core"].split())
                inter = want & have
                if not inter or any(t not in have for t in want if any(ch.isdigit() for ch in t)):
                    continue  # numbers (distances, weights) must match exactly
                sc = len(inter) / len(want | have)
                scored.append((sc, v))
                best = max(best, sc)
            rows = [v for sc, v in scored if sc == best]
            if rows:
                match = f"closest event name(s) by shared words (similarity {best:.2f}); check they are the event asked about"
    else:
        rows = _vertices(ctx.q("find_events", {**base, "core_exact": "", "core_pat": ""}), "events")
    out = []
    for v in rows:
        a = v["attributes"]
        ctx.saw(v["v_id"])
        out.append({
            "doc_id": v["v_id"], "year": a["year"], "season": a["season"], "sport": a["sport"],
            "event": a["event_name"], "venue": _unesc(a["venue"]), "date": _unesc(a["date_raw"]),
            "competitors": a["competitors"] if a["competitors"] >= 0 else None,
            "nations": a["nations"] if a["nations"] >= 0 else None,
            "win_value": _unesc(a["win_value"]) or None, "medals": _medals(a["medals_json"]),
        })
    out.sort(key=lambda r: (r["year"], r["sport"], r["event"]))
    res: dict[str, Any] = {"match": match, "n_events": len(out)}
    if len(out) > 60:  # keep large scans compact
        for r in out:
            r.pop("date", None)
            r.pop("venue", None)
            r.pop("win_value", None)
    if len(out) > 1:
        for fld in ("nations", "competitors"):
            vals = [(r[fld], r["year"], r["event"]) for r in out if r[fld] is not None]
            if vals:
                hi, lo = max(v[0] for v in vals), min(v[0] for v in vals)
                res[f"{fld}_max"] = {"value": hi, "at": [f"{y} {e}" for v, y, e in vals if v == hi]}
                res[f"{fld}_min"] = {"value": lo, "at": [f"{y} {e}" for v, y, e in vals if v == lo]}
        res["years_present"] = sorted({r["year"] for r in out})
    res["events"] = out
    return res


def tool_medal_count(ctx: ToolContext, args: dict) -> dict:
    f = _event_filter(args)
    core_pat = "%" + "%".join(f["core"].split()) + "%" if f["core"] else ""
    res = ctx.q("medal_table", {"sport_pat": f["sport_pat"], "yr": f["yr"], "season": f["season"],
                                "gender": f["gender"], "core_pat": core_pat})
    gold, silver, bronze = (_val(res, k) or {} for k in ("gold", "silver", "bronze"))
    detail = _val(res, "detail") or {}
    nocs = set(gold) | set(silver) | set(bronze)
    table = [{"noc": n, "gold": gold.get(n, 0), "silver": silver.get(n, 0), "bronze": bronze.get(n, 0),
              "total": gold.get(n, 0) + silver.get(n, 0) + bronze.get(n, 0)} for n in nocs]
    table.sort(key=lambda r: (-r["gold"], -r["silver"], -r["bronze"], r["noc"]))
    medal = (args.get("medal") or "").lower()
    focus = [r["noc"] for r in table[:3]]
    if medal in ("gold", "silver", "bronze"):
        # every NOC that won this medal (bounded), so lists of winners are complete and citable
        winners = [r["noc"] for r in table if r[medal] > 0]
        focus = winners if len(winners) <= 25 else winners[:5]
    details = {}
    for n in focus:
        items = sorted(detail.get(n, []))
        if medal in ("gold", "silver", "bronze"):
            items = [i for i in items if i.startswith(medal)]
        rows = []
        for i in items:
            parts = [p.strip() for p in i.split("|")]
            ctx.saw(parts[-1])
            rows.append({"medal": parts[0], "event": parts[1], "athletes": parts[2], "doc_id": parts[-1]})
        details[n] = rows
    n_with = {m: sum(1 for r in table if r[m] > 0) for m in ("gold", "silver", "bronze")}
    return {"n_events_scanned": _val(res, "n_events"), "nations_with_medal": n_with,
            "table": table[:40], "medals_of_leaders": details}


def tool_repeat_winners(ctx: ToolContext, args: dict) -> dict:
    f = _event_filter(args)
    medal = (args.get("medal") or "gold").lower()
    medal = "" if medal in ("any", "all", "medal") else medal
    res = ctx.q("repeat_winners", {
        "sport_pat": f["sport_pat"], "season": f["season"], "gender": f["gender"], "medal": medal,
        "min_wins": int(args.get("min_wins") or 2), "individual_only": bool(args.get("individual_only", True))})
    out = []
    for v in _vertices(res, "athletes"):
        a = v["attributes"]
        for fam in sorted(a["A.@keep"] if "A.@keep" in a else a.get("@keep", [])):
            years = sorted((a.get("A.@fam_years") or a.get("@fam_years"))[fam])
            docs = sorted((a.get("A.@fam_docs") or a.get("@fam_docs"))[fam])
            names = sorted((a.get("A.@fam_names") or a.get("@fam_names"))[fam])
            nocs = sorted((a.get("A.@fam_nocs") or a.get("@fam_nocs"))[fam])
            ctx.saw(*docs)
            out.append({"athlete": a.get("name") or a.get("A.name"), "sport": fam.split("|")[0],
                        "event": names[0] if names else fam, "noc": nocs, "years": years, "doc_ids": docs})
    out.sort(key=lambda r: (r["athlete"], r["event"]))
    return {"medal": medal or "any", "n": len(out), "repeat_winners": out}


def tool_athlete_record(ctx: ToolContext, args: dict) -> dict:
    name = args.get("name") or ""
    res = ctx.q("athlete_medals", {"name_pat": _pat(name_key(name))})
    athletes = [v["attributes"].get("name") or v["attributes"].get("A.name") for v in _vertices(res, "athletes")]
    medals = _val(res, "medals") or []
    results = _val(res, "results") or []
    for m in medals + results:
        ctx.saw(m["doc_id"])
    medals = sorted(({"athlete": m["athlete"], "year": m["yr"], "season": m["season"], "sport": m["sport"],
                      "event": m["event_name"], "medal": m["medal"], "noc": m["noc"], "team_event": m["team"],
                      "doc_id": m["doc_id"]} for m in medals),
                    key=lambda r: (r["athlete"], r["year"], r["event"], r["medal"]))
    results = sorted(({"athlete": r["athlete"], "year": r["yr"], "event": r["event_name"], "rank": r["rank_raw"],
                       "status": r["status"], "mark": r["mark"], "noc": r["noc"], "doc_id": r["doc_id"]}
                      for r in results), key=lambda r: (r["athlete"], r["year"], r["event"]))
    # individual and team/relay medals are returned apart: an athlete's own record vs. a medal shared by a team
    return {"matched_athletes": sorted(set(athletes))[:20],
            "individual_medals": [m for m in medals if not m["team_event"]],
            "team_medals": [m for m in medals if m["team_event"]],
            "final_standings": results}


def tool_event_sources(ctx: ToolContext, args: dict) -> dict:
    ids = [i for i in (args.get("event_doc_ids") or []) if i][:6]
    res = ctx.q("event_evidence", {"event_ids": ids})
    focus = sorted(set(tokens(args.get("focus") or "")))
    passages = []
    if focus and ids:
        # long real articles are truncated below; pull the passages that match the question
        passages = _passages(ctx.q("text_search", {"terms": focus, "k": 4, "within": ids}), ctx, 1100)
    events = []
    for v in _vertices(res, "events"):
        a = v["attributes"]
        ctx.saw(v["v_id"])
        events.append({"doc_id": v["v_id"], "title": a["title"], "venue": _unesc(a["venue"]),
                       "date": _unesc(a["date_raw"]), "competitors": a["competitors"], "nations": a["nations"],
                       "medals": _medals(a["medals_json"])})
    docs = []
    for v in _vertices(res, "documents"):
        a = v["attributes"]
        limit = 3500 if a["synthetic"] else 1800
        docs.append({"doc_id": v["v_id"], "text": _trim(re.sub(r"^\s*\[Synthetic document:[^\]]*\]\s*", "",
                                                                  _unesc(a["body"])), limit)})
    sources = []
    for v in _vertices(res, "sources"):
        a = v["attributes"]
        ctx.saw(v["v_id"])
        sources.append({
            "doc_id": v["v_id"], "title": a["title"], "source": a["source"], "published": a["published_raw"],
            "published_utc": a["published_utc"], "authority_tier": a["authority_rank"],
            "authority_label": a["authority_label"], "text": _unesc(a["body"]),
            "linked_to": sorted(a.get("Sall.@linked_events") or a.get("@linked_events") or []),
            "refers_to": sorted(a.get("Sall.@refers") or a.get("@refers") or []),
        })
    sources.sort(key=lambda s: (s["published_utc"], s["doc_id"]))
    results = sorted((_val(res, "results") or []),
                     key=lambda r: (r["doc_id"], r["place"] if r["place"] > 0 else 999, r["athlete"]))
    if args.get("compact") and not sources:
        # automatic check found no source records: keep only the question-relevant passages
        return {"events": events, "passages_matching_focus": passages[:3], "source_records": "none linked"}
    return {
        "events": events, "event_articles": docs, "passages_matching_focus": passages,
        "final_standings": [{"doc_id": r["doc_id"], "rank": r["rank_raw"], "athlete": r["athlete"], "noc": r["noc"],
                             "mark": r["mark"]} for r in results][:40],
        "source_records_chronological": sources,
        "authority_scale": "4=signed/certified official decision, 3=official operational record, "
                           "2=provisional/derivative/interested party, 1=unverified secondary (blog, fan, aggregator)",
    }


def tool_games_list(ctx: ToolContext, args: dict) -> dict:
    res = ctx.q("list_games", {})
    out = []
    for v in _vertices(res, "games"):
        a = v["attributes"]
        out.append({"games": v["v_id"], "year": a["year"], "season": a["season"],
                    "event_articles": a.get("All.@n_events") or a.get("@n_events"),
                    "next_games": sorted(a.get("All.@next") or a.get("@next") or [])})
    out.sort(key=lambda r: (r["season"], r["year"]))
    return {"games_in_corpus": out}


# ------------------------------------------------------------------ films / politics
_ROLE = {"director": "DIRECTED", "directed": "DIRECTED", "actor": "ACTED_IN", "actress": "ACTED_IN",
         "star": "ACTED_IN", "starring": "ACTED_IN", "cast": "ACTED_IN", "producer": "PRODUCED",
         "produced": "PRODUCED", "writer": "WROTE", "screenwriter": "WROTE", "wrote": "WROTE"}


def tool_film_lookup(ctx: ToolContext, args: dict) -> dict:
    role = _ROLE.get((args.get("role") or "").lower().strip(), "")
    res = ctx.q("film_search", {
        "title_pat": _pat(args.get("title") or ""), "person_pat": _pat(name_key(args.get("person") or "")),
        "role": role, "year_from": _year(args.get("year_from")), "year_to": _year(args.get("year_to")), "lim": 300})
    out = []
    for v in _vertices(res, "films"):
        a = {k.split(".")[-1]: val for k, val in v["attributes"].items()}
        ctx.saw(v["v_id"])
        out.append({
            "doc_id": v["v_id"], "title": a["title"], "year": a["year"],
            "directors": sorted(a.get("@directors", [])), "starring": sorted(a.get("@stars", []))[:8],
            "gross": _unesc(a["gross_raw"]) or None, "budget": _unesc(a["budget_raw"]) or None,
            "gross_value": a["gross"] if a["gross"] >= 0 else None, "gross_currency": a["gross_cur"] or None,
            "budget_value": a["budget"] if a["budget"] >= 0 else None, "budget_currency": a["budget_cur"] or None,
            "runtime": _unesc(a["runtime"]) or None, "country": _unesc(a["country"]) or None,
            "matched_via": sorted(a.get("@matched_role", [])),
        })
    out.sort(key=lambda r: (r["year"], r["title"]))
    if len(out) > 40:
        for r in out:
            for k in ("starring", "runtime", "country", "budget", "gross"):
                r.pop(k, None)
    return {"n_films": len(out), "films": out,
            "note": "Only films with their own article in the corpus are listed."}


def tool_officeholder(ctx: ToolContext, args: dict) -> dict:
    res = ctx.q("office_chain", {"name_pat": _pat(name_key(args.get("name") or "")),
                                 "hops": max(1, min(int(args.get("hops") or 2), 4))})
    people = [{"name": v["attributes"].get("name") or v["attributes"].get("Start.name"),
               "doc_id": v["attributes"].get("doc_id") or v["attributes"].get("Start.doc_id")}
              for v in _vertices(res, "matched_people")]
    terms = []
    for v in _vertices(res, "terms"):
        a = {k.split(".")[-1]: val for k, val in v["attributes"].items()}
        ctx.saw(a["doc_id"])
        terms.append({"holder": a["holder"], "office": _unesc(a["office"]) or "(office not named in infobox)",
                      "order": _unesc(a["ord"]) or None, "term_start": _unesc(a["term_start"]),
                      "term_end": _unesc(a["term_end"]), "predecessors": sorted(a.get("@preds", [])),
                      "successors": sorted(a.get("@succs", [])), "infobox_slot": a["slot"], "doc_id": a["doc_id"]})
    terms.sort(key=lambda t: (t["holder"], t["infobox_slot"]))
    return {"matched_people": people, "office_terms": terms,
            "note": "Each officeholder article lists offices in infobox slots; predecessor/successor apply to that slot's office only."}


# ------------------------------------------------------------------ text tools
def _passages(res: list, ctx: ToolContext, max_chars: int) -> list:
    out = []
    for v in _vertices(res, "passages"):
        a = {k.split(".")[-1]: val for k, val in v["attributes"].items()}
        ctx.saw(a["doc_id"])
        out.append({"doc_id": a["doc_id"], "title": a.get("@title", ""), "passage": _trim(a["passage"], max_chars),
                    "score": round(a.get("@score", 0.0), 2)})
    out.sort(key=lambda r: (-r["score"], r["doc_id"]))
    return out


def tool_search_text(ctx: ToolContext, args: dict) -> dict:
    terms = sorted(set(tokens(args.get("query") or "")))
    if not terms:
        return {"passages": [], "note": "empty query"}
    k = max(1, min(int(args.get("k") or 6), 10))
    within = [d for d in (args.get("doc_ids") or []) if d]
    res = ctx.q("text_search", {"terms": terms, "k": k, "within": within})
    return {"query_terms": terms, "passages": _passages(res, ctx, 900)}


def tool_read_documents(ctx: ToolContext, args: dict) -> dict:
    ids = [d for d in (args.get("doc_ids") or []) if d][:4]
    focus = args.get("focus") or ""
    if focus:
        res = ctx.q("text_search", {"terms": sorted(set(tokens(focus))), "k": 4 * len(ids) or 4, "within": ids})
        return {"passages": _passages(res, ctx, 1200)}
    res = ctx.q("get_documents", {"doc_ids": ids})
    out = []
    for v in _vertices(res, "documents"):
        a = {k.split(".")[-1]: val for k, val in v["attributes"].items()}
        ctx.saw(v["v_id"])
        out.append({"doc_id": v["v_id"], "title": a["title"], "kind": a["kind"],
                    "text": _trim(a["body"], 4000 if a["synthetic"] else 2500)})
    return {"documents": out}


def tool_lookup(ctx: ToolContext, args: dict) -> dict:
    res = ctx.q("lookup_entities", {"pat": _pat(args.get("text") or ""), "lim": 15})
    out = {}
    for key in ("documents", "athletes", "people", "event_families"):
        rows = []
        for v in _vertices(res, key):
            a = {k.split(".")[-1]: val for k, val in v["attributes"].items()}
            rows.append({"id": v["v_id"], **a})
        out[key] = sorted(rows, key=lambda r: r["id"])
    return out


TOOLS: dict[str, dict] = {
    "olympic_events": {
        "fn": tool_olympic_events,
        "args": "sport?, year?, season?(Summer|Winter), event?(e.g. \"women's 800 metres\"), noc?(3-letter, events where it won), medal?(gold|silver|bronze, with noc)",
        "desc": "All Olympic event articles matching filters, with year, venue, competitors, nations and medallists. Use for lookups, complete lists, year-by-year trends (omit year), and which edition had most/fewest.",
    },
    "medal_count": {
        "fn": tool_medal_count,
        "args": "sport?, year?, season?, event?(narrow to an event), medal?(gold|silver|bronze)",
        "desc": "Exact medal table by nation (NOC) over the matching events, with per-medal detail for the leaders.",
    },
    "repeat_winners": {
        "fn": tool_repeat_winners,
        "args": "sport?, season?, gender?, medal?(gold default|any), min_wins?(2), individual_only?(true)",
        "desc": "Athletes who won the same event (same sport, gender, event name) at >= min_wins different Games.",
    },
    "athlete_record": {
        "fn": tool_athlete_record,
        "args": "name",
        "desc": "Every Olympic medal recorded for an athlete, split into individual_medals and team_medals (team/relay events), plus final-standings rows where present.",
    },
    "event_sources": {
        "fn": tool_event_sources,
        "args": "event_doc_ids (list, from olympic_events), focus?(keywords from the question)",
        "desc": "Evidence bundle for events: the event article text, final standings, and every linked source record (scoreboards, jury decisions, schedules, blogs...) with source, publication time and authority tier. Always use for questions about disputed, changed, provisional, original-vs-actual or unverified facts.",
    },
    "games_list": {
        "fn": tool_games_list,
        "args": "",
        "desc": "Olympic Games editions present in the corpus, with event-article counts and the next edition.",
    },
    "film_lookup": {
        "fn": tool_film_lookup,
        "args": "title?, person?, role?(director|actor|producer|writer), year_from?, year_to?",
        "desc": "Films with their own article: year, directors, cast, gross and budget (raw text plus parsed value and currency).",
    },
    "officeholder": {
        "fn": tool_officeholder,
        "args": "name, hops?(1-4, default 2)",
        "desc": "Offices held by a person and, hop by hop, their predecessors/successors and those people's offices.",
    },
    "search_text": {
        "fn": tool_search_text,
        "args": "query (keywords), k?(<=10), doc_ids?(restrict)",
        "desc": "Ranked passage search over the full text of all articles and records. Use for 'why' questions, facts mentioned only inside other articles, and anything not in structured fields.",
    },
    "read_documents": {
        "fn": tool_read_documents,
        "args": "doc_ids (<=4), focus?(keywords to pull the relevant passages)",
        "desc": "Read article text by doc_id (with focus: the best-matching passages only).",
    },
    "lookup": {
        "fn": tool_lookup,
        "args": "text",
        "desc": "Find documents, athletes, people or event names whose name contains the given words.",
    },
}


def run_tool(ctx: ToolContext, name: str, args: dict) -> dict:
    spec = TOOLS.get(name)
    if not spec:
        return {"error": f"unknown tool {name}"}
    if not isinstance(args, dict):
        args = {}
    return spec["fn"](ctx, args)


def catalog() -> str:
    return "\n".join(f"- {n}({s['args']}): {s['desc']}" for n, s in TOOLS.items())
