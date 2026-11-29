"""Build-time administration: schema, loading jobs, query install, graph counts.

    python -m tgrag.graph.admin build <corpus.jsonl>

Idempotent: the graph is dropped and recreated on every build, so a re-run
always ends in the same state.
"""

from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path

import requests

from .. import config
from ..ingest.build_graph import EDGE_FILES, VERTEX_FILES, write_csvs

GSQL_DIR = config.ROOT / "gsql"
PART_BYTES = 24 << 20  # split large files so each POST stays small


def gsql(cmd: str, timeout: int = 1800) -> str:
    """Run a GSQL command through the GSQL server's REST endpoint (TigerGraph 4.x)."""
    url = f"{config.TG_HOST}:{config.TG_GS_PORT}/gsql/v1/statements"
    r = requests.post(url, data=cmd.encode("utf-8"), auth=(config.TG_USERNAME, config.TG_PASSWORD),
                      headers={"Content-Type": "text/plain"}, timeout=timeout)
    out = r.text
    if not r.ok:
        raise RuntimeError(f"GSQL HTTP {r.status_code}: {out[:800]}")
    return out


def wait_for_tigergraph(max_s: int = 600) -> None:
    t0 = time.time()
    while time.time() - t0 < max_s:
        try:
            out = gsql("LS", timeout=30)
            if "Graphs" in out or "Vertex Types" in out or "Global" in out:
                return
        except Exception:  # noqa: BLE001
            pass
        time.sleep(5)
    raise RuntimeError("TigerGraph did not become ready")


def create_schema() -> None:
    g = config.TG_GRAPH
    print(gsql(f"DROP GRAPH {g}")[-200:])
    print(gsql(f"CREATE GRAPH {g}()")[-200:])
    body = (GSQL_DIR / "schema.gsql").read_text(encoding="utf-8")
    body = "\n".join(l for l in body.splitlines() if not l.strip().startswith("//"))
    job = f"USE GRAPH {g}\nCREATE SCHEMA_CHANGE JOB build_schema FOR GRAPH {g} {{\n{body}\n}}\nRUN SCHEMA_CHANGE JOB build_schema\nDROP JOB build_schema"
    out = gsql(job)
    print(out[-600:])
    if "fail" in out.lower() and "successfully" not in out.lower():
        raise RuntimeError("schema change failed")


def create_loading_jobs() -> None:
    g = config.TG_GRAPH
    stmts = [f"USE GRAPH {g}"]
    for name, cols in {**VERTEX_FILES, **EDGE_FILES}.items():
        kind = "VERTEX" if name in VERTEX_FILES else "EDGE"
        vals = ", ".join(f"${i}" for i in range(len(cols)))
        stmts.append(
            f"CREATE LOADING JOB load_{name} FOR GRAPH {g} {{\n"
            f"  DEFINE FILENAME f;\n"
            f"  LOAD f TO {kind} {name} VALUES ({vals}) USING SEPARATOR=\"\\t\", HEADER=\"false\", EOL=\"\\n\";\n}}"
        )
    out = gsql("\n".join(stmts))
    if "error" in out.lower() and "created" not in out.lower():
        print(out[-1500:])
        raise RuntimeError("loading job creation failed")


def _post_file_part(name: str, data: bytes) -> dict:
    g = config.TG_GRAPH
    url = f"{config.TG_HOST}:{config.TG_RESTPP_PORT}/ddl/{g}"
    params = {"tag": f"load_{name}", "filename": "f", "sep": "\t", "eol": "\n"}
    for attempt in range(5):
        r = requests.post(url, params=params, data=data, timeout=900)
        if r.ok:
            return r.json()
        time.sleep(2 + attempt * 3)
    raise RuntimeError(f"load {name} failed: {r.status_code} {r.text[:400]}")


def load_files(build_dir: Path) -> dict:
    report = {}
    order = list(VERTEX_FILES) + list(EDGE_FILES)
    for name in order:
        path = build_dir / f"{name}.tsv"
        raw = path.read_bytes()
        lines = raw.split(b"\n")
        parts, cur, size = [], [], 0
        for ln in lines:
            if not ln:
                continue
            cur.append(ln)
            size += len(ln) + 1
            if size >= PART_BYTES:
                parts.append(b"\n".join(cur) + b"\n")
                cur, size = [], 0
        if cur:
            parts.append(b"\n".join(cur) + b"\n")
        ok = bad = 0
        t0 = time.time()
        for part in parts:
            res = _post_file_part(name, part)
            for r in res.get("results", []):
                fl = r.get("statistics", {}).get("parsingStatistics", {}).get("fileLevel", {})
                ok += int(fl.get("validLine", 0) or 0)
                bad += sum(int(v or 0) for k, v in fl.items() if k != "validLine" and isinstance(v, (int, float)))
        report[name] = {"lines": len([l for l in lines if l]), "valid": ok, "rejected": bad,
                        "seconds": round(time.time() - t0, 1)}
        print(f"  {name:14s} {report[name]}", flush=True)
    return report


def install_queries() -> None:
    g = config.TG_GRAPH
    q = (GSQL_DIR / "queries.gsql").read_text(encoding="utf-8")
    out = gsql(f"USE GRAPH {g}\n{q}")
    print(out[-1500:])
    if "Successfully created queries" not in out or re.search(r"(?i)semantic check fail|syntax error|failed to create", out):
        raise RuntimeError("query creation failed")
    out = gsql(f"USE GRAPH {g}\nINSTALL QUERY ALL", timeout=3600)
    print(out[-800:])
    m = re.search(r"failed:\s*(\d+)", out)
    if not m or int(m.group(1)) != 0:
        raise RuntimeError("query install failed")


def graph_counts() -> dict:
    g = config.TG_GRAPH
    base = f"{config.TG_HOST}:{config.TG_RESTPP_PORT}"
    v = requests.post(f"{base}/builtins/{g}", json={"function": "stat_vertex_number", "type": "*"}, timeout=60).json()
    e = requests.post(f"{base}/builtins/{g}", json={"function": "stat_edge_number", "type": "*"}, timeout=60).json()
    vertices = {r["v_type"]: r["count"] for r in v.get("results", [])}
    edges = {r["e_type"]: r["count"] for r in e.get("results", [])}
    return {
        "graph": g,
        "vertices": dict(sorted(vertices.items())),
        "edges": dict(sorted(edges.items())),
        "total_vertices": sum(vertices.values()),
        "total_edges": sum(edges.values()),
    }


def clear_data() -> None:
    """Delete every vertex (and thereby every edge) of the graph, keeping schema and queries."""
    base = f"{config.TG_HOST}:{config.TG_RESTPP_PORT}"
    for vtype in VERTEX_FILES:
        r = requests.delete(f"{base}/graph/{config.TG_GRAPH}/delete_by_type/vertices/{vtype}", timeout=600)
        if not r.ok:
            raise RuntimeError(f"clear {vtype}: {r.text[:300]}")


def write_counts(report: dict | None = None, t0: float | None = None) -> dict:
    counts = graph_counts()
    if report is not None:
        counts["load_report"] = report
    if t0 is not None:
        counts["build_seconds"] = round(time.time() - t0, 1)
    config.ARTIFACTS.mkdir(exist_ok=True)
    (config.ARTIFACTS / "graph_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    return counts


def reload(corpus: str) -> None:
    t0 = time.time()
    write_csvs(corpus, config.BUILD_DIR)
    clear_data()
    report = load_files(config.BUILD_DIR)
    c = write_counts(report, t0)
    print(c["total_vertices"], c["total_edges"])


def build(corpus: str) -> None:
    t0 = time.time()
    print("[1/6] parsing corpus -> CSV", flush=True)
    stats = write_csvs(corpus, config.BUILD_DIR)
    print(json.dumps(stats["rows"]))
    print("[2/6] waiting for TigerGraph", flush=True)
    wait_for_tigergraph()
    print("[3/6] schema", flush=True)
    create_schema()
    print("[4/6] loading jobs + data", flush=True)
    create_loading_jobs()
    report = load_files(config.BUILD_DIR)
    print("[5/6] installing queries", flush=True)
    install_queries()
    print("[6/6] graph counts", flush=True)
    counts = graph_counts()
    counts["load_report"] = report
    counts["build_seconds"] = round(time.time() - t0, 1)
    config.ARTIFACTS.mkdir(exist_ok=True)
    (config.ARTIFACTS / "graph_counts.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    print(json.dumps({k: counts[k] for k in ("vertices", "edges", "total_vertices", "total_edges")}, indent=1))
    rejected = sum(r["rejected"] for r in report.values())
    print(f"done in {counts['build_seconds']}s; rejected lines: {rejected}")


def main(argv: list[str]) -> None:
    cmd = argv[1] if len(argv) > 1 else "build"
    if cmd == "build":
        build(argv[2])
    elif cmd == "schema":
        create_schema()
    elif cmd == "install":
        install_queries()
    elif cmd == "load":
        create_loading_jobs()
        load_files(config.BUILD_DIR)
    elif cmd == "reload":
        reload(argv[2])
    elif cmd == "counts":
        print(json.dumps(graph_counts(), indent=1))
    else:
        raise SystemExit(f"unknown command {cmd}")


if __name__ == "__main__":
    main(sys.argv)
