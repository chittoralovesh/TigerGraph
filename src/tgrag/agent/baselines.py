"""Comparison pipelines (same LLM, same graph, same output format as the agent).

    rag       retrieve: BM25 passages (text_search on TigerGraph)  ->  one LLM answer call
    graphrag  retrieve: the same passages + a fixed graph expansion (passage -> event it is
              about -> event record with medals, results and every linked source record)
              ->  one LLM answer call

Neither pipeline plans, chooses tools, asks for more evidence, or applies the agent's
code-level checks; citations are only filtered to retrieved doc_ids and not_in_corpus
answers carry null, so the output stays in the submission format.
"""

from __future__ import annotations

import json
import time

from ..graph.client import TigerGraphClient, TigerGraphError
from .llm import compact, make_llm
from .tools import ToolContext, run_tool

K_PASSAGES = 8
MAX_EVENTS = 3
STATUSES = ("answered", "partial", "not_in_corpus")

BASELINE_SYSTEM = """You answer a question using ONLY the retrieved context below (retrieved from a TigerGraph graph of a fixed corpus). Never use outside knowledge; the corpus wins over the real world. The corpus includes fictional LA 2028 documents, which are valid evidence.
Status: "answered" if the context establishes the answer; "partial" if only part is supported; "not_in_corpus" (answer null) if it is not established.
"answer" is a JSON value shaped to the question (a short string, a list of objects, or an object). Cite the doc_ids that support it.
Output JSON only: {"status":"answered|partial|not_in_corpus","answer":...,"explanation":"one or two sentences","citations":["doc_id",...]}"""


class Baseline:
    def __init__(self, mode: str, client: TigerGraphClient | None = None, llm=None):
        assert mode in ("rag", "graphrag"), mode
        self.mode = mode
        self.client = client or TigerGraphClient()
        self.llm = llm or make_llm()

    def answer(self, question: str, qid: str = "") -> dict:
        t0 = time.perf_counter()
        trace: list[dict] = []
        self.client.context = {"qid": qid}
        tool = [""]

        def add(step: dict) -> None:
            trace.append({"step": len(trace) + 1, **step})

        def on_tg(rec: dict) -> None:
            add({"tool": tool[0], "tigergraph": True, "query": rec["query"], "params": rec["params"],
                 "rows": rec["rows"], "ms": rec["ms"], "ts_start": rec["ts_start"], "call_id": rec["call_id"]})

        ctx = ToolContext(self.client, on_tg)
        blocks = []

        # ---- retrieve: BM25 passages (both pipelines)
        tool[0] = "retrieve_passages"
        res = run_tool(ctx, "search_text", {"query": question, "k": K_PASSAGES})
        passages = res.get("passages", [])
        blocks.append("### passages\n" + compact(res, 9000))

        # ---- graphrag: fixed expansion passage -> event -> evidence bundle
        if self.mode == "graphrag" and passages:
            tool[0] = "graph_expand"
            pdocs = sorted({p["doc_id"] for p in passages})
            events = list(dict.fromkeys(p["doc_id"] for p in passages))   # passages that are event articles
            try:
                for blk in ctx.q("source_events", {"source_ids": pdocs}):
                    events += [v["v_id"] for v in blk.get("events", [])]
            except TigerGraphError:
                pass
            ev = run_tool(ctx, "event_sources", {"event_doc_ids": list(dict.fromkeys(events))[:MAX_EVENTS * 3]})
            ev["events"] = ev.get("events", [])[:MAX_EVENTS]
            if ev["events"]:
                blocks.append("### graph neighbourhood (events, results, linked source records)\n" + compact(ev, 24000))

        # ---- one answer call
        rep = self.llm.complete(BASELINE_SYSTEM, f"Question: {question}\n\nContext:\n" + "\n\n".join(blocks),
                                max_output_tokens=1800)
        add({"tool": "llm_answer", "tigergraph": False, "input_tokens": rep.input_tokens,
             "output_tokens": rep.output_tokens, "ms": rep.ms, "model": rep.model, "retries": rep.retries})
        try:
            final = rep.json()
        except Exception:  # noqa: BLE001
            final = {"status": "not_in_corpus", "answer": None, "explanation": "unparseable", "citations": []}
        status = final.get("status") if final.get("status") in STATUSES else "partial"
        cites = [c for c in dict.fromkeys(str(c).strip() for c in final.get("citations") or []) if c in ctx.seen_docs]
        return {
            "qid": qid, "status": status, "answer": None if status == "not_in_corpus" else final.get("answer"),
            "explanation": final.get("explanation") or "", "citations": cites,
            "input_tokens": rep.input_tokens, "output_tokens": rep.output_tokens,
            "latency_ms": int(round((time.perf_counter() - t0) * 1000)), "trace": trace,
        }
