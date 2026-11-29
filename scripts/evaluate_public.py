"""Score answers against the public key, fact by fact (deterministic, no LLM).

    python scripts/evaluate_public.py answers_public.jsonl hackathon-resources-round2/questions_public.jsonl

Method (also written into metrics.json):
  * Gold facts = every leaf value of the gold answer (strings, numbers; JSON
    keys ignored), plus the gold status.
  * not_in_corpus questions: 1 if the predicted status is not_in_corpus, else 0.
  * Other questions: score = fraction of gold facts found in the predicted
    answer (accent/case-insensitive substring for strings, exact token for
    numbers); 0 if the predicted status is not_in_corpus; a wrong
    answered/partial status costs 25%.
  * Precision guard: predicted list items not matching any gold fact are
    reported (extra_items) and cost 1/len(gold) each, floor 0.
  * Citation recall/precision vs gold_doc_ids are reported separately.
"""

from __future__ import annotations

import json
import re
import sys
import unicodedata
from pathlib import Path

METHOD = ("Deterministic fact-level match against questions_public.jsonl: each leaf value of the gold answer is a "
          "fact; score = fraction of gold facts present in our answer (accent/case-insensitive, numbers exact), "
          "minus 1/len(gold) per extra list item, x0.75 for answered/partial status mismatch; not_in_corpus "
          "questions score 1 only if we answered not_in_corpus. accuracy_pct = mean score x 100.")


def norm(s) -> str:
    s = unicodedata.normalize("NFKD", str(s))
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    s = s.replace("–", "-").replace("−", "-").replace("'s", "")
    return re.sub(r"[^a-z0-9.+ -]", " ", re.sub(r"\s+", " ", s)).strip()


def leaves(x) -> list:
    if x is None:
        return []
    if isinstance(x, dict):
        return [v for val in x.values() for v in leaves(val)]
    if isinstance(x, list):
        return [v for val in x for v in leaves(val)]
    return [x]


def fact_found(f, hay: str, nums: set) -> bool:
    if isinstance(f, bool):
        return True
    if isinstance(f, (int, float)):
        return str(f) in nums or (float(f).is_integer() and str(int(f)) in nums)
    n = norm(f)
    if not n:
        return True
    if n in hay:
        return True
    toks = [t for t in n.split() if len(t) > 2]
    return bool(toks) and all(t in hay for t in toks)


def score_one(gold: dict, pred: dict) -> dict:
    gs, ps = gold["status"], pred.get("status")
    if gs == "not_in_corpus":
        return {"score": 1.0 if ps == "not_in_corpus" else 0.0, "facts": 0, "found": 0, "extra": 0}
    if ps == "not_in_corpus":
        return {"score": 0.0, "facts": 0, "found": 0, "extra": 0}
    ans = pred.get("answer")
    hay = norm(json.dumps(ans, ensure_ascii=False) if not isinstance(ans, str) else ans)
    nums = set(re.findall(r"\d+(?:\.\d+)?", hay))
    facts = [f for f in leaves(gold["answer"]) if not isinstance(f, bool)]
    if isinstance(gold["answer"], str):  # sentence answers: key content words
        facts = [w for w in norm(gold["answer"]).split() if len(w) > 3 and w not in
                 {"that", "with", "were", "from", "this", "because", "which", "their", "after", "only", "they"}]
    found = sum(fact_found(f, hay, nums) for f in facts)
    s = found / len(facts) if facts else 1.0
    extra = 0
    if isinstance(gold["answer"], list) and isinstance(ans, list):
        gh = norm(json.dumps(gold["answer"], ensure_ascii=False))
        for item in ans:
            first = next(iter(leaves(item)), None)
            if first is not None and not isinstance(first, (int, float)) and norm(first) not in gh:
                extra += 1
        s = max(0.0, s - extra / max(1, len(gold["answer"])))
    if gs != ps:
        s *= 0.75
    return {"score": round(s, 3), "facts": len(facts), "found": found, "extra": extra}


def score_file(pred_path: Path, key_path: Path) -> dict:
    gold = {q["qid"]: q for q in map(json.loads, key_path.read_text(encoding="utf-8").splitlines()) if q}
    preds = {p["qid"]: p for p in map(json.loads, pred_path.read_text(encoding="utf-8").splitlines()) if p}
    rows = []
    for qid, g in gold.items():
        p = preds.get(qid, {"status": "missing", "answer": None, "citations": []})
        r = score_one(g, p)
        gd, pc = set(g.get("gold_doc_ids") or []), set(p.get("citations") or [])
        r.update(qid=qid, gold_status=g["status"], status=p.get("status"),
                 cite_recall=round(len(gd & pc) / len(gd), 2) if gd else None,
                 cite_precision=round(len(gd & pc) / len(pc), 2) if pc and gd else None)
        rows.append(r)
    acc = round(100 * sum(r["score"] for r in rows) / len(rows), 1)
    status_acc = round(100 * sum(r["gold_status"] == r["status"] for r in rows) / len(rows), 1)
    cr = [r["cite_recall"] for r in rows if r["cite_recall"] is not None]
    cp = [r["cite_precision"] for r in rows if r["cite_precision"] is not None]
    return {"accuracy_pct": acc, "status_accuracy_pct": status_acc,
            "citation_recall_avg": round(sum(cr) / len(cr), 3) if cr else None,
            "citation_precision_avg": round(sum(cp) / len(cp), 3) if cp else None,
            "method": METHOD, "rows": rows}


if __name__ == "__main__":
    res = score_file(Path(sys.argv[1]), Path(sys.argv[2]))
    for r in res["rows"]:
        flag = "" if r["score"] >= 0.999 else "  <--"
        print(f"{r['qid']}  {r['score']:.2f}  {r['gold_status']:>13s}/{str(r['status']):13s} facts {r['found']}/{r['facts']}"
              f" extra {r['extra']} cite R={r['cite_recall']} P={r['cite_precision']}{flag}")
    print({k: v for k, v in res.items() if k not in ("rows", "method")})
