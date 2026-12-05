# Agentic GraphRAG on TigerGraph — Round 2

An agent that answers questions over the Round 2 corpus (3,530 documents) by planning its own
steps, running **installed GSQL queries on TigerGraph at answer time**, weighing sources that
disagree, and saying honestly when the corpus cannot answer. Every answer carries citations and
a live trace whose TigerGraph steps match a timestamped query log line by line.

```
./build.sh corpus.jsonl                                   # TigerGraph up, schema, load, install queries, graph counts
./run.sh questions_public.jsonl answers_public.jsonl      # answer a question file
./run.sh questions_hidden.jsonl answers_hidden.jsonl
./ask.sh "Who was the officially confirmed bronze medallist in the LA 2028 men's 100 metres?"   # live demo
```

## Architecture

```mermaid
flowchart LR
  subgraph Build["./build.sh (deterministic, no LLM)"]
    C[corpus.jsonl] --> P[parse.py<br/>infoboxes, results tables,<br/>office slots, source records]
    P --> B[build_graph.py<br/>normalise keys, link sources<br/>to events, passage index]
    B --> T[(TigerGraph<br/>15 vertex / 26 edge types)]
    Q[gsql/queries.gsql<br/>11 installed queries] --> T
  end
  subgraph Ask["./run.sh / ./ask.sh"]
    U[question] --> PL[plan<br/>LLM picks 1-4 tools]
    PL --> TL[tools.py<br/>normalise args]
    TL -->|GET /query/...| T
    T --> TL
    TL --> EC[evidence_check (code)<br/>auto-fetch source records of<br/>events in play]
    EC -->|GET /query/...| T
    EC --> AN[llm_answer<br/>epistemic rules;<br/>may request more calls]
    AN -->|more_calls ≤2 rounds| TL
    AN --> V[verify (code)<br/>citations ⊆ retrieved,<br/>null for not_in_corpus,<br/>exact token sums]
    V --> O[answer + citations + trace]
    TL -.-> L[(logs/tigergraph_query_log.jsonl)]
  end
```

### 1. How documents become graph data (`src/tgrag/ingest/`)

Parsing is rule-based and deterministic, so two builds give identical graphs.

| Source in a document | Becomes |
|---|---|
| `[Infobox Olympic event]` + title `<Sport> at the <year> <season> Olympics – <event>` | `OlympicEvent` (sport, year, season, gender, normalised event core, venue, date, competitors, nations, win value) linked to `Games`, `Sport`, `EventFamily`, `Venue` |
| `gold/silver/bronze(2)` + `*NOC` fields | one `MedalAward` per podium slot → `Athlete`(s) and `NOC`. Concatenated team names (`Kim Je-deokKim Woo-jin…`) are split at lower→upper seams (Unicode-aware, Mc/Mac/De-safe) |
| "Results table" section | `RESULT` edges with rank, mark, `DSQ`/`DNS` status |
| `film` infobox | `Film` (year, gross/budget parsed to value + currency) with `DIRECTED`/`ACTED_IN`/`PRODUCED`/`WROTE` edges to `Person` |
| `officeholder` infobox | one `OfficeTerm` per numbered slot (`office2`, `term_start2`, `predecessor2` …) with `PRECEDED_BY`/`SUCCEEDED_BY` edges — so a predecessor is always tied to the right office |
| LA 2028 source records (`Source:` / `Published:`) | `SourceRecord` with publication time normalised to UTC and an **authority tier** from the self-described channel (4 signed/certified decision, 3 official operational record, 2 provisional/derivative/interested party, 1 unverified blog/fan/aggregator). `ABOUT_EVENT` edges link each record to the event(s) it discusses (scored on athlete names, event words, sport, gender, venue); `REFERS_TO` links a record that cites a version (e.g. "allocation v0.7") to the record with that version |
| every document | ~110-word `Chunk`s with `HAS_TERM` edges (term frequency) to `Term` vertices (document frequency) — a BM25 passage index that lives inside TigerGraph |

Event names are normalised into a key shared by build and query time
(`"Men's 50-metre freestyle"` and `"Men's 50 metre freestyle"` → `men | 50 m freestyle`), which is
what makes year-by-year trends and repeat winners exact.

Graph counts after loading the corpus: see [`artifacts/graph_counts.json`](artifacts/graph_counts.json).

### 2. The agent's tools (`src/tgrag/agent/tools.py` → `gsql/queries.gsql`)

| Tool | Installed query | Purpose |
|---|---|---|
| `olympic_events` | `find_events` | filtered event scan (sport, year, season, gender, event, NOC, medal); complete lists, trends with max/min, which editions exist |
| `medal_count` | `medal_table` | server-side medal table by NOC over the matching events |
| `repeat_winners` | `repeat_winners` | Athlete ← MedalAward ← Event traversal grouped by event family: same event won at ≥ N Games |
| `athlete_record` | `athlete_medals` | an athlete's medals (individual and team/relay medals returned separately) and final-standing rows across all event documents |
| `event_sources` | `event_evidence` | evidence bundle: event article, results, and every linked/referenced source record with authority and time |
| `games_list` | `list_games` | editions in the corpus and the next edition (resolves "the Games after 2024") |
| `film_lookup` | `film_search` | filmography filters by person/role/year with gross and budget |
| `officeholder` | `office_chain` | multi-hop predecessor/successor traversal over office terms |
| `search_text` | `text_search` | BM25 passage ranking computed in GSQL over `Term`/`Chunk` |
| `read_documents` | `get_documents` / `text_search` | read text of given doc_ids, or only their best passages |
| `lookup` | `lookup_entities` | find documents, athletes, people, event names by words |
| *(automatic)* | `source_events` | evidence check: source record → the event(s) it is about (`ABOUT_EVENT` hop) |

### 3. How the agent decides what to do next (`src/tgrag/agent/agent.py`)

1. **plan** (LLM): from the tool catalogue plus corpus metadata (sports, Games editions read from the build), choose 1–4 calls. A call can take `FROM_PREVIOUS` doc_ids (e.g. find the event, then pull its evidence bundle).
2. **tools** (TigerGraph): each installed-query call is logged and becomes a `tigergraph: true` trace step.
3. **evidence_check** (code, TigerGraph): for the events in play (a narrow event lookup, or events linked to any source record that text search surfaced) the agent pulls the evidence bundle with every linked source record, even if the plan did not ask for it — conflicting or provisional records are never missed.
4. **llm_answer** (LLM): answers from tool results only, under the conflict rules below, or asks for up to 3 more calls (at most 2 extra rounds).
5. **absence check** (code): an answer of `not_in_corpus` is only accepted after a full-text search has been run; otherwise the search runs and the answer step repeats.
6. **verify** (code): citations must be doc_ids actually returned by TigerGraph in this run; an answer whose only content is that the fact is not recorded/confirmed becomes `not_in_corpus`, and a bare "Yes."/"No." gets its stated reason appended (the trace step records either rule); `not_in_corpus` forces `answer: null`; token totals are the exact sum of the LLM steps.

**Conflict and honesty rules** (in the answer prompt, stated generally):
authority tier first; then distinguish event time, effective time and publication time — a later
publication that repeats earlier provisional or draft data never supersedes an earlier official
decision; "as of" questions use only evidence effective by then; keep populations apart
(registered vs started, provisional display vs final result, nationality at the event vs later).
`answered` when the corpus establishes the answer (including "No, X does not prove/supersede Y");
`partial` when only part is supported (missing editions, only unverified rival claims);
`not_in_corpus` with `null` when the core fact is not established. Missing evidence is never
reported as evidence of absence.

**Robustness** (code): if TigerGraph cannot be reached, the question is never answered without the
graph — the runner waits until TigerGraph responds again and answers the question from scratch.
When the LLM provider's daily token limit is reached, the runner switches to the next configured
key (`GROQ_API_KEY_2`, `_3`; same pinned model) or pauses between questions; that waiting is outside
each question's measured latency. `RESUME=1 ./run.sh …` keeps already-finished answers.

No question-specific logic exists anywhere: no regexes on question wording, no question ids,
no hard-coded answers (`scripts/validate_submission.py` checks the code for question ids).

## Setup

Requirements: Docker, Python 3.11, a Gemini API key (put it in `.env` as `HACKATHON_GEMINI_API_KEY`; never commit it).

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.lock      # Linux/macOS: .venv/bin/pip
cp .env.example .env                                # add HACKATHON_GEMINI_API_KEY
./build.sh hackathon-resources-round2/corpus.jsonl  # ~15 min first time (query install ~7 min)
```

- TigerGraph: `tigergraph/community:4.2.5` pinned in `docker-compose.yml` (GraphStudio on http://localhost:14240).
- LLM: `gemini-3.1-pro-preview` (Gemini API), temperature 0, fixed seed, thinking budget 2,048 tokens per call; pinned, with no fallback to another model. Thinking tokens are counted as output tokens. Cost in metrics.json uses the list price ($2.00 / $12.00 per 1M input / output tokens). Groq (`LLM_PROVIDER=groq`, e.g. `qwen/qwen3.8-27b`) works through the same interface — see `.env.example`.
- Evidence budget: the answer step sees up to 40,000 characters of tool results (15,000 per tool result); configurable with `EVIDENCE_CHARS` / `RESULT_CHARS`.
- Dependencies: `requirements.lock` (exact versions of every package).

## Results (`metrics.json`)

| | public (50) | hidden (50) |
|---|---|---|
| accuracy (deterministic fact-level match vs. public gold) | **90.0 %** | — (no gold) |
| accuracy graded by meaning (LLM judge, `scripts/judge_public.py`) | **98.0 %** | — |
| status accuracy (answered / partial / not_in_corpus) | 100 % | — |
| citation recall / precision | 0.931 / 0.965 | — |
| `not_in_corpus` answers | 4 | 6 |
| tokens per question (input + output, incl. thinking) | 5,798 | 6,544 |
| latency p50 / p95 | 10.2 s / 17.6 s | 11.8 s / 18.7 s |
| LLM calls / TigerGraph queries per question | 2.1 / 2.1 | 2.2 / 2.5 |
| answers with ≥ 1 TigerGraph step | 50 / 50 | 50 / 50 |
| LLM cost (list price) | $1.03 | $1.27 |

The deterministic score counts exact gold facts (so a correct answer worded differently can lose
points); the LLM judge grades each answer against the gold by meaning (1 / 0.5 / 0). A TigerGraph
query takes about 50 ms at the median; nearly all latency is LLM time.

## Three pipelines compared (`baselines/comparison.json`)

All three use the same LLM (`gemini-3.1-pro-preview`, same settings), the same TigerGraph graph,
the same 50 public questions and the same scorers. The baselines are selected with `PIPELINE`:

```
PIPELINE=rag      ./run.sh questions_public.jsonl baselines/answers_public_rag.jsonl
PIPELINE=graphrag ./run.sh questions_public.jsonl baselines/answers_public_graphrag.jsonl
python scripts/compare_pipelines.py
```

- **RAG**: BM25 passage retrieval (`text_search`, top 8 passages) → one LLM answer call.
- **GraphRAG**: the same passages plus a fixed graph expansion (passage → the event it is about
  via `source_events` → `event_evidence` with medals, results and every linked source record) → one LLM answer call.
- **Agentic GraphRAG**: the agent described above (plans its own tool calls, evidence check, extra rounds, code verify).

| | RAG | GraphRAG | Agentic GraphRAG |
|---|---|---|---|
| accuracy (deterministic fact match) | 41.8 % | 46.0 % | **90.0 %** |
| accuracy graded by meaning (LLM judge) | 51.0 % | 56.0 % | **98.0 %** |
| status accuracy | 70 % | 80 % | **100 %** |
| citation recall / precision | 0.536 / 0.862 | 0.612 / 0.888 | 0.931 / 0.965 |
| tokens per query | 1,995 | 5,290 | 5,798 |
| latency avg (p50) | 4.9 s (4.5 s) | 5.6 s (5.2 s) | 11.3 s (10.2 s) |
| LLM calls / TigerGraph queries per query | 1 / 1 | 1 / 3 | 2.1 / 2.1 |

Text retrieval alone misses complete lists, counts and cross-Games trends; adding the graph
neighbourhood brings in the source records needed for disputes; the agent's targeted structured
queries and conflict rules are what close the gap.

## Outputs and audit

| Item | Where |
|---|---|
| answers | `answers_public.jsonl`, `answers_hidden.jsonl` |
| metrics | `metrics.json` — `python scripts/compute_metrics.py answers_public.jsonl answers_hidden.jsonl hackathon-resources-round2/questions_public.jsonl metrics.json` |
| TigerGraph query log | `logs/tigergraph_query_log.jsonl` (one line per installed-query call: `call_id`, run, qid, UTC start/end, query, params, rows, ms); TigerGraph server logs via `scripts/export_tg_logs.sh` |
| graph counts | `artifacts/graph_counts.json` |
| git tag | `scripts/tag_submission.sh` |
| self-audit | `python scripts/validate_submission.py` (keys, token sums, latency, every TigerGraph step matched in the log, citations exist, metrics recompute, no question ids in code) |
| public scoring | `python scripts/evaluate_public.py answers_public.jsonl hackathon-resources-round2/questions_public.jsonl` (exact facts); `python scripts/judge_public.py answers_public.jsonl hackathon-resources-round2/questions_public.jsonl` (LLM judge, by meaning) |
| tests | `python tests/test_ingest.py` |
