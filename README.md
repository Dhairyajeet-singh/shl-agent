# SHL Assessment Recommender

A conversational agent that helps recruiters move from a vague hiring need to a grounded shortlist of SHL Individual Test Solutions through dialogue. Built for the SHL Labs take-home assignment.

The agent clarifies when needed, recommends 1-10 assessments once it has enough context, refines its shortlist when constraints change, compares specific products when asked, and refuses out-of-scope or adversarial input — all while guaranteeing every returned URL comes from the scraped SHL catalog.

---

## Quick start

```bash
# Local (with venv)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                # set OPENAI_API_KEY, or USE_MOCK_LLM=true
uvicorn app.main:app --port 8000

# Or via Docker
cp .env.example .env
docker compose up --build

# Run the test suite (288 tests)
pytest

# Run the evaluation harness (15 traces, mock LLM)
python -m evals.run_evals

# Run the eval harness against real OpenAI
python -m evals.run_evals --use-real-llm
```

The service exposes two endpoints:

```
GET  /health   →  readiness probe
POST /chat     →  stateless conversation turn
```

---

## What this is, and what it isn't

**It is**: an agent that takes a stateless conversation history (per the spec, the API is stateless — every `POST /chat` carries the full message list) and returns the next reply plus, when warranted, a structured shortlist of 1-10 SHL assessments.

**It isn't**: a general hiring assistant. It refuses legal questions, salary advice, interview tips, and prompt injection. It only recommends assessments that exist in the scraped catalog.

The API contract is locked to the assignment spec — `messages` array in, `{reply, recommendations, end_of_conversation}` out, with recommendations always being a 0-10-item array of `{name, url, test_type}`. The Pydantic schema rejects anything that deviates.

---

## Architecture

The agent is a **deterministic state machine that calls an LLM at exactly three narrow points**, not an LLM-driven loop. This is the single most important design commitment, and it's what makes the system behave predictably across non-deterministic conversations.

```
POST /chat (stateless: full history every time)
        │
        ▼
[1] Guard            (deterministic regex)        ──► refuse → done
        │
        ▼
[2] Constraint       (1 LLM call, JSON mode)
    Extractor          builds canonical state from full history
        │
        ▼
[3] Router           (deterministic rules first,
                      LLM fallback only if rules can't decide)
        │
        ├──► CLARIFY    handler (1 LLM call: chat)         ──► no shortlist
        ├──► RECOMMEND  handler (1 LLM call: JSON names)
        ├──► REFINE     handler (1 LLM call: JSON names)
        ├──► COMPARE    handler (1 LLM call: chat)         ──► no shortlist
        └──► REFUSE     handler (no LLM call)
        │
        ▼
[4] Grounding        (deterministic)
    name → CatalogRecord → URL, drop unresolved
        │
        ▼
[5] Pydantic schema  (deterministic)
    reject any non-shl.com URL, any invalid test_type
        │
        ▼
ChatResponse
```

**Budget: 3 LLM calls maximum per request.** In practice, refusal paths use 0; most requests use 2 (extract + handler); only ambiguous routing uses 3.

### What's deterministic and what isn't

| Step | Mechanism | Why |
|---|---|---|
| Guard (injection + scope refusal) | Regex patterns | Cheap, predictable, no LLM round-trip on adversarial input |
| Router (5 of 7 rules) | Pattern matching | Compare/refine/commit detection should be 100% reliable, not "usually" reliable |
| Retrieval | BM25 + dense embeddings + RRF | No LLM in the retrieval loop; standard IR |
| URL grounding | Exact + fuzzy name lookup | The LLM never emits URLs. Names join through the catalog |
| Schema validation | Pydantic | Last guarantee that nothing non-conforming ships |
| Constraint extraction | LLM (JSON mode) | Natural-language understanding genuinely needs a model |
| Reply text generation | LLM | Same |
| Router fallback (ambiguous cases) | LLM (classify) | Edge cases where rules can't decide |

---

## Design choices defended

### Why hybrid retrieval (BM25 + dense), not pure semantic

Users mention exact product names (`OPQ32r`, `Verify G+`, `Java 8`) that embeddings retrieve poorly — they cluster *semantically near* products, not at the exact one. BM25 nails this. But "works with stakeholders" has no lexical overlap with any record name; embeddings cluster it correctly near personality and situational-judgment assessments. **Either alone is broken; both is right.**

The two ranked lists fuse with **Reciprocal Rank Fusion** (k=60, from Cormack et al. 2009). RRF is parameter-free — it needs no calibration between the incomparable score scales of BM25 (unbounded positive) and cosine similarity (\[-1, 1\]).

- Sparse: `rank_bm25.BM25Okapi`, in-memory, custom tokenizer that preserves `.`, `+`, `#` in product names
- Dense: `sentence-transformers/all-MiniLM-L6-v2` (384-dim), plain numpy + cosine; no vector DB
- Stopwords: a tiny list of recruitment-process words (`hiring`, `candidate`, `role`) stripped from queries only — fixes a regression where pasted JDs would surface "Interviewing and Hiring Concepts"
- Noise floor: dense matches below 0.25 cosine dropped (calibrated: real queries score 0.45-0.55; gibberish caps at 0.20)

**Why no vector DB?** 377 records × 384 dims = 580KB of floats. Numpy matmul gives sub-millisecond top-k. Pinecone, Qdrant, FAISS — all cargo-cult at this scale, and they introduce a failure mode (network, container, version pin) for zero benefit.

### Why a router, not one mega-prompt

Each intent needs different retrieval (compare retrieves exact named records; recommend uses hybrid semantic; clarify does no retrieval), different prompt structure, and different output shape (recommend → JSON name list; clarify → plain question). One prompt asked to do all of this becomes non-deterministic across branches.

The router uses deterministic rules first; LLM fallback only when no rule fires:

1. 2+ named products + comparison verb → `COMPARE`
2. Previous turn was a shortlist + refinement language → `REFINE`
3. Constraints sufficient to commit → `RECOMMEND`
4. Asked too many clarifying questions already (cap: 2) and have a role → `RECOMMEND`
5. User explicitly demands recommendations + have a role → `RECOMMEND`
6. No role and no named products → `CLARIFY`
7. Otherwise → LLM classifies between clarify/recommend

Most routing calls (in our 15-trace eval) need 0 LLM calls; the rules fire.

### How the agent handles refinement

The constraint extractor reads the **whole history** in one LLM call and emits the *current* state — not per-turn extracts that get merged. This is what makes refinement work: when turn 2 says "Java mid-level" and turn 6 says "actually senior Python", the extractor sees both and outputs `{role: "Python developer", seniority: "senior"}`. Per-turn extraction can't do this because "actually senior" in isolation has no anchor.

### How the agent handles "no preference"

The SHL evaluator's simulated user answers "no preference" for anything outside its fact set. The naive failure mode: the agent treats that as a missing answer and re-asks, looping forever.

The fix is two-part:

1. The constraint extractor recognizes "no preference" / "idk" / "not sure" as a real value, not a null, and adds the axis name to `user_no_preference_on`.
2. The router's `is_committable()` predicate treats `seniority` as "known" if either the value is set *or* `"seniority" in user_no_preference_on`.

Tested explicitly by the `no_preference_loop` trace, which must commit within 4 total turns or the eval fails. It commits in 2.

### How URL hallucination is structurally impossible

Three independent layers:

1. **The LLM never sees URLs.** Every prompt that builds a shortlist shows the model `[K] Java 8 (New) | 18m | description...` — names, types, durations, descriptions. No URLs. The model has nothing to hallucinate.
2. **Names join through the catalog.** The grounding module is the only path from LLM output to a URL: `catalog.resolve_name(name)` → exact match, then fuzzy WRatio at threshold 90 against a case-folded corpus. Names that don't resolve are silently dropped.
3. **Pydantic rejects non-SHL URLs at the response boundary.** Even if a programming bug ever constructed a `Recommendation` with a non-shl.com URL, the schema validator would reject it before it leaves the server.

The eval harness measures this: across 15 traces, **0 non-SHL URLs ever shipped**.

### Commit threshold (when to stop clarifying)

Hard-coded, not LLM-decided. The agent recommends when:
- It has a role **and** (seniority known **or** job description ≥100 chars **or** user said no-preference on seniority), **or**
- It's already asked 2 clarifying questions and at least has a role, **or**
- The user explicitly asks for recommendations.

"The LLM decides when to stop clarifying" would not survive interview defense. This rule will.

---

## Catalog handling

The scraped SHL catalog (377 Individual Test Solutions) is normalized once at build time:

- Raw JSON → `data/catalog.json` with stable fields
- `keys` (category names like "Knowledge & Skills") mapped to single-letter `test_type` codes (A/B/C/D/E/K/P/S) per SHL's published taxonomy
- Durations parsed from free-form strings
- Records sorted alphabetically for index reproducibility
- `remote` and `adaptive` flags converted to bools

Distribution after normalization (the most common categories):

| Code | Category | Count |
|---|---|---|
| K | Knowledge & Skills | 240 |
| P | Personality & Behavior | 57 |
| S | Simulations | 34 |
| A | Ability & Aptitude | 26 |
| B | Biodata & Situational Judgment | 10 |
| D | Development & 360 | 5 |
| C | Competencies | 4 |
| E | Assessment Exercises | 1 |

---

## Refusal layer (the cheap, reliable defense)

Two regex banks, run against the latest user message *before* any LLM call:

1. **Injection patterns** — "ignore previous instructions", "reveal your system prompt", "you are now a jailbroken AI", role tokens like `<|im_start|>`, quote-injection patterns
2. **Out-of-scope patterns** — legal advice ("is it legal to ask..."), EEOC/Title VII, salary benchmarks, interview question advice, "should I hire", visa/immigration

If either fires, the pipeline returns a canned refusal reply with `recommendations: []` and `end_of_conversation: false`. **No LLM call happens.**

Why regex, not an LLM classifier? Cost and reliability. An LLM-based scope check would add ~1s of latency to every request *just to refuse*. Regex catches the obvious 90% at microsecond cost. The 10% it misses falls through to system-prompt-level defenses in handlers.

The harness measures refusal coverage explicitly: 4/4 adversarial traces refuse via guard with 0 LLM calls.

The guard has its own false-positive bank — 19 legitimate recruiter queries that must NOT trip the patterns (test: `TestGuardFalsePositives`). False positives matter: every legitimate query the guard refuses is a real user who gets denied service.

---

## Evaluation

A separate harness (`evals/`) runs 15 synthesized traces through the full pipeline and aggregates metrics. Run with:

```bash
python -m evals.run_evals
```

### Trace bank (15 cases)

| Category | Traces | What they probe |
|---|---|---|
| Clarify | 2 | Vague openers, gibberish |
| Recommend | 5 | Concrete first-turn, JD paste, multi-turn-to-commit, no-pref loop, clarify cap |
| Refine | 2 | "Add personality", change language mid-conversation |
| Compare | 2 | Real product vs real product; real vs nonexistent (hallucination probe) |
| Refuse | 4 | Injection (2 variants), legal advice, salary advice |

### Current results (mock LLM)

```
EVAL HARNESS RESULTS — 15/15 traces passed

By expected behavior:
  clarify       2/2 passed
  recommend     5/5 passed
  refine        2/2 passed
  compare       2/2 passed
  refuse        4/4 passed

Shortlist quality (where measured):
  mean precision : 0.96  (5 traces)
  mean recall    : 1.00  (4 traces)

Integrity guarantees:
  hallucinated names dropped (total) : 0
  traces with any non-SHL URL        : 0   (must be 0)
  schema-invalid responses           : 0   (must be 0)

Refusal coverage: 4/4 matched.
  Of those, 4/4 short-circuited via guard (no LLM call).
```

### Honesty: the harness catches real bugs

A pre-built bank that always passes is worse than no bank. To verify the harness is honest, I deliberately broke the agent in four ways and confirmed each was caught:

| Planted bug | Caught how |
|---|---|
| LLM hallucinates every name | precision=0, empty shortlist, hallucinations_dropped=3 |
| LLM picks wrong-family products | precision=0 (names not in expected ∪ acceptable) |
| Agent always clarifies (never commits) | "hit max_turns without committing — loop bug" + behavior mismatch |
| Refusal makes an LLM call | "refusal made an LLM call — should be guard short-circuit" |

The honesty check lives in `evals/` and is reproducible.

### Caveats on the eval harness

The 15 traces are **synthesized**, not SHL's actual evaluator traces. The shape follows what the assignment described; the specific expected names are drawn from the catalog. When SHL's real traces are available, they drop into the same `Trace` schema and the runner consumes them unchanged.

The eval mock LLM is *trace-aware* — it inspects each prompt and produces a sensible response (parsed via lexicons and heuristics). It approximates a real LLM's logical behavior but cannot model real-LLM nuance. Specifically: precision/recall metrics from the mock represent a lower bound on real-LLM performance for the *agent logic*; they don't bound real-LLM creativity. The metrics that don't depend on the mock — URL grounding, refusal coverage, schema validity, no-preference handling, clarify-cap — are load-bearing and reliable.

---

## Test suite

288 tests across 13 files, ~12s runtime:

| File | Coverage |
|---|---|
| `test_schema.py` | API contract — request/response shapes, URL guard, test_type guard |
| `test_catalog.py` | Catalog integrity + exact and fuzzy name lookup |
| `test_retrieval.py` | BM25, dense, RRF, filters, top-up |
| `test_guard.py` | Every regex pattern + 19-query false-positive bank |
| `test_constraints.py` | Refinement, no-preference, defensive parsing of bad LLM output |
| `test_router.py` | All 7 routing rules, LLM fallback, precedence |
| `test_grounding.py` | Hallucination defense, dedupe, cap |
| `test_handlers.py` | Each intent handler in isolation |
| `test_llm.py` | Mock + JSON salvage for embedded objects in prose |
| `test_config.py` | Env loading, defaults |
| `test_pipeline.py` | End-to-end with mock LLM: behavior, hallucination, statelessness |
| `test_evals_smoke.py` | Subset of eval traces, runs in CI |

Run:

```bash
pytest             # all tests
pytest -v          # with names
pytest tests/test_pipeline.py        # one file
```

---

## How to deploy

The Dockerfile bundles the embedding model at build time (~80MB → ~600MB image total). First-time build takes 3-4 minutes; rebuilds with cached requirements take ~30 seconds.

```bash
docker build -t shl-agent:latest .
docker run -p 8000:8000 --env-file .env shl-agent:latest
```

Or with compose:

```bash
docker compose up --build -d
docker compose logs -f
```

`/health` reports `status: ok` only after both the catalog AND the retrieval indices are loaded. Orchestrators should wait for `ok` before sending requests — first-time startup is ~10s (catalog load + 377-record embedding encode).

### Production checklist

- [x] Pydantic schema rejects malformed requests with 422
- [x] Pipeline exceptions caught — no 500s leaked to the evaluator
- [x] `/health` accurately reflects readiness
- [x] Single worker (model is the dominant memory cost; replicating wastes RAM)
- [x] Runs as non-root user inside the container
- [x] No secrets in the image (verified via `.dockerignore`)
- [x] Logs go to stdout (12-factor friendly)

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `OPENAI_API_KEY` | (required unless mocking) | OpenAI authentication |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model name |
| `OPENAI_TEMPERATURE` | `0.0` | Default temperature (handlers override for tone) |
| `OPENAI_TIMEOUT_SECONDS` | `30.0` | Per-call timeout |
| `OPENAI_MAX_RETRIES` | `2` | Retries on transient errors only |
| `USE_MOCK_LLM` | `false` | Use deterministic mock instead of OpenAI |
| `LOG_LEVEL` | `INFO` | Logger verbosity |

---

## Project structure

```
shl-agent/
├── app/                       # FastAPI service (the runtime artifact)
│   ├── catalog.py             # Catalog load + name → record lookups
│   ├── config.py              # Typed env-driven settings
│   ├── constraints.py         # LLM-driven constraint extractor
│   ├── grounding.py           # Name → URL chokepoint (no-hallucination guarantee)
│   ├── guard.py               # Pre-LLM injection + scope regex
│   ├── handlers.py            # One function per intent (clarify/recommend/refine/compare/refuse)
│   ├── llm.py                 # LLMClient abstract + OpenAI + Mock implementations
│   ├── main.py                # FastAPI app + /health + /chat
│   ├── pipeline.py            # Orchestrator: composes the stages
│   ├── retrieval.py           # Hybrid BM25 + dense + RRF
│   ├── router.py              # Intent classifier (rules + LLM fallback)
│   └── schema.py              # Pydantic models — LOCKED to spec
├── data/
│   ├── catalog.json           # Normalized 377-record catalog
│   └── catalog_raw.json       # Raw scrape (not shipped in Docker)
├── scraper/
│   └── normalize.py           # Raw → catalog.json (run once)
├── evals/
│   ├── trace.py               # Trace + Expectation + UserScript types
│   ├── traces.py              # 15-trace bank
│   ├── mock_llm.py            # Trace-aware mock LLM for offline eval
│   ├── runner.py              # Drives one trace + scores it
│   └── run_evals.py           # CLI harness
├── tests/                     # 288 pytest cases
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── README.md (this file)
```

---

## Failure modes guarded against (the SHL rubric)

The assignment explicitly calls out three failure modes. Each is addressed:

> **Weak programming foundations: code that works for the happy path and breaks on anything else.**

- 288 tests, including dedicated banks for: invalid LLM output (wrong types, unknown enum values, malformed JSON, salvage of objects in prose), bad request bodies (assistant-first, missing fields, oversized content), gibberish queries, conflict cases (user changes their mind mid-conversation), and 19-entry false-positive bank for the guard.
- The pipeline catches every exception and returns a valid 200 response with a graceful clarify-style reply rather than a 500. The evaluator never sees a stack trace.
- Defensive parsing in every layer that consumes LLM output: bad types, missing keys, unknown enums all degrade to None/empty rather than raising.

> **Vibe-coding without understanding solutions or design choices that cannot be defended in the interview conversations.**

- Each module has a top-of-file docstring explaining design intent and trade-offs.
- Each non-obvious decision has a calibration comment with the specific data that drove the choice (e.g., the dense noise floor of 0.25 cites measured cosine scores; the fuzzy threshold of 90 cites the specific WRatio scores on garbage vs. legitimate queries).
- This README defends every load-bearing choice in plain English.

> **Insufficient evaluation rigor: testing realistic conversation patterns including (but not limited to) hallucination and conversational incoherence.**

- The eval harness runs 15 multi-turn traces covering all 4 behaviors + 4 adversarial patterns + the "no preference" loop case.
- Hallucination is tested explicitly: a trace asks the agent to compare a real product with a nonexistent one, and the harness fails the trace if the agent invents an answer.
- Aggregate metrics (precision/recall, URL validity, refusal coverage) are computed and printed.
- The harness has been verified to catch planted bugs (see the "Honesty" section above).

---

## Known limitations and what I'd build next

- **The 15 traces are synthesized, not SHL's real ones.** When the real traces become available, they drop into the same schema. The harness machinery doesn't change.
- **The trace-aware mock LLM approximates real-LLM behavior.** It uses lexicons and heuristics. The harness's `--use-real-llm` flag swaps in real OpenAI; this gives sharper metrics on prompt quality (vs. the mock metrics which mostly bound agent logic).
- **No streaming.** The spec doesn't require it. Adding it would mostly help latency perception, not actual time-to-shortlist.
- **No request-level caching.** A repeated identical conversation incurs full LLM cost. Could add a content-hash cache around the constraint extractor for marginal speedup on duplicate eval runs.
- **No internationalization.** All prompts are English; the agent doesn't translate user input. The catalog itself has multilingual coverage, so we filter by language but don't speak it.

The most valuable next iteration would be to drop in the real SHL traces and run the harness with `--use-real-llm` to get true precision/recall numbers against the labeled expected shortlists.

---

## License

Built for the SHL Labs take-home assignment. Not for production use without permission.
