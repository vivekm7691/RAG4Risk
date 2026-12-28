# RAG4Risk

Retrieval-Augmented Generation (RAG) for **project risk and delivery documents**. Ingest Statements of Work, solution descriptions, proposals, and Excel risk/issue registers; ask questions grounded in your corpus via a local LLM (Ollama), with optional **Neo4j knowledge-graph** expansion through Phase 5.3.

## Overview

RAG4Risk helps delivery and risk teams:

- Ingest **Word** (`.docx`) and **Excel** (`.xlsx`) artifacts scoped by `project_name`
- Index chunks in **Qdrant** with rich metadata (`document_type`, project, chunk ids)
- Answer questions with **Ollama**-backed RAG (streaming or non-streaming)
- Optionally weight retrieval by **query intent** (per document type)
- Optionally include context from **similar past projects**
- Optionally expand retrieval via a **project-scoped knowledge graph** (Neo4j)

The vector pipeline remains the baseline. The graph layer adds explicit relationships (roles, deliverables, milestones, SOW ↔ solution links) and is fully flag-gated.

## Document types

| Type | Typical file | Notes |
|------|----------------|-------|
| `statement of work` | SOW `.docx` | Contractual scope; richest graph extract |
| `solution description document` | Solution `.docx` | As-is / to-be / risks; cross-links to SOW |
| `proposal document` | Commercial proposal `.docx` | Pricing and commercial terms |
| `risk register` | Excel | Row → `Risk` graph nodes |
| `issue log` | Excel | Row → `Issue` graph nodes |
| `status report` | PowerPoint `.pptx` | Claim-level chunks + `reporting_period`; structural graph only (Phase 6.1). Phase 6.2 risk agent (off by default) proposes new risks via Risk Review. |

## Architecture

```
┌─────────┐     ┌──────────┐     ┌─────────────┐     ┌──────────┐
│  User   │────▶│ Frontend │────▶│   Backend   │────▶│  Qdrant  │
│         │◀────│  (React) │◀────│  (FastAPI)  │◀────│ (vectors)│
└─────────┘     └──────────┘     └──────┬──────┘     └──────────┘
                                        │
                    ┌───────────────────┼───────────────────┐
                    ▼                   ▼                   ▼
              ┌──────────┐       ┌──────────┐       ┌────────────┐
              │  Ollama  │       │  Neo4j   │       │  Project   │
              │ (answer, │       │ (optional│       │  metadata  │
              │  intent, │       │  graph)  │       │  (SQLite)  │
              │  extract)│       └──────────┘       └────────────┘
              └──────────┘
```

### Query retrieval path (high level)

1. **Optional intent** — classify query → per–`document_type` slot budgets  
2. **Vector search** — embed query → Qdrant (optionally past projects)  
3. **Optional graph expansion** — seed entities from query tokens (labels / ids / optional full-text), then expand via semantic edges (not Document siblings) → hydrate extras from Qdrant  
4. **Merge** — `append` | `rrf` | `diversity` (Phase 5.1); path-aware RRF weights (Phase 5.3)  
5. **Generate** — format context → answer LLM  

Flags: `use_query_intent`, `include_past_projects`, `use_graph_augmentation` (plus server `GRAPH_*` / `QUERY_INTENT_*`).

## Knowledge graph (through Phase 5.3)

Ontology and ID rules: [`backend/GRAPH_ONTOLOGY.md`](backend/GRAPH_ONTOLOGY.md) (version `0.3.0-cross-artifact`).

| Phase | What it adds |
|-------|----------------|
| **0–1** | Ontology + Neo4j `GraphStore`, project/document cascade |
| **2** | Post-ingest sync: structural Project/Document/Chunk (+ SOW hub); LLM relation extract on Word chunks |
| **3** | Graph-augmented retrieval (`use_graph_augmentation`) |
| **3.5** | Similar past projects in context |
| **3.75** | Query intent → document-type weighted retrieval |
| **4** | Guardrails, timings, degrade when Neo4j down, UI toggle |
| **5** | Offline recall@k eval harness (`backend/eval/`, `run_graph_eval.py`) |
| **5.1** | Merge strategies (`append` / `rrf` / `diversity`), text-search seeds |
| **5.2** | `SystemComponent` hubs, SOW↔solution linking (`IMPLEMENTS`, `SAME_AS`, …), typed expansion |
| **5.3** | Path-aware RRF: demote structural `CONTAINS_CHUNK` siblings vs semantic / cross-doc paths |

**Ingest behavior (when `GRAPH_ENABLED=true`):** upload → Qdrant chunks → `sync_document_to_graph` (structural + optional LLM extract). With `GRAPH_CROSS_LINK_ON_INGEST=true`, a project-level entity linker writes high-confidence cross-doc edges after sync.

**Note:** Each upload gets a new `document_id`. Re-uploading the same file without deleting the old id creates parallel graph subgraphs. Prefer one logical upload per artifact, or delete the old document via API before re-ingest.

## Technology stack

- **Backend:** FastAPI (Python 3.11+)
- **Frontend:** React + TypeScript (Vite)
- **Vectors:** Qdrant
- **Graph:** Neo4j (optional)
- **LLM / extract / intent:** Ollama
- **Embeddings:** sentence-transformers (e.g. `all-MiniLM-L6-v2`)
- **Orchestration:** Docker Compose

## Prerequisites

- Docker and Docker Compose
- [Ollama](https://ollama.ai) with models for answer + intent/extract (e.g. `ollama pull llama3.2:3b` and your `INTENT_LLM_MODEL`)

## Quick start

### 1. Clone

```bash
git clone https://github.com/vivekm7691/RAG4Risk.git
cd RAG4Risk
```

### 2. Environment

```bash
cp .env.example .env
```

Edit `.env`. Compose injects variables into the backend; recreate the backend container after changes.

**Useful graph defaults for local experiments:**

```env
GRAPH_ENABLED=true
GRAPH_EXTRACT_ON_INGEST=true
GRAPH_MERGE_STRATEGY=rrf
GRAPH_TEXT_SEARCH_SEED_ENABLED=true
GRAPH_CROSS_LINK_ENABLED=true
GRAPH_CROSS_LINK_ON_INGEST=true
GRAPH_RRF_STRUCTURAL_WEIGHT=0.25
GRAPH_RRF_SEMANTIC_WEIGHT=1.0
GRAPH_RRF_DROP_STRUCTURAL_ONLY=false
```

Relation extraction and intent use **`INTENT_LLM_MODEL`** (not `OLLAMA_MODEL`). Answer generation uses `OLLAMA_MODEL` unless overridden per request.

### 3. Start stack

```bash
docker compose up -d
```

Services:

| Service | URL |
|---------|-----|
| Backend API | http://localhost:8000 |
| API docs | http://localhost:8000/docs |
| Frontend (compose) | http://localhost:3000 |
| Qdrant | http://localhost:6333 |
| Neo4j Browser | http://localhost:7474 (when Neo4j is in compose) |

Recreate backend after `.env` changes:

```bash
docker compose up -d --force-recreate backend
```

### 4. Smoke test

1. Upload a SOW (and optionally solution + proposal) under the same `project_name`
2. Call retrieve-preview or query with `use_graph_augmentation: true`
3. Inspect `graph_expansion.chunk_sources` (`vector` / `graph_semantic` / `graph_structural` / `both`) and `paths_summary`

**Graph-friendly questions** (relationship / multi-hop): e.g. *Who is responsible for UAT?* or *How does the solution implement deliverable D-12?*  
**Vector-first questions** (tables / commercial totals): e.g. *What is the total value of the contract?* — graph may not improve these.

## Development

### Backend

```bash
cd backend
python -m venv venv
# Windows: venv\Scripts\activate
source venv/bin/activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
uvicorn app.main:app --reload
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Vite: **http://localhost:5173** (proxies `/api` to the backend). Compose serves the built UI on **http://localhost:3000**.

### Tests

```bash
cd backend
pytest -q
# Graph retrieval / ontology focused:
pytest tests/test_graph_retrieval.py tests/test_graph_ontology.py tests/test_entity_linking.py -q
```

### Offline graph eval (Phase 5)

```bash
cd backend
python run_graph_eval.py
```

Curated cases: `backend/eval/graph_eval_set.json` (requires ingested docs matching case `project_name`s).

## Project structure

```
RAG4Risk/
├── backend/
│   ├── app/
│   │   ├── api/routes/          # documents, query, projects, diagnostics
│   │   ├── models/              # document, query, graph ontology
│   │   ├── services/            # embeddings, Qdrant, RAG, intent, graph_*
│   │   └── config.py
│   ├── eval/                    # graph recall harness datasets
│   ├── GRAPH_ONTOLOGY.md
│   └── tests/
├── frontend/                    # React UI (upload, chat, graph toggle)
├── docker-compose.yml
├── .env.example
└── README.md
```

## Key API surfaces

- `POST /api/documents` — upload + chunk + embed (+ graph sync when enabled)
- `GET /api/documents` — list by project (from vector metadata)
- `DELETE /api/documents/{document_id}` — remove from Qdrant + graph subgraph
- `POST /api/query` — RAG answer
- `POST /api/query/retrieve-preview` — retrieval only (chunk order = LLM context order; includes `graph_expansion`)

See OpenAPI at `/docs`.

## Environment variables

Full list: [`.env.example`](.env.example).

| Area | Examples |
|------|----------|
| LLM | `OLLAMA_*`, `INTENT_LLM_*` |
| Vectors | `QDRANT_*`, `EMBEDDING_MODEL`, `CHUNK_*`, `TOP_K` |
| Intent | `QUERY_INTENT_ENABLED` |
| Graph core | `GRAPH_ENABLED`, `NEO4J_*`, `GRAPH_EXTRACT_*` |
| Graph retrieval | `GRAPH_RETRIEVAL_EXTRA_BUDGET`, `GRAPH_MERGE_STRATEGY`, `GRAPH_TEXT_SEARCH_*` |
| Cross-link (5.2) | `GRAPH_CROSS_LINK_*` |
| Path-aware RRF (5.3) | `GRAPH_RRF_STRUCTURAL_WEIGHT`, `GRAPH_RRF_SEMANTIC_WEIGHT`, `GRAPH_RRF_DROP_STRUCTURAL_ONLY` |

## Branching

Git Flow-style: `main`, `develop`, `feature/*`, `bugfix/*`, `hotfix/*`, `release/*`.  
See [GitHub Branching Strategy for RAG4Risk.md](GitHub%20Branching%20Strategy%20for%20RAG4Risk.md) if present.

## Contributing

1. Branch from `develop`
2. Implement + test
3. Open a PR into `develop`
4. Ensure CI checks pass

## License

[Add your license here]

## Support

Open a GitHub issue for bugs and questions.
