# RAG4Risk knowledge graph ontology (Phase 0 + enterprise SOW)

Canonical contract for ingest, relation extraction, and Cypher queries. Implemented in [`app/models/graph.py`](app/models/graph.py).

**Version:** `0.3.0-cross-artifact`

**OWL export:** [`ontology/rag4risk.ttl`](ontology/rag4risk.ttl) (OWL 2 Turtle). Regenerate from code:

```bash
cd backend
python -m ontology.export_owl
```

**Aura Cypher meta-model:** [`ontology/rag4risk_aura_ontology.cypher`](ontology/rag4risk_aura_ontology.cypher) — paste into Neo4j Aura Query to create `:OntologyClass` nodes and **typed** relationships (`DEFINES`, `HAS_MILESTONE`, …). Not application instance data. If you previously loaded the old `:ALLOWS {edge:…}` form, run [`ontology/rag4risk_aura_migrate_allows.cypher`](ontology/rag4risk_aura_migrate_allows.cypher) once. Regenerate:

```bash
cd backend
python -m ontology.export_aura_cypher
```

## Purpose

Complement Qdrant chunk retrieval with **explicit relationships** scoped by **`project_name`**, including delivery/SOW constructs (deliverables, milestones, roles) and **cross-artifact** links between SOW and solution description documents.

## StatementOfWork vs Document

| Concept | In RAG4Risk | Graph node |
|---------|-------------|------------|
| Uploaded `.docx` SOW file | `Document` (`document_type = statement of work`) | `document:{document_id}` |
| Logical SOW entity (table label) | Same file, semantic hub | `sow:{document_id}` (`StatementOfWork`) |

On SOW ingest (Phase 2): create **both** nodes and `REPRESENTS_SOW` (Document → StatementOfWork). Extractor edges that use **SOW** / **StatementOfWork** as source attach to the `StatementOfWork` node (or `Document` when `source_document_type` is `statement of work`).

## Node types

### Structural

| Type | ID pattern |
|------|------------|
| `Project` | `project:{project_name}` |
| `Document` | `document:{document_id}` |
| `Chunk` | `chunk:{chunk_id}` |
| `StatementOfWork` | `sow:{document_id}` |
| `Risk` / `Issue` (Excel) | `risk:{document_id}:row:{n}` / `issue:...` |

### Semantic (extracted)

| Type | ID prefix | Typical source doc |
|------|-----------|-------------------|
| `Requirement` | `req:` | SOW, solution, proposal |
| `Deliverable` | `del:` | SOW, proposal |
| `Milestone` | `mls:` | SOW |
| `Activity` | `act:` | SOW, solution |
| `Service` | `svc:` | SOW |
| `ChangeRequest` | `chg:` | SOW |
| `ChangeControl` | `cc:` | SOW |
| `Role` / `Organization` | `role:` / `org:` | SOW |
| `Assumption` / `Control` / `Risk` (text) | `asm:` / `ctrl:` / `risk_sem:` | solution, SOW |
| `SystemComponent` | `comp:{project_slug}:{component_slug}` | Project metadata products + solution as-is mentions |

**Contract IDs:** Deliverable / Milestone should carry `properties.contract_id` as `D-N` or `M-N`. Sources: explicit `D-12` / “Deliverable 12”, or a numbered SOW table **name** column (`#` + Deliverable Name — not Description). Activity/Requirement only keep ids explicitly cited in label/evidence. `id_match` requires the solution node to cite that deliverable (name overlap or “deliverable” wording), and picks a canonical SOW node when duplicates share an id (shortest title) or skips if still ambiguous. Generic RACI / “Deliverable” / “Table 2-1” placeholders are dropped at extract time.

## Cross-artifact relationships (Phase 5.2)

| Edge | Source → Target | When |
|------|-----------------|------|
| `DESCRIBES_CURRENT_STATE_OF` | Activity, Requirement → SystemComponent | Solution extract (as-is) |
| `IMPLEMENTS` | Activity, Requirement → Deliverable | Resolution: `id_match` (shared D-N + citation) or **`name_match`** (solution label contains SOW deliverable name) or `slug` |
| `ADDRESSES` | Risk, Control → Deliverable, Milestone, Requirement, Activity | Resolution pass (solution Risk/Control → SOW; **risk register → SOW/solution**) |
| `TRACES_TO` | Requirement → Requirement | Resolution pass |
| `GAPS` | Risk → Deliverable, Requirement | Solution extract and/or resolution |
| `SAME_AS` | Semantic ↔ SystemComponent; Risk ↔ Risk; semantic ↔ semantic | Resolution / slug align (includes **solution Risk ↔ risk-register Risk**) |

Cross-doc edges from the linker set `properties.link_method` (`id_match` \| `slug` \| …) and `ontology_version=0.3.0-cross-artifact`. Min confidence for resolution edges: **0.80** (stricter than within-doc 0.75). `id_match` uses `properties.contract_id` and/or `D-N`/`M-N` (including “Deliverable 12” phrases) on both sides.

**Risk register linking:** Excel `Risk` rows (`document_type = risk register`) get `ADDRESSES` edges to SOW/solution Deliverable, Milestone, Requirement, or Activity when the risk text cites a contract id or uniquely contains that scope name. Solution-extracted Risks may `SAME_AS` a register row on slug match.

Enable with `GRAPH_CROSS_LINK_ENABLED` / `GRAPH_CROSS_LINK_ON_INGEST` (see `.env.example`).

## Enterprise relationships (from your table)

Mapped in `ALLOWED_EDGE_PAIRS`:

| Edge | Source → Target | Notes |
|------|-----------------|-------|
| `IS_PART_OF` | Deliverable, Milestone, Risk, ChangeRequest, Requirement, Assumption, StatementOfWork → Project | Inverse view of project scope |
| `HAS_RISK` | Project → Risk | Complements `IS_PART_OF` Risk→Project |
| `INCLUDES` | Project → Milestone, ChangeRequest | |
| `HAS_DEPENDENCY_ON` | Project → Project | Past-project linking (Phase 3.5+) |
| `DEFINES` | StatementOfWork → Deliverable, Milestone, Requirement, Assumption | Core SOW semantics |
| `HAS_DELIVERABLE` | StatementOfWork, Service → Deliverable | |
| `HAS_MILESTONE` | StatementOfWork → Milestone | |
| `REQUIRES_ACCEPTANCE_OF` | StatementOfWork → Deliverable | |
| `REFERENCES_REQUIREMENT` | Project, StatementOfWork → Requirement | |
| `IS_RESPONSIBLE_FOR` | Role, Organization → Deliverable | Table `RESPONSIBLE_FOR` merged here |
| `ASSOCIATED_WITH` | Milestone → Deliverable | |
| `PRODUCES` | Activity → Deliverable | |
| `COVERS` / `OUTLINES_OBJECTIVE_FOR` | StatementOfWork → Project | |
| `MANAGED_VIA` | StatementOfWork → ChangeControl | |
| `RECORDED_IN` | Risk → Document | Excel/tabular provenance (alias of `FROM_ROW` intent) |

Original MVP edges (`HAS_DOCUMENT`, `CONTAINS_CHUNK`, `FROM_ROW`, `MITIGATES`, etc.) unchanged.

## How to incorporate at runtime

1. **Ingest (deterministic):** Project, Document, Chunk, StatementOfWork (for SOW files), Excel Risk/Issue + `FROM_ROW` / `RECORDED_IN`.
2. **Extract (LLM, SOW chunks):** Emit Deliverable, Milestone, Role, … and edges in `SOW_EXTRACTABLE_EDGES`.
3. **Validate:** `validate_edge_endpoints(edge, src_type, tgt_type, source_document_type=...)`.
4. **Query:** Token-match graph **entities** (labels, contract ids, optional full-text), hydrate their `EXTRACTED_FROM` chunks, then expand via semantic edges (`IMPLEMENTS`, …). `CONTAINS_CHUNK` is omitted from that expansion so Document siblings do not crowd out the match. Example: “install the core product in lab” should seed the deliverable whose **label** contains those words even when vector search missed the table chunk.

## Extraction policy

See `SEMANTIC_NODES_BY_DOCUMENT_TYPE` and `SOW_EXTRACTABLE_EDGES` in `graph.py`. SOW documents have the richest allowed node/edge set.

## Confidence

Persist LLM nodes/edges when `confidence >= 0.75`. Assumptions require `is_explicit: false` in properties.

## Ontology versioning

**Today:** `CROSS_ARTIFACT_ONTOLOGY_VERSION` is stamped as `properties.ontology_version` on **linker edges only** (`proposals_to_edges`). Extraction-derived nodes/edges carry `document_id` / `chunk_id` but no version, no extractor model, no prompt revision. `GraphOntologyVersion` in `graph.py` is declared but never constructed or persisted.

**Verdict:** worth adding, but as **provenance on extraction output** — not as a migration framework. The gap is not "which schema is this edge" but "which extract rules produced this node, and do I need to re-run it."

Why the current stamp does not cover the risk:

- Linker edges are the *cheapest* artifact to rebuild — `delete_resolution_edges` drops everything with `link_method` set and re-links from scratch. The one thing that is versioned is the one thing that needs it least.
- Extracted nodes are the *expensive*, LLM-dependent artifact, and they are unversioned. Re-running them means re-ingesting the document.
- `upsert_nodes` uses `MERGE … SET n += row.props`, which is additive. A property written under old rules is not removed by a newer extract; only `delete_document_subgraph` (via `sync_document_to_graph`) clears it. That is fine — provided you know *which* documents to re-ingest. Nothing records that.

### Worked example: the contract-id tightening

Extract policy narrowed so `Activity` / `Requirement` keep `contract_id` only when a `D-N` / "Deliverable N" citation is explicit in the label or evidence, rather than inheriting an ambient table row number. Consider a solution document ingested **before** that rule:

1. Its `Activity` node carries `properties.contract_id = "D-12"`, inferred from a nearby numbered table.
2. The linker's `id_match` joins on `contract_id`, so it emits `IMPLEMENTS` (Activity → Deliverable `D-12`) at confidence ≥ 0.80.
3. That edge is stamped `ontology_version=0.3.0-cross-artifact` — it looks current. The defect is in the **node**, which carries no version at all.
4. Phase 5.3 RRF weights semantic paths at `1.0` against `0.25` for structural hops, so the wrong edge is *preferentially* pulled into answer context.
5. Re-running cross-linking does not fix it: the linker recomputes from the same stale node and reproduces the same edge.
6. Re-ingesting the document does fix it — but there is no query that distinguishes pre-rule nodes from post-rule ones, so the only safe remedy is re-ingesting the entire corpus.

### Minimum useful change

Stamp on extracted nodes and edges at `extraction_to_graph` time:

| Property | Purpose |
|----------|---------|
| `ontology_version` | Node/edge type contract in force |
| `extract_model` | e.g. `qwen2.5:14b` — extraction quality is model-bound |
| `extract_rules_version` | Bumped when prompt or post-filters change (contract-id rules, noise labels) |

That makes the remedy a targeted query (`WHERE n.extract_rules_version < $current` → re-ingest those `document_id`s) instead of a full rebuild, and lets recall@k eval runs be attributed to a specific extract revision. Schema migrations over stored Neo4j data remain out of scope: re-ingest is cheap enough at this corpus size, and the graph is derived data, not a system of record.

## Next phases

- **Phase 1:** Neo4j `GraphStore` ✓
- **Phase 2:** Ingest hooks + relation extractor ✓ (`graph_sync_service`, `relation_extractor_service`)
- **Phase 3:** Graph-augmented retrieval (`graph_retrieval.py`, `use_graph_augmentation` on query API) ✓
- **Phase 4:** Observability + guardrails — enriched `graph_expansion` metadata, stage timings, Neo4j reachability degrade, per-seed degree cap, 504 on LLM timeout, frontend toggle ✓
- **Phase 5:** Offline recall@k eval harness (`eval/graph_eval_set.json`, `run_graph_eval.py`, `graph_eval_service.py`) ✓
- **Phase 5.1:** RRF/diversity merge, `text_search_seed`, pass `query` into `graph_retrieval` ✓
- **Phase 5.2:** `SystemComponent` hubs, entity linking (`entity_linking_service.py`), cross-doc edges, typed retrieval whitelist ✓
- **Phase 5.3:** Path-aware RRF weights — demote `CONTAINS_CHUNK` structural hops vs semantic/`EXTRACTED_FROM` paths ✓