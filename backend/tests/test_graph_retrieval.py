"""Phase 3–5.1: graph-augmented retrieval unit tests."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.services.graph_retrieval import (
    GraphAugmentationResult,
    PATH_KIND_SEMANTIC,
    PATH_KIND_STRUCTURAL,
    _seed_chunk_ids,
    _select_graph_chunk_ids,
    augment_chunks_with_graph,
    classify_path_kind,
    format_graph_context_lines,
    lexical_query_terms,
    lucene_query_from_terms,
    merge_path_kinds,
    merge_vector_and_graph_chunks,
    normalize_graph_seed_mode,
    path_kinds_for_chunks,
)


def _vector_chunk(
    chunk_id: str,
    project: str = "P1",
    *,
    past: bool = False,
    document_type: str = "statement of work",
):
    return {
        "text": f"text-{chunk_id}",
        "metadata": {
            "chunk_id": chunk_id,
            "project_name": project,
            "document_type": document_type,
        },
        "is_past_project": past,
    }


def _mock_graph_settings(mock_settings):
    mock_settings.GRAPH_ENABLED = True
    mock_settings.GRAPH_RETRIEVAL_EXTRA_BUDGET = 5
    mock_settings.GRAPH_NEIGHBORHOOD_DEFAULT_DEPTH = 2
    mock_settings.GRAPH_NEIGHBORHOOD_DEFAULT_LIMIT = 50
    mock_settings.GRAPH_QUERY_TIMEOUT_SECONDS = 10.0
    mock_settings.GRAPH_MAX_DEGREE_PER_SEED = 25
    mock_settings.GRAPH_MAX_SEEDS = 10
    mock_settings.GRAPH_MERGE_STRATEGY = "append"
    mock_settings.GRAPH_TEXT_SEARCH_SEED_ENABLED = False
    mock_settings.GRAPH_TEXT_SEARCH_SEED_LIMIT = 10
    mock_settings.GRAPH_CROSS_LINK_ENABLED = False
    mock_settings.GRAPH_CROSS_LINK_MAX_DEPTH = 3
    mock_settings.GRAPH_CROSS_LINK_EDGE_WHITELIST = (
        "IMPLEMENTS,ADDRESSES,TRACES_TO,SAME_AS,DESCRIBES_CURRENT_STATE_OF,GAPS"
    )
    mock_settings.GRAPH_RRF_STRUCTURAL_WEIGHT = 0.25
    mock_settings.GRAPH_RRF_SEMANTIC_WEIGHT = 1.0
    mock_settings.GRAPH_RRF_DROP_STRUCTURAL_ONLY = False


def test_seed_chunk_ids_current_project_only():
    chunks = [
        _vector_chunk("a"),
        _vector_chunk("b", project="Other"),
        _vector_chunk("c", past=True),
    ]
    assert _seed_chunk_ids(chunks, "P1") == ["a"]


def test_seed_chunk_ids_override():
    assert _seed_chunk_ids([], "P1", seed_chunk_ids=["x", "y"]) == ["x", "y"]


def test_lexical_query_terms_keeps_content_drops_boilerplate():
    terms = {t.lower() for t in lexical_query_terms(
        "How does the solution implement SOW deliverable 12"
    )}
    assert "how" not in terms
    assert "solution" not in terms
    assert "deliverable" not in terms
    assert "12" in terms
    assert "d-12" in terms
    content = lexical_query_terms("How do we install the core product in lab")
    lowered = {t.lower() for t in content}
    assert "core" in lowered
    assert "product" in lowered
    assert "lab" in lowered
    assert "install" in lowered
    assert "how" not in lowered


def test_lucene_query_from_terms_skips_bare_numbers():
    q = lucene_query_from_terms(["core", "product", "12", "D-12"])
    assert "core" in q
    assert "product" in q
    assert "12" not in q.split()
    assert "D-12" in q or "D\\-12" in q


def test_merge_append_dedupes():
    vector = [_vector_chunk("a"), _vector_chunk("b")]
    graph = [_vector_chunk("b"), _vector_chunk("c")]
    merged, sources = merge_vector_and_graph_chunks(vector, graph, strategy="append")
    ids = [c["metadata"]["chunk_id"] for c in merged]
    assert ids == ["a", "b", "c"]
    assert merged[2]["metadata"].get("_graph_augmented") is True
    assert sources == {"a": "vector", "b": "both", "c": "graph"}


def test_merge_rrf_promotes_strong_graph_hit():
    # Weak vector tail + strong graph-first candidate should promote graph chunk upward
    vector = [_vector_chunk("v1"), _vector_chunk("v2"), _vector_chunk("v3")]
    graph = [_vector_chunk("g1"), _vector_chunk("v2")]
    merged, sources = merge_vector_and_graph_chunks(vector, graph, strategy="rrf")
    ids = [c["metadata"]["chunk_id"] for c in merged]
    assert "g1" in ids
    assert ids.index("g1") < ids.index("v3")
    assert sources["g1"] == "graph"
    assert sources["v2"] == "both"


def test_classify_path_kind_semantic_vs_structural():
    assert (
        classify_path_kind("…-EXTRACTED_FROM->chunk:abc")
        == PATH_KIND_SEMANTIC
    )
    assert (
        classify_path_kind("…-CONTAINS_CHUNK-CONTAINS_CHUNK->chunk:sig")
        == PATH_KIND_STRUCTURAL
    )
    assert (
        classify_path_kind("…-IMPLEMENTS-EXTRACTED_FROM->chunk:impl")
        == PATH_KIND_SEMANTIC
    )


def test_path_kinds_for_chunks_prefers_semantic():
    paths = [
        "…-CONTAINS_CHUNK-CONTAINS_CHUNK->chunk:both",
        "…-EXTRACTED_FROM->chunk:both",
        "…-CONTAINS_CHUNK-CONTAINS_CHUNK->chunk:sib",
    ]
    kinds = path_kinds_for_chunks(paths)
    assert kinds["both"] == PATH_KIND_SEMANTIC
    assert kinds["sib"] == PATH_KIND_STRUCTURAL


def test_merge_rrf_demotes_structural_sibling_vs_semantic():
    """Phase 5.3: structural graph hit should rank below semantic graph hit under RRF."""
    vector = [_vector_chunk("v1")]
    # Graph order puts structural sibling first (as neighborhood often does)
    graph = [_vector_chunk("struct_sib"), _vector_chunk("semantic_hit")]
    path_kinds = {
        "struct_sib": PATH_KIND_STRUCTURAL,
        "semantic_hit": PATH_KIND_SEMANTIC,
    }
    with patch("app.services.graph_retrieval.settings") as mock_settings:
        mock_settings.GRAPH_MERGE_STRATEGY = "rrf"
        mock_settings.GRAPH_RRF_STRUCTURAL_WEIGHT = 0.25
        mock_settings.GRAPH_RRF_SEMANTIC_WEIGHT = 1.0
        merged, sources = merge_vector_and_graph_chunks(
            vector,
            graph,
            strategy="rrf",
            path_kinds=path_kinds,
        )
    ids = [c["metadata"]["chunk_id"] for c in merged]
    assert ids.index("semantic_hit") < ids.index("struct_sib")
    assert sources["semantic_hit"] == "graph_semantic"
    assert sources["struct_sib"] == "graph_structural"


def test_merge_rrf_structural_weight_one_restores_uniform():
    vector = [_vector_chunk("v1")]
    graph = [_vector_chunk("struct_sib"), _vector_chunk("semantic_hit")]
    path_kinds = {
        "struct_sib": PATH_KIND_STRUCTURAL,
        "semantic_hit": PATH_KIND_SEMANTIC,
    }
    with patch("app.services.graph_retrieval.settings") as mock_settings:
        mock_settings.GRAPH_MERGE_STRATEGY = "rrf"
        mock_settings.GRAPH_RRF_STRUCTURAL_WEIGHT = 1.0
        mock_settings.GRAPH_RRF_SEMANTIC_WEIGHT = 1.0
        merged, _ = merge_vector_and_graph_chunks(
            vector,
            graph,
            strategy="rrf",
            path_kinds=path_kinds,
        )
    ids = [c["metadata"]["chunk_id"] for c in merged]
    # Uniform weights → original graph order wins for equal vector absence
    assert ids.index("struct_sib") < ids.index("semantic_hit")


def test_select_drops_structural_when_configured():
    with patch("app.services.graph_retrieval.settings") as mock_settings:
        mock_settings.GRAPH_RRF_DROP_STRUCTURAL_ONLY = True
        selected = _select_graph_chunk_ids(
            ["sem", "struct"],
            set(),
            [],
            budget=5,
            path_kinds={"sem": PATH_KIND_SEMANTIC, "struct": PATH_KIND_STRUCTURAL},
        )
    assert selected == ["sem"]


def test_merge_path_kinds_semantic_wins():
    merged = merge_path_kinds(
        {"a": PATH_KIND_STRUCTURAL, "b": PATH_KIND_STRUCTURAL},
        {"a": PATH_KIND_SEMANTIC},
    )
    assert merged["a"] == PATH_KIND_SEMANTIC
    assert merged["b"] == PATH_KIND_STRUCTURAL


@pytest.mark.asyncio
async def test_augment_labels_structural_from_store_kinds():
    """Store-provided chunk_path_kinds must label graph extras (not truncated paths_summary)."""
    vector = [_vector_chunk("seed-1")]

    neighborhood = MagicMock()
    # Candidate only in chunk_ids / kinds — not in truncated paths_summary
    neighborhood.chunk_ids = ["seed-1", "sib-only"]
    neighborhood.paths_summary = [
        "…-EXTRACTED_FROM->req:doc:seed-1:some_req",
    ]
    neighborhood.node_ids = []
    neighborhood.chunk_path_kinds = {"sib-only": PATH_KIND_STRUCTURAL}

    mock_store = AsyncMock()
    mock_store.neighborhood = AsyncMock(return_value=neighborhood)
    mock_store.text_search_seed = AsyncMock(return_value=MagicMock(node_ids=[]))

    mock_vs = AsyncMock()
    mock_vs.get_chunks_by_ids = AsyncMock(return_value=[_vector_chunk("sib-only")])

    with patch("app.services.graph_retrieval.get_graph_store", AsyncMock(return_value=mock_store)), patch(
        "app.services.graph_retrieval.get_vector_store",
        AsyncMock(return_value=mock_vs),
    ), patch("app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=True)), patch(
        "app.services.graph_retrieval.settings"
    ) as mock_settings:
        _mock_graph_settings(mock_settings)
        mock_settings.GRAPH_MERGE_STRATEGY = "rrf"

        result = await augment_chunks_with_graph(
            vector,
            project_name="P1",
            query="UAT",
            merge_strategy="rrf",
        )

    assert result.chunk_sources.get("sib-only") == "graph_structural"
    assert "sib-only" in result.added_chunk_ids


@pytest.mark.asyncio
async def test_augment_drop_structural_removes_unlabeled_siblings():
    vector = [_vector_chunk("seed-1")]

    neighborhood = MagicMock()
    neighborhood.chunk_ids = ["seed-1", "sib-a", "sem-b"]
    neighborhood.paths_summary = []
    neighborhood.node_ids = []
    neighborhood.chunk_path_kinds = {
        "sib-a": PATH_KIND_STRUCTURAL,
        "sem-b": PATH_KIND_SEMANTIC,
    }

    mock_store = AsyncMock()
    mock_store.neighborhood = AsyncMock(return_value=neighborhood)
    mock_store.text_search_seed = AsyncMock(return_value=MagicMock(node_ids=[]))

    mock_vs = AsyncMock()
    mock_vs.get_chunks_by_ids = AsyncMock(return_value=[_vector_chunk("sem-b")])

    with patch("app.services.graph_retrieval.get_graph_store", AsyncMock(return_value=mock_store)), patch(
        "app.services.graph_retrieval.get_vector_store",
        AsyncMock(return_value=mock_vs),
    ), patch("app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=True)), patch(
        "app.services.graph_retrieval.settings"
    ) as mock_settings:
        _mock_graph_settings(mock_settings)
        mock_settings.GRAPH_RRF_DROP_STRUCTURAL_ONLY = True
        mock_settings.GRAPH_MERGE_STRATEGY = "rrf"

        result = await augment_chunks_with_graph(
            vector,
            project_name="P1",
            query="UAT",
            merge_strategy="rrf",
        )

    assert result.added_chunk_ids == ["sem-b"]
    assert "sib-a" not in result.added_chunk_ids
    assert result.chunk_sources.get("sem-b") == "graph_semantic"


def test_merge_diversity_prefers_new_document_type():
    vector = [
        _vector_chunk("v1", document_type="statement of work"),
        _vector_chunk("v2", document_type="statement of work"),
    ]
    graph = [
        _vector_chunk("g_sow", document_type="statement of work"),
        _vector_chunk("g_risk", document_type="risk register"),
    ]
    merged, _ = merge_vector_and_graph_chunks(vector, graph, strategy="diversity")
    ids = [c["metadata"]["chunk_id"] for c in merged]
    assert ids[:2] == ["v1", "v2"]
    assert ids[2] == "g_risk"
    assert ids[3] == "g_sow"


def test_format_graph_context_lines_strips_chunk_prefix():
    lines = format_graph_context_lines(["…-EXTRACTED_FROM->chunk:abc-444"])
    assert lines == ["- …-EXTRACTED_FROM->abc-444"]


@pytest.mark.asyncio
async def test_augment_chunks_with_graph_no_project():
    result = await augment_chunks_with_graph([], project_name="")
    assert result.chunks == []


@pytest.mark.asyncio
async def test_augment_chunks_with_graph_adds_neighbors():
    vector = [_vector_chunk("seed-1")]

    neighborhood = MagicMock()
    neighborhood.chunk_ids = ["seed-1", "extra-1"]
    neighborhood.paths_summary = ["…-EXTRACTED_FROM->chunk:extra-1"]
    neighborhood.node_ids = []
    neighborhood.chunk_path_kinds = {"extra-1": "semantic"}

    mock_store = AsyncMock()
    mock_store.neighborhood = AsyncMock(return_value=neighborhood)
    mock_store.text_search_seed = AsyncMock(return_value=MagicMock(node_ids=[]))

    mock_vs = AsyncMock()
    mock_vs.get_chunks_by_ids = AsyncMock(
        return_value=[_vector_chunk("extra-1")]
    )

    with patch("app.services.graph_retrieval.get_graph_store", AsyncMock(return_value=mock_store)), patch(
        "app.services.graph_retrieval.get_vector_store",
        AsyncMock(return_value=mock_vs),
    ), patch("app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=True)), patch(
        "app.services.graph_retrieval.settings"
    ) as mock_settings:
        _mock_graph_settings(mock_settings)

        result = await augment_chunks_with_graph(
            vector,
            project_name="P1",
            query="UAT deliverable",
        )

    assert isinstance(result, GraphAugmentationResult)
    assert [c["metadata"]["chunk_id"] for c in result.chunks] == ["seed-1", "extra-1"]
    assert result.added_chunk_ids == ["extra-1"]
    assert result.graph_context_lines
    assert result.vector_chunk_count == 1
    assert result.graph_added_count == 1
    assert result.degraded is False
    assert result.merge_strategy == "append"
    assert result.chunk_sources["extra-1"] == "graph_semantic"
    assert "total_ms" in result.timing_ms
    mock_store.neighborhood.assert_called_once()


@pytest.mark.asyncio
async def test_augment_chunks_with_graph_text_search_seeds():
    vector = [_vector_chunk("seed-1")]

    neighborhood = MagicMock()
    neighborhood.chunk_ids = ["seed-1"]
    neighborhood.paths_summary = []
    neighborhood.node_ids = []

    text_linked = MagicMock()
    text_linked.chunk_ids = ["from-text"]
    text_linked.paths_summary = ["…-EXTRACTED_FROM->chunk:from-text"]
    text_linked.node_ids = ["del:doc:d12"]

    mock_store = AsyncMock()
    mock_store.neighborhood = AsyncMock(return_value=neighborhood)
    mock_store.find_seed_nodes = AsyncMock(
        return_value=MagicMock(node_ids=["del:doc:d12"], scores=[1.0])
    )
    mock_store.chunks_linked_to_nodes = AsyncMock(return_value=text_linked)

    mock_vs = AsyncMock()
    mock_vs.get_chunks_by_ids = AsyncMock(return_value=[_vector_chunk("from-text")])

    with patch("app.services.graph_retrieval.get_graph_store", AsyncMock(return_value=mock_store)), patch(
        "app.services.graph_retrieval.get_vector_store",
        AsyncMock(return_value=mock_vs),
    ), patch("app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=True)), patch(
        "app.services.graph_retrieval.settings"
    ) as mock_settings:
        _mock_graph_settings(mock_settings)
        mock_settings.GRAPH_TEXT_SEARCH_SEED_ENABLED = True

        result = await augment_chunks_with_graph(
            vector,
            project_name="P1",
            query="What does deliverable D-12 require?",
        )

    assert "from-text" in result.added_chunk_ids
    assert result.text_seed_count == 1
    mock_store.find_seed_nodes.assert_called_once()
    seed_kwargs = mock_store.find_seed_nodes.call_args.kwargs
    assert "D-12" in seed_kwargs["contract_ids"]
    mock_store.chunks_linked_to_nodes.assert_called_once()


@pytest.mark.asyncio
async def test_augment_seeds_from_label_tokens_without_contract_id():
    """Vector miss: seed from entity labels ('core product'), not a D-N rewrite."""
    vector = [_vector_chunk("unrelated-intro")]

    neighborhood = MagicMock()
    neighborhood.chunk_ids = ["entity-chunk"]
    neighborhood.paths_summary = ["…-IMPLEMENTS-EXTRACTED_FROM->chunk:entity-chunk"]
    neighborhood.node_ids = []
    neighborhood.chunk_path_kinds = {"entity-chunk": PATH_KIND_SEMANTIC}

    text_linked = MagicMock()
    text_linked.chunk_ids = ["entity-chunk"]
    text_linked.paths_summary = ["…-EXTRACTED_FROM->chunk:entity-chunk"]
    text_linked.node_ids = ["del:doc:core-product"]
    text_linked.chunk_path_kinds = {"entity-chunk": PATH_KIND_SEMANTIC}

    mock_store = AsyncMock()
    mock_store.neighborhood = AsyncMock(return_value=neighborhood)
    mock_store.find_seed_nodes = AsyncMock(
        return_value=MagicMock(node_ids=["del:doc:core-product"], scores=[20.0])
    )
    mock_store.chunks_linked_to_nodes = AsyncMock(return_value=text_linked)

    mock_vs = AsyncMock()
    mock_vs.get_chunks_by_ids = AsyncMock(return_value=[_vector_chunk("entity-chunk")])

    with patch("app.services.graph_retrieval.get_graph_store", AsyncMock(return_value=mock_store)), patch(
        "app.services.graph_retrieval.get_vector_store",
        AsyncMock(return_value=mock_vs),
    ), patch("app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=True)), patch(
        "app.services.graph_retrieval.settings"
    ) as mock_settings:
        _mock_graph_settings(mock_settings)
        mock_settings.GRAPH_MAX_SEEDS = 2

        result = await augment_chunks_with_graph(
            vector,
            project_name="P1",
            query="How do we install the core product in lab",
        )

    seed_kwargs = mock_store.find_seed_nodes.call_args.kwargs
    assert seed_kwargs["contract_ids"] == []
    label_l = [t.lower() for t in seed_kwargs["label_terms"]]
    assert "core" in label_l
    assert "product" in label_l
    assert mock_store.neighborhood.call_args_list[0].args[0] == ["entity-chunk"]
    assert "entity-chunk" in result.added_chunk_ids
    assert result.text_seed_count == 1


def test_normalize_graph_seed_mode():
    assert normalize_graph_seed_mode(None) == "both"
    assert normalize_graph_seed_mode("entity") == "entity"
    assert normalize_graph_seed_mode("VECTOR") == "vector"
    assert normalize_graph_seed_mode("nope") == "both"


@pytest.mark.asyncio
async def test_seed_mode_vector_skips_entity_search():
    vector = [_vector_chunk("seed-1")]
    neighborhood = MagicMock()
    neighborhood.chunk_ids = ["seed-1", "extra-1"]
    neighborhood.paths_summary = ["…-EXTRACTED_FROM->chunk:extra-1"]
    neighborhood.node_ids = []
    neighborhood.chunk_path_kinds = {"extra-1": PATH_KIND_SEMANTIC}

    mock_store = AsyncMock()
    mock_store.neighborhood = AsyncMock(return_value=neighborhood)
    mock_store.find_seed_nodes = AsyncMock()

    mock_vs = AsyncMock()
    mock_vs.get_chunks_by_ids = AsyncMock(return_value=[_vector_chunk("extra-1")])

    with patch("app.services.graph_retrieval.get_graph_store", AsyncMock(return_value=mock_store)), patch(
        "app.services.graph_retrieval.get_vector_store",
        AsyncMock(return_value=mock_vs),
    ), patch("app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=True)), patch(
        "app.services.graph_retrieval.settings"
    ) as mock_settings:
        _mock_graph_settings(mock_settings)
        result = await augment_chunks_with_graph(
            vector,
            project_name="P1",
            query="How do we install the core product in lab",
            seed_mode="vector",
        )

    mock_store.find_seed_nodes.assert_not_called()
    assert mock_store.neighborhood.call_args.args[0] == ["seed-1"]
    assert result.seed_mode == "vector"
    assert "extra-1" in result.added_chunk_ids


@pytest.mark.asyncio
async def test_seed_mode_entity_excludes_vector_from_neighborhood():
    vector = [_vector_chunk("unrelated-intro")]
    neighborhood = MagicMock()
    neighborhood.chunk_ids = ["entity-chunk"]
    neighborhood.paths_summary = ["…-EXTRACTED_FROM->chunk:entity-chunk"]
    neighborhood.node_ids = []
    neighborhood.chunk_path_kinds = {"entity-chunk": PATH_KIND_SEMANTIC}

    text_linked = MagicMock()
    text_linked.chunk_ids = ["entity-chunk"]
    text_linked.paths_summary = ["…-EXTRACTED_FROM->chunk:entity-chunk"]
    text_linked.node_ids = ["del:doc:core-product"]
    text_linked.chunk_path_kinds = {"entity-chunk": PATH_KIND_SEMANTIC}

    mock_store = AsyncMock()
    mock_store.neighborhood = AsyncMock(return_value=neighborhood)
    mock_store.find_seed_nodes = AsyncMock(
        return_value=MagicMock(node_ids=["del:doc:core-product"], scores=[20.0])
    )
    mock_store.chunks_linked_to_nodes = AsyncMock(return_value=text_linked)

    mock_vs = AsyncMock()
    mock_vs.get_chunks_by_ids = AsyncMock(return_value=[_vector_chunk("entity-chunk")])

    with patch("app.services.graph_retrieval.get_graph_store", AsyncMock(return_value=mock_store)), patch(
        "app.services.graph_retrieval.get_vector_store",
        AsyncMock(return_value=mock_vs),
    ), patch("app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=True)), patch(
        "app.services.graph_retrieval.settings"
    ) as mock_settings:
        _mock_graph_settings(mock_settings)
        result = await augment_chunks_with_graph(
            vector,
            project_name="P1",
            query="How do we install the core product in lab",
            seed_mode="entity",
        )

    mock_store.find_seed_nodes.assert_called_once()
    for call in mock_store.neighborhood.call_args_list:
        assert call.args[0] == ["entity-chunk"]
        assert "unrelated-intro" not in call.args[0]
    assert result.seed_mode == "entity"
    assert "entity-chunk" in result.added_chunk_ids


@pytest.mark.asyncio
async def test_augment_chunks_with_graph_degrades_on_neo4j_failure():
    vector = [_vector_chunk("seed-1")]
    mock_store = AsyncMock()
    mock_store.neighborhood = AsyncMock(side_effect=RuntimeError("neo4j down"))
    mock_store.text_search_seed = AsyncMock(return_value=MagicMock(node_ids=[]))

    with patch("app.services.graph_retrieval.get_graph_store", AsyncMock(return_value=mock_store)), patch(
        "app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=True)
    ), patch("app.services.graph_retrieval.settings") as mock_settings:
        _mock_graph_settings(mock_settings)

        result = await augment_chunks_with_graph(vector, project_name="P1", query="q")

    assert len(result.chunks) == 1
    assert result.added_chunk_ids == []
    assert result.degraded is True
    assert result.degrade_reason == "graph_neighborhood_error"


@pytest.mark.asyncio
async def test_augment_chunks_with_graph_degrades_when_unreachable():
    vector = [_vector_chunk("seed-1")]

    with patch(
        "app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=False)
    ), patch("app.services.graph_retrieval.settings") as mock_settings:
        _mock_graph_settings(mock_settings)

        result = await augment_chunks_with_graph(vector, project_name="P1")

    assert len(result.chunks) == 1
    assert result.degraded is True
    assert result.degrade_reason == "neo4j_unreachable"


@pytest.mark.asyncio
async def test_augment_chunks_with_graph_caps_seeds():
    vector = [_vector_chunk(f"s{i}") for i in range(15)]

    neighborhood = MagicMock()
    neighborhood.chunk_ids = []
    neighborhood.paths_summary = []
    neighborhood.node_ids = []

    mock_store = AsyncMock()
    mock_store.neighborhood = AsyncMock(return_value=neighborhood)
    mock_store.text_search_seed = AsyncMock(return_value=MagicMock(node_ids=[]))

    with patch("app.services.graph_retrieval.get_graph_store", AsyncMock(return_value=mock_store)), patch(
        "app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=True)
    ), patch("app.services.graph_retrieval.settings") as mock_settings:
        _mock_graph_settings(mock_settings)
        mock_settings.GRAPH_MAX_SEEDS = 3

        await augment_chunks_with_graph(vector, project_name="P1", query="q")

    assert mock_store.neighborhood.call_count == 3


@pytest.mark.asyncio
async def test_augment_chunks_with_graph_cross_link_whitelist():
    vector = [_vector_chunk("seed-1")]
    neighborhood = MagicMock()
    neighborhood.chunk_ids = []
    neighborhood.paths_summary = []
    neighborhood.node_ids = []

    mock_store = AsyncMock()
    mock_store.neighborhood = AsyncMock(return_value=neighborhood)
    mock_store.text_search_seed = AsyncMock(return_value=MagicMock(node_ids=[]))

    with patch("app.services.graph_retrieval.get_graph_store", AsyncMock(return_value=mock_store)), patch(
        "app.services.graph_retrieval.is_graph_reachable", AsyncMock(return_value=True)
    ), patch("app.services.graph_retrieval.settings") as mock_settings:
        _mock_graph_settings(mock_settings)
        mock_settings.GRAPH_CROSS_LINK_ENABLED = True
        mock_settings.GRAPH_CROSS_LINK_MAX_DEPTH = 3

        await augment_chunks_with_graph(vector, project_name="P1", query="D-12")

    kwargs = mock_store.neighborhood.call_args.kwargs
    assert kwargs["depth"] == 3
    rels = kwargs["relationship_types"]
    assert "IMPLEMENTS" in rels
    assert "EXTRACTED_FROM" in rels
    assert "CONTAINS_CHUNK" not in rels
