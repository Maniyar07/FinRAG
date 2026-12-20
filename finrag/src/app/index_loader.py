from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.agent.graph import create_finrag_agent
from src.app.answer_cache import AnswerCache
from src.config import (
    ANSWER_CACHE_MAX_ENTRIES,
    ANSWER_CACHE_TTL_SECONDS,
    get_index_paths,
)
from src.financial.calculator import FinancialCalculator
from src.ingestion.manifest import available_keys, load_manifest
from src.retrieval.context_builder import ContextBuilder
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.lexical_index import LexicalIndex
from src.retrieval.reranker import build_cohere_reranker_from_environment
from src.retrieval.semantic_query_parser import (
    build_semantic_query_parser_from_environment,
)
from src.retrieval.vector_store import FinancialVectorStore
from src.schemas import Scope


@dataclass(frozen=True)
class LoadedIndexComponents:
    index_version: str
    require_validated_answer: bool
    manifest: dict[str, Any]
    available_keys: set[tuple[str, str, str]]
    vector_manager: FinancialVectorStore
    retriever: HybridRetriever
    agent_graph: Any
    semantic_parser: Any
    answer_cache: AnswerCache | None


def load_index_components(
    *,
    index_version: str | None = None,
    agent_graph: Any | None = None,
) -> LoadedIndexComponents:
    paths = get_index_paths(index_version)
    require_validated_answer = agent_graph is None
    manifest = load_manifest(paths)
    keys = available_keys(manifest)
    vector_manager = FinancialVectorStore(index_version=paths.version)
    try:
        expected_points = int(manifest.get("counts", {}).get("child_chunks", -1))
        actual_points = vector_manager.point_count()
        if expected_points < 0 or actual_points != expected_points:
            raise RuntimeError(
                f"Index point count differs from its manifest: "
                f"expected={expected_points}, actual={actual_points}."
            )
        lexical_index = LexicalIndex(paths.lexical_index_path)
        expected_parents = int(manifest.get("counts", {}).get("parent_chunks", -1))
        actual_parents = sum(1 for _ in paths.parent_docstore_dir.glob("*.json"))
        expected_children = expected_points
        if expected_parents < 0 or actual_parents != expected_parents:
            raise RuntimeError(
                "Parent-store count differs from its manifest: "
                f"expected={expected_parents}, actual={actual_parents}."
            )
        if len(lexical_index.records) != expected_children:
            raise RuntimeError(
                "Lexical-index count differs from its manifest: "
                f"expected={expected_children}, actual={len(lexical_index.records)}."
            )
        # Reranking is optional and fail-open. When it is disabled, has no
        # API key, or its API request fails, HybridRetriever keeps the
        # original dense + BM25 + RRF ordering.
        reranker = build_cohere_reranker_from_environment()
        retriever = HybridRetriever(
            vector_manager.get_vectorstore(),
            lexical_index=lexical_index,
            context_builder=ContextBuilder(paths.parent_docstore_dir),
            reranker=reranker,
        )
        permitted_groups = tuple(
            sorted({(str(ticker), str(year)) for ticker, year, _ in keys})
        )
        permitted_doc_types = tuple(
            sorted({str(doc_type).upper() for _, _, doc_type in keys})
        )
        permitted_scope = (
            Scope(
                requested_groups=permitted_groups,
                required_doc_types=permitted_doc_types,
            )
            if permitted_groups
            else None
        )
        compiled_graph = (
            agent_graph
            if agent_graph is not None
            else create_finrag_agent(
                retriever,
                FinancialCalculator(),
                permitted_scope=permitted_scope,
            )
        )
        semantic_parser = build_semantic_query_parser_from_environment()
        answer_cache = (
            AnswerCache(ANSWER_CACHE_MAX_ENTRIES, ANSWER_CACHE_TTL_SECONDS)
            if ANSWER_CACHE_MAX_ENTRIES and require_validated_answer
            else None
        )
    except Exception:
        vector_manager.close()
        raise
    return LoadedIndexComponents(
        index_version=paths.version,
        require_validated_answer=require_validated_answer,
        manifest=manifest,
        available_keys=keys,
        vector_manager=vector_manager,
        retriever=retriever,
        agent_graph=compiled_graph,
        semantic_parser=semantic_parser,
        answer_cache=answer_cache,
    )
