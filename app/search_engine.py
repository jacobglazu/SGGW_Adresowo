from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever
from langchain_core.documents import Document
from pydantic import BaseModel, Field
import os
import asyncio
from typing import Literal

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings


class MetadataFilter(BaseModel):
    price_total_min: float | None = Field(None, description="Min total price (PLN)", examples=[400000])
    price_total_max: float | None = Field(None, description="Max total price (PLN)", examples=[800000])
    rooms_min: int | None = Field(None, description="Min number of rooms", examples=[2])
    rooms_max: int | None = Field(None, description="Max number of rooms", examples=[4])
    area_min: float | None = Field(None, description="Min area (m²)", examples=[40])
    area_max: float | None = Field(None, description="Max area (m²)", examples=[90])

class SearchRequest(BaseModel):
    query: str = Field(..., examples=["mieszkanie 3 pokoje blisko centrum"])
    mode: Literal["semantic", "keyword", "hybrid"] = Field("hybrid", examples=["hybrid"])
    top_k: int = Field(3, examples=[5])
    filters: MetadataFilter | None = None


class SearchResult(BaseModel):
    content: str
    metadata: dict
    score: float | None = None


class SearchResponse(BaseModel):
    query: str
    mode: str
    results: list[SearchResult]


def _to_float(val) -> float | None:
    try:
        return float(val) if val not in (None, "") else None
    except (ValueError, TypeError):
        return None


def passes_filter(meta: dict, f: MetadataFilter) -> bool:
    checks: list[bool] = []
    for field, min_val, max_val in [
        ("price_total_zl", f.price_total_min, f.price_total_max),
        ("rooms", f.rooms_min, f.rooms_max),
        ("area", f.area_min, f.area_max),
    ]:
        v = _to_float(meta.get(field))
        if min_val is not None:
            checks.append(v is not None and v >= min_val)
        if max_val is not None:
            checks.append(v is not None and v <= max_val)
    return all(checks)

async def fetch_filtered(
    query: str,
    mode: str,
    fetch_k: int,
    f: MetadataFilter,
    top_k: int,
    vectorstore: Chroma,
    docs_all: list[Document],
) -> list[tuple[Document, float | None]]:
    if mode == "semantic":
        candidates: list[tuple[Document, float | None]] = await vectorstore.asimilarity_search_with_relevance_scores(query, k=fetch_k)
    elif mode == "keyword":
        bm25 = BM25Retriever.from_documents(docs_all, k=fetch_k)
        raw = await asyncio.to_thread(bm25.invoke, query)
        candidates = [(doc, None) for doc in raw]
    else:  # hybrid
        bm25 = BM25Retriever.from_documents(docs_all, k=fetch_k)
        sem_results, kw_docs = await asyncio.gather(
            vectorstore.asimilarity_search_with_relevance_scores(query, k=fetch_k),
            asyncio.to_thread(bm25.invoke, query),
        )
        seen_ids: set[str] = set()
        candidates = []
        for doc, score in sem_results:
            doc_id = doc.metadata.get("id", "")
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                candidates.append((doc, score))
        for doc in kw_docs:
            doc_id = doc.metadata.get("id", "")
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                candidates.append((doc, None))

    return [(d, s) for d, s in candidates if passes_filter(d.metadata, f)][:top_k]

    
def build_retrievers(vectorstore: Chroma, docs: list[Document]) -> dict:
    semantic = vectorstore.as_retriever(search_kwargs={"k": 4})
    keyword = BM25Retriever.from_documents(docs, k=4)
    hybrid = EnsembleRetriever(
        retrievers=[semantic, keyword],
        weights=[0.6, 0.4],
    )
    return {"semantic": semantic, "keyword": keyword, "hybrid": hybrid}

FILTER_FETCH_MULTIPLIER = 15 

async def search_documents(
    query: str,
    mode: str,
    top_k: int,
    filters: "MetadataFilter | None",
    vectorstore: Chroma,
    docs_all: list[Document],
    retrievers: dict,
) -> list[tuple[Document, float | None]]:
    if filters is not None:
        fetch_k = top_k * FILTER_FETCH_MULTIPLIER
        return await fetch_filtered(query, mode, fetch_k, filters, top_k, vectorstore, docs_all)
    if mode == "semantic":
        results = await vectorstore.asimilarity_search_with_relevance_scores(query, k=top_k)
        return results[:top_k]
    retriever = retrievers.get(mode)
    if retriever is None:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    raw = await retriever.ainvoke(query)
    return [(doc, None) for doc in raw[:top_k]]