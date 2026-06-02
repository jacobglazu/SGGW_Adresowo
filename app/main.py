import asyncio
import os
from contextlib import asynccontextmanager
from dotenv import load_dotenv

from fastapi import FastAPI, HTTPException
from build_index import load_documents_from_csv
from search_engine import SearchRequest, SearchResult, SearchResponse, search_documents, build_retrievers
from build_index import CHROMA_PATH, COLLECTION_NAME, CSV_PATH
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_chroma import Chroma
from openai import OpenAI

root_path = os.getenv("PROXY_ROOT_PATH", "")
app = FastAPI(root_path=root_path)

state: dict = {}
retrievers: dict = {}


"""def get_openai_api_key() -> str:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAPI_KEY")
    if not api_key:
        raise RuntimeError("Missing OPENAI_API_KEY in environment or .env")
    return api_key"""


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.exists(CHROMA_PATH):
        raise RuntimeError(
            f"Indeks ChromaDB nie istnieje: {CHROMA_PATH}\n"
            "Uruchom najpierw: python build_index.py"
        )
   


    embeddings = OpenAIEmbeddings(
        model="text-embedding-nomic-embed-text-v1.5",
        base_url="http://localhost:1234/v1", 
        api_key="lm-studio",
        max_retries=3,
        request_timeout=60,
    )
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
      #  embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
    )
    docs = load_documents_from_csv(CSV_PATH)

    state["vectorstore"] = vectorstore
    state["embeddings"] = embeddings
    state["docs"] = docs
    state["llm"] = ChatOpenAI(model_name = "google/gemma-3-4b",
                               base_url = "http://localhost:1234/v1",
                               api_key = "lm-studio",
                               temperature = 0.5)
    retrievers.update(build_retrievers(vectorstore, state["docs"]))
    yield

app = FastAPI(title="Search API", lifespan=lifespan)


@app.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    if req.top_k < 1 or req.top_k > 20:
        raise HTTPException(status_code=422, detail="top_k must be between 1 and 20")

    try:
        docs = await search_documents(
            req.query, req.mode, req.top_k, req.filters,
            state["vectorstore"], state["docs"], retrievers,
        )
    except ValueError as e:
        raise HTTPException(status_code=500, detail=str(e))

    return SearchResponse(
        query=req.query,
        mode=req.mode,
        results=[SearchResult(content=doc.page_content, metadata=doc.metadata, score=score) for doc, score in docs],
    )

@app.get("/health")
async def health():
   return {"status": "ok"}


