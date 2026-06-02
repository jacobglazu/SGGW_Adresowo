import os
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
#from langgraph.prebuilt import create_react_agent
from langchain.agents import create_agent


from build_index import (
    BASE_DIR,
    CSV_PATH,
    CHROMA_PATH,
    COLLECTION_NAME,
    load_documents_from_csv
)


from search_engine import (
    build_retrievers,
    search_documents,
    format_docs,
)

load_dotenv(os.path.join(BASE_DIR, ".env"))


def _init_search_state() -> tuple:
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAPI_KEY")
    client = OpenAIEmbeddings(model="text-embedding-nomic-embed-text-v1.5", base_url="http://localhost:1234/v1", 
                                  api_key="lm-studio",
                                  max_retries=3,
                                  request_timeout=60,)
    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        #embedding_function=embeddings,
        persist_directory=CHROMA_PATH,
    )
    docs = load_documents_from_csv(CSV_PATH)
    return vectorstore, docs, build_retrievers(vectorstore, docs)


_vectorstore, _docs, _retrievers = _init_search_state()


@tool
async def szukaj_mieszkania(query: str, top_k: int = 3) -> str:
    """Wyszukuje ogłoszenia mieszkaniowe w Krakowie na podstawie opisu.

    Args:
        query: Opis szukanego mieszkania, np. "3 pokoje blisko centrum"
        top_k: Liczba wyników do zwrócenia (domyślnie 3)
    """
    docs = await search_documents(query, "semantic", top_k, None, _vectorstore, _docs, _retrievers)
    if not docs:
        return "Nie znaleziono ogłoszeń pasujących do zapytania."
    return format_docs(docs)


llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

agent = create_agent(
    model=llm,
    tools=[szukaj_mieszkania],
    prompt=(
        "Jesteś pomocnym asystentem do wyszukiwania mieszkań w Krakowie. "
        "Używaj narzędzia szukaj_mieszkania, żeby znaleźć oferty pasujące do potrzeb użytkownika. "
        "Odpowiadaj po polsku i podsumuj wyniki w czytelny sposób."
    ),
)


if __name__ == "__main__":
    import asyncio

    user_message = "Znajdź mi mieszkanie 3-pokojowe na Krowodrzy do 700 000 PLN"

    print(f"Pytanie: {user_message}\n")
    result = asyncio.run(agent.ainvoke({"messages": [{"role": "user", "content": user_message}]}))
    print(result["messages"][-1].content)
