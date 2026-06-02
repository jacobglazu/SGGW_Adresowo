import csv
import os
#from openai import OpenAI
from dotenv import load_dotenv
#from langchain_chroma import Chroma
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings

BASE_DIR = os.path.dirname(__file__)
load_dotenv(os.path.join(BASE_DIR, "env.txt"))

CSV_PATH = os.path.join(BASE_DIR, "ogloszenia_warszawa.csv")
CHROMA_PATH = os.path.join(BASE_DIR, "chroma_index")
COLLECTION_NAME = "ogloszenia"

TEXT_FIELDS = [
    "locality",
    "street",
    "owner_type",
]

META_FIELDS = [
    "url",
    "image_url",
    "price_total_zl",
    "price_sqm_zl",
    "rooms",
    "area",
    "locality",
    "street",
    "owner_type",
    "photo_count",
]


def load_documents_from_csv(path: str) -> list[Document]:
    docs = []
    with open(path, encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f)):
            parts = [row.get(f, "") or "" for f in TEXT_FIELDS]
            content = " | ".join(p for p in parts if p)
            metadata = {f: row.get(f, "") or "" for f in META_FIELDS}
            metadata["id"] = str(i)
            docs.append(Document(page_content=content, metadata=metadata))
    return docs


def build(force: bool = False) -> None:
    if os.path.exists(CHROMA_PATH) and not force:
        print(f"Indeks już istnieje: {CHROMA_PATH}  (użyj --force żeby przebudować)")
        return

    """api_key = os.getenv("OPENAI_API_KEY") or os.getenv("OPENAPI_KEY")
    if not api_key:
        raise RuntimeError("Brak OPENAI_API_KEY w środowisku lub pliku .env")"""

    #embeddings = OpenAIEmbeddings(model="text-embedding-nomic-embed-text-v1.5",
     #                             base_url="http://localhost:1234/v1", api_key="lm-studio")
    client = OpenAIEmbeddings(base_url="http://localhost:1234/v1", api_key="lm-studio", timeout=600)

    print("Ładowanie dokumentów z CSV…")
    docs = load_documents_from_csv(CSV_PATH)
    print(f"  załadowano {len(docs)} dokumentów")

    print("Tworzenie embeddingów i zapis do ChromaDB…")
    batch_size = 500
    vectorstore = None
    for start in range(0, len(docs), batch_size):
        batch = docs[start : start + batch_size]
        if vectorstore is None:
            vectorstore = Chroma.from_documents(
                batch,
                #embeddings,
                collection_name=COLLECTION_NAME,
                persist_directory=CHROMA_PATH,
            )
        else:
            vectorstore.add_documents(batch)
        print(f"  przetworzono {min(start + batch_size, len(docs))}/{len(docs)}")

    print(f"Indeks zapisany w: {CHROMA_PATH}")


if __name__ == "__main__":
    import sys

    build(force="--force" in sys.argv)