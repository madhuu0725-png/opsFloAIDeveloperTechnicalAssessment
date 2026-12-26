"""Loads documents, embeds chunks (all-MiniLM-L6-v2) and stores them in ChromaDB."""
from pathlib import Path

import chromadb

from chunking import chunk_text

ROOT = Path(__file__).parent


def build_store(embedding_function=None):
    client = chromadb.PersistentClient(path=str(ROOT / "vector_db"))
    try:
        client.delete_collection("maintenance")  # rebuild so edits are picked up
    except Exception:
        pass
    options = {"name": "maintenance", "metadata": {"hnsw:space": "cosine"}}
    if embedding_function:
        options["embedding_function"] = embedding_function
    collection = client.create_collection(**options)
    for path in sorted((ROOT / "documents").glob("*.txt")):
        chunks = chunk_text(path.read_text(encoding="utf-8"))
        collection.add(ids=[f"{path.stem}-{i}" for i in range(len(chunks))], documents=chunks,
                       metadatas=[{"source": path.name}] * len(chunks))
    return collection


def retrieve(collection, question: str, k: int = 3, max_distance: float = 0.65):
    found = collection.query(query_texts=[question], n_results=k)
    return [{"source": meta["source"], "distance": round(dist, 3), "text": text}
            for text, meta, dist in zip(found["documents"][0], found["metadatas"][0],
                                        found["distances"][0]) if dist <= max_distance]
