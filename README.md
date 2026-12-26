# Task 4: RAG Maintenance Assistant
Ingestion: documents → chunking → embeddings → ChromaDB.
Query: question → top 3 chunks (cosine distance ≤ 0.65) → LLM → grounded answer.

```
pip install -r requirements.txt
python main.py --demo        # saves evidence to logs/
python main.py "Why is the belt vibrating?"
```
The first run downloads the embedding model (about 80 MB). Retrieved chunks are printed and logged.
After running the demo, copy the output into `sample_outputs/`:
`python main.py --demo > sample_outputs/demo_output.txt`

Tune `max_distance` in `vector_store.py` if relevant chunks are dropped or unrelated ones pass.
