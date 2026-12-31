"""
Programs 14, 15 and 16 combined (CO3)
14: Load, clean, add metadata, chunk with overlap, store in MongoDB
15: Index embeddings in Chroma, measure HNSW recall against latency
16: Measure Hit Rate@k and MRR, choose chunk size and k by measurement

Install : pip install pymongo chromadb sentence-transformers numpy
Needs   : MongoDB running on localhost:27017
Run     : python rag_lab_14_15_16.py
"""
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import chromadb
import numpy as np
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer

MONGO_URI = "mongodb://localhost:27017"
DATA_DIR = Path("docs")
CHUNK_SIZES = [20, 40, 80]      # words per chunk
OVERLAP_RATIO = 0.25            # 25% overlap between neighbouring chunks
K_VALUES = [1, 3, 5]

SAMPLES = {
    "python": "Python is a high level programming language created by Guido van Rossum. "
              "It was first released in 1991. Python uses indentation to define code blocks. "
              "It supports object oriented, procedural and functional programming styles.",
    "mongodb": "MongoDB is a document oriented NoSQL database. It stores records as BSON documents "
               "inside collections. MongoDB scales horizontally using sharding. "
               "Replica sets provide high availability through automatic failover.",
    "chroma": "Chroma is an open source vector database for AI applications. It stores embeddings "
              "together with documents and metadata. Chroma uses an HNSW index for approximate "
              "nearest neighbour search.",
    "hnsw": "HNSW stands for Hierarchical Navigable Small World. It is a graph based index with "
            "several layers. The parameter M controls the number of links per node. A larger "
            "ef search value improves recall but increases query latency.",
    "rag": "Retrieval augmented generation combines a retriever with a large language model. "
           "Relevant chunks are fetched and added to the prompt. This reduces hallucination and "
           "lets the model answer from private data.",
    "token": "Tokenization splits text into smaller units called tokens. Byte pair encoding merges "
             "the most frequent symbol pairs. Subword tokens help models handle rare words.",
    "attention": "The transformer architecture was introduced in 2017. Self attention lets every "
                 "token look at every other token. Multi head attention learns different kinds of "
                 "relationships in parallel.",
    "metrics": "Hit rate is the fraction of queries with at least one relevant result in the top k. "
               "Mean reciprocal rank averages the inverse rank of the first relevant result.",
}

# (question, document that answers it, phrase the retrieved chunk must contain)
QUERIES = [
    ("Who created Python?", "python", "Guido van Rossum"),
    ("When was Python first released?", "python", "1991"),
    ("How does MongoDB scale horizontally?", "mongodb", "sharding"),
    ("What gives MongoDB high availability?", "mongodb", "automatic failover"),
    ("Which index does Chroma use for search?", "chroma", "HNSW index"),
    ("What does the parameter M control in HNSW?", "hnsw", "links per node"),
    ("What is the effect of a larger ef search?", "hnsw", "improves recall"),
    ("How does RAG reduce hallucination?", "rag", "reduces hallucination"),
    ("How does byte pair encoding work?", "token", "frequent symbol pairs"),
    ("When was the transformer introduced?", "attention", "2017"),
    ("What does self attention do?", "attention", "every other token"),
    ("What is mean reciprocal rank?", "metrics", "inverse rank"),
]


# ---------------- Program 14: ingestion pipeline ----------------
def load_documents():
    """Load .txt files from docs/; create sample files if the folder has none."""
    DATA_DIR.mkdir(exist_ok=True)
    if not list(DATA_DIR.glob("*.txt")):
        for name, text in SAMPLES.items():
            (DATA_DIR / f"{name}.txt").write_text(text, encoding="utf-8")
    return [{"doc_id": p.stem, "source": str(p), "text": p.read_text(encoding="utf-8")}
            for p in sorted(DATA_DIR.glob("*.txt"))]


def clean(text):
    text = re.sub(r"<[^>]+>", " ", text)        # HTML tags
    text = re.sub(r"https?://\S+", " ", text)   # URLs
    return re.sub(r"\s+", " ", text).strip()    # extra whitespace


def chunk(text, size, overlap):
    words, step, chunks = text.split(), size - overlap, []
    for start in range(0, len(words), step):
        chunks.append(" ".join(words[start:start + size]))
        if start + size >= len(words):
            break
    return chunks


def ingest(db):
    db.documents.drop()
    db.chunks.drop()
    for d in load_documents():
        d["text"] = clean(d["text"])
        d["metadata"] = {"source": d["source"], "word_count": len(d["text"].split()),
                         "ingested_at": datetime.now(timezone.utc)}
        db.documents.insert_one(d)

    for size in CHUNK_SIZES:
        overlap = int(size * OVERLAP_RATIO)
        for d in db.documents.find():
            for i, piece in enumerate(chunk(d["text"], size, overlap)):
                db.chunks.insert_one({
                    "_id": f"{d['doc_id']}_{size}_{i}", "doc_id": d["doc_id"],
                    "chunk_size": size, "overlap": overlap, "chunk_no": i,
                    "source": d["source"], "text": piece})
        print(f"chunk size {size:3d}: {db.chunks.count_documents({'chunk_size': size})} chunks")


# ---------------- Program 15: Chroma index, recall vs latency ----------------
def build_collection(client, name, ids, vectors, metadatas=None, **hnsw):
    if name in [c.name for c in client.list_collections()]:
        client.delete_collection(name)
    col = client.create_collection(name, configuration={"hnsw": {"space": "cosine", **hnsw}},
                                   embedding_function=None)
    for i in range(0, len(ids), 5000):
        col.add(ids=ids[i:i + 5000], embeddings=vectors[i:i + 5000].tolist(),
                metadatas=metadatas[i:i + 5000] if metadatas else None)
    return col


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def hnsw_benchmark(client, n=20000, dim=128, n_queries=100, k=10):
    """A few chunks always give recall 1.0, so synthetic vectors are used here."""
    rng = np.random.default_rng(42)
    data = unit(rng.standard_normal((n, dim)).astype(np.float32))
    queries = unit(rng.standard_normal((n_queries, dim)).astype(np.float32))
    ids = [str(i) for i in range(n)]

    # exact (brute force) neighbours = ground truth
    t = time.perf_counter()
    exact = [set(np.argsort(-(data @ q))[:k]) for q in queries]
    print(f"\nExact search: {(time.perf_counter() - t) * 1000 / n_queries:.2f} ms/query")
    print(f"{'ef_search':>9} {'recall@10':>10} {'ms/query':>9}")

    for ef in [10, 50, 100, 200, 400]:
        col = build_collection(client, f"bench_{ef}", ids, data,
                               ef_search=ef, ef_construction=100, max_neighbors=16)
        col.query(query_embeddings=queries[:1].tolist(), n_results=k)   # warm up
        hits, elapsed = 0, 0.0
        for q, truth in zip(queries, exact):
            t = time.perf_counter()
            res = col.query(query_embeddings=[q.tolist()], n_results=k, include=[])
            elapsed += time.perf_counter() - t
            hits += len(truth & {int(i) for i in res["ids"][0]})
        print(f"{ef:>9} {hits / (k * n_queries):>10.3f} {elapsed * 1000 / n_queries:>9.2f}")
        client.delete_collection(col.name)


# ---------------- Program 16: Hit Rate@k, MRR, best settings ----------------
def evaluate(db, client, model):
    q_vecs = model.encode([q for q, _, _ in QUERIES], normalize_embeddings=True)
    results = []
    print(f"\n{'size':>5} {'k':>3} {'HitRate@k':>10} {'MRR@k':>7}")

    for size in CHUNK_SIZES:
        rows = list(db.chunks.find({"chunk_size": size}))
        texts = {r["_id"]: r for r in rows}
        vecs = model.encode([r["text"] for r in rows], normalize_embeddings=True)
        col = build_collection(client, f"chunks_{size}", [r["_id"] for r in rows],
                               np.asarray(vecs), [{"doc_id": r["doc_id"]} for r in rows])

        found = col.query(query_embeddings=np.asarray(q_vecs).tolist(),
                          n_results=min(max(K_VALUES), len(rows)))["ids"]
        ranks = []      # rank of the first relevant chunk, None if not retrieved
        for (_, doc_id, phrase), ids in zip(QUERIES, found):
            ranks.append(next(
                (pos for pos, i in enumerate(ids, 1)
                 if texts[i]["doc_id"] == doc_id and phrase.lower() in texts[i]["text"].lower()),
                None))

        for k in K_VALUES:
            hit = sum(r is not None and r <= k for r in ranks) / len(ranks)
            mrr = sum(1 / r for r in ranks if r is not None and r <= k) / len(ranks)
            results.append((hit, mrr, size, k))
            print(f"{size:>5} {k:>3} {hit:>10.3f} {mrr:>7.3f}")

    # highest hit rate, then highest MRR, then the least text sent to the LLM
    hit, mrr, size, k = max(results, key=lambda r: (r[0], r[1], -r[2] * r[3]))
    print(f"\nBest: chunk size = {size}, k = {k}  (Hit Rate = {hit:.3f}, MRR = {mrr:.3f})")


def main():
    mongo = MongoClient(MONGO_URI, serverSelectionTimeoutMS=3000)
    mongo.admin.command("ping")     # fails early if MongoDB is not running
    db = mongo["rag_lab"]
    chroma = chromadb.PersistentClient(path="chroma_store")

    print("=== 14. Ingestion ===")
    ingest(db)
    print("\n=== 15. HNSW recall vs latency ===")
    hnsw_benchmark(chroma)
    print("\n=== 16. Retrieval evaluation ===")
    evaluate(db, chroma, SentenceTransformer("all-MiniLM-L6-v2"))


if __name__ == "__main__":
    main()
