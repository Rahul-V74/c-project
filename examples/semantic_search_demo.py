import sys
from typing import List

import microvectordb


def embed_sentences(sentences: List[str]):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise ImportError(
            "Install sentence-transformers for semantic search demo: "
            "pip install sentence-transformers"
        ) from exc

    model = SentenceTransformer("all-MiniLM-L6-v2")
    embeddings = model.encode(sentences, convert_to_numpy=True)
    return embeddings


def main() -> None:
    corpus = [
        "Neural networks are good at pattern recognition.",
        "The quick brown fox jumps over the lazy dog.",
        "Vector databases enable semantic search.",
        "HNSW graphs are efficient for approximate nearest neighbors.",
        "Cats are curious animals.",
        "The capital of France is Paris.",
        "Embedding models map text to vectors.",
        "Python is popular for data science.",
    ]

    embeddings = embed_sentences(corpus)
    dim = embeddings.shape[1]

    db = microvectordb.VectorDB(dim=dim)
    for vec in embeddings:
        db.insert(vec.astype("float32").tolist())

    print("Semantic search demo. Type a query and press Enter (Ctrl+C to exit).")
    while True:
        try:
            query = input("> ").strip()
        except KeyboardInterrupt:
            print("\nExiting.")
            break
        if not query:
            continue

        q_embed = embed_sentences([query])[0]
        neighbors = db.search(q_embed.astype("float32").tolist(), k=3)
        print("Top matches:")
        for rank, idx in enumerate(neighbors, start=1):
            print(f"{rank}. {corpus[idx]}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)
