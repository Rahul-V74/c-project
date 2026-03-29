import numpy as np

import microvectordb


def main() -> None:
    dim = 64
    db = microvectordb.VectorDB(dim=dim)

    batch = np.random.rand(1000, dim).astype(np.float32)
    for vec in batch:
        db.insert(vec.tolist())

    query = np.random.rand(dim).astype(np.float32).tolist()
    neighbors = db.search(query, k=10)
    print("Top-10 neighbors:", neighbors)


if __name__ == "__main__":
    main()
