import numpy as np

import microvectordb


def main() -> None:
    dim = 32
    db = microvectordb.VectorDB(dim=dim)

    for _ in range(100):
        db.insert(np.random.rand(dim).astype(np.float32).tolist())

    db.save("example_index.bin")
    print("Saved index to example_index.bin")

    db2 = microvectordb.VectorDB(dim=dim)
    db2.load("example_index.bin")

    query = np.random.rand(dim).astype(np.float32).tolist()
    neighbors = db2.search(query, k=5)
    print("Neighbors after reload:", neighbors)


if __name__ == "__main__":
    main()
