import numpy as np

import microvectordb


def main() -> None:
    dim = 128
    db = microvectordb.VectorDB(dim=dim)

    vector = np.random.rand(dim).astype(np.float32).tolist()
    db.insert(vector)

    query = np.random.rand(dim).astype(np.float32).tolist()
    neighbors = db.search(query, k=5)
    print("Neighbors:", neighbors)


if __name__ == "__main__":
    main()
