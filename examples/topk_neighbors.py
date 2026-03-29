import numpy as np

import microvectordb


def main() -> None:
    dim = 16
    db = microvectordb.VectorDB(dim=dim)

    vectors = np.random.rand(200, dim).astype(np.float32)
    for vec in vectors:
        db.insert(vec.tolist())

    query = np.random.rand(dim).astype(np.float32).tolist()
    neighbors = db.search(query, k=3)
    print("Top-3 neighbor ids:", neighbors)


if __name__ == "__main__":
    main()
