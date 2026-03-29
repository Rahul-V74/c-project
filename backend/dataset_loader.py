import logging
from typing import List, Tuple

from datasets import load_dataset

logger = logging.getLogger("microvectordb.dataset_loader")


def load_ag_news(limit: int = 1000) -> Tuple[List[str], List[int]]:
    logger.info("Requesting ag_news dataset with limit=%s", limit)
    dataset = load_dataset("ag_news", split=f"train[:{limit}]")
    texts = []
    labels = []
    for item in dataset:
        texts.append(item["text"])
        labels.append(int(item["label"]))
    logger.info("Loaded %s ag_news rows", len(texts))
    return texts, labels


def load_imdb(limit: int = 1000) -> Tuple[List[str], List[int]]:
    logger.info("Requesting imdb dataset with limit=%s", limit)
    dataset = load_dataset("imdb", split=f"train[:{limit}]")
    texts = []
    labels = []
    for item in dataset:
        texts.append(item["text"])
        labels.append(int(item["label"]))
    logger.info("Loaded %s imdb rows", len(texts))
    return texts, labels
