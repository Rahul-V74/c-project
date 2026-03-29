import logging
import sys
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel

try:
    from backend.dataset_loader import load_ag_news
    from backend.db_service import vector_db_service
    from backend.embedding_service import EmbeddingService
except ModuleNotFoundError:
    from dataset_loader import load_ag_news
    from db_service import vector_db_service
    from embedding_service import EmbeddingService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("microvectordb.api")

app = FastAPI(title="Micro VectorDB API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
_embedder: Optional[EmbeddingService] = None


@app.on_event("startup")
def check_cpp_engine() -> None:
    """
    Validate that the C++ engine binary is present and executable at startup.
    The server will refuse to start if the binary is missing or broken.
    There is NO Python fallback — the C++ engine is required.
    """
    try:
        vector_db_service._ensure_engine_available()
        logger.info("[ENGINE] ✓ Native C++ engine verified and ready at startup")
    except RuntimeError as exc:
        logger.error("[ENGINE] ✗ C++ engine unavailable — server cannot operate: %s", exc)
        # Exit early rather than silently falling back to Python
        sys.exit(1)


class SearchRequest(BaseModel):
    query: str
    k: int = 5


class SaveRequest(BaseModel):
    path: str


class LoadRequest(BaseModel):
    path: str


class DatasetLoadRequest(BaseModel):
    dataset: Optional[str] = "ag_news"
    limit: Optional[int] = 1000


def get_embedder() -> EmbeddingService:
    global _embedder
    if _embedder is None:
        logger.info("Initializing embedding model")
        _embedder = EmbeddingService()
    return _embedder


@app.exception_handler(RuntimeError)
async def handle_runtime_error(_, exc: RuntimeError):
    logger.exception("Runtime error: %s", exc)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(ValueError)
async def handle_value_error(_, exc: ValueError):
    logger.exception("Value error: %s", exc)
    return JSONResponse(status_code=400, content={"detail": str(exc)})


@app.exception_handler(Exception)
async def handle_unexpected_error(_, exc: Exception):
    logger.exception("Unexpected server error")
    return JSONResponse(status_code=500, content={"detail": f"Unexpected server error: {exc}"})


@app.get("/health")
def health():
    return {
        "status": "ok",
        "engine": "native_cpp",
        "loading": vector_db_service.loading,
        "number_of_vectors": vector_db_service.stats()["number_of_vectors"],
    }


@app.post("/dataset/load")
def load_dataset(request: DatasetLoadRequest):
    if request.dataset != "ag_news":
        raise HTTPException(status_code=400, detail="Only ag_news is supported in this demo")

    limit = request.limit or 1000
    logger.info("Loading dataset=%s limit=%s", request.dataset, limit)
    vector_db_service._loading = True
    try:
        texts, _ = load_ag_news(limit=limit)
        logger.info("Loaded %s texts from dataset; generating embeddings", len(texts))
        embeddings = get_embedder().embed_batch(texts)
        logger.info("Embeddings ready with shape=%s; building C++ vector index", embeddings.shape)
        vector_db_service.build_from_embeddings(texts, embeddings)
    finally:
        vector_db_service._loading = False

    return {
        "status": "loaded",
        "dataset": request.dataset,
        "samples": len(texts),
        "engine": "native_cpp",
    }


@app.post("/search")
def search(request: SearchRequest):
    stats = vector_db_service.stats()
    if stats["number_of_vectors"] == 0:
        raise HTTPException(
            status_code=409,
            detail="VectorDB is empty. Load the dataset or an index before searching.",
        )
    logger.info("[ENGINE] Search request k=%s query_length=%s", request.k, len(request.query))
    logger.info("[ENGINE] Query: %s", request.query)
    query_vec = get_embedder().embed(request.query)

    # search() always delegates to the C++ engine — no Python fallback exists
    results = vector_db_service.search(query_vec, request.k)
    return {"results": results, "engine": "native_cpp"}


@app.get("/stats")
def stats():
    s = vector_db_service.stats()
    s["engine"] = "native_cpp"
    return s


@app.post("/save")
def save(request: SaveRequest):
    logger.info("Saving index to %s", request.path)
    vector_db_service.save(request.path)
    return {"status": "saved", "path": request.path}


@app.post("/load")
def load(request: LoadRequest):
    logger.info("Loading index from %s", request.path)
    vector_db_service.load(request.path)
    return {"status": "loaded", "path": request.path}