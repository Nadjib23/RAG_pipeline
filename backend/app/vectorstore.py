from qdrant_client import QdrantClient
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from app.config import settings
import logging
from app.models import dense_embeddings, sparse_embeddings

logger = logging.getLogger(__name__)


qdrant_client = QdrantClient(url=settings.QDRANT_URL)

try:

    vector_store = QdrantVectorStore(
        client=qdrant_client,
        collection_name=settings.QDRANT_COLLECTION,
        embedding=dense_embeddings,
        sparse_embedding=sparse_embeddings,
        retrieval_mode=RetrievalMode.HYBRID,
    )
except Exception:
    logger.exception("Failed to initialize Qdrant vector store")
    raise