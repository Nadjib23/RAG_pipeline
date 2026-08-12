from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse
from sentence_transformers import CrossEncoder


from app.config import settings

dense_embeddings = HuggingFaceEmbeddings(
    model_name=settings.DENSE_MBEDDING_MODEL
)

sparse_embeddings = FastEmbedSparse(
    model_name=settings.SPARSE_EMBEDDING_MODEL
)

reranker = CrossEncoder(
    model_name_or_path = settings.RERANKING_MODEL
)