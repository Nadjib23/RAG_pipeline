from langchain_huggingface import HuggingFaceEmbeddings
from langchain_qdrant import FastEmbedSparse
from sentence_transformers import CrossEncoder
from langchain_groq import ChatGroq
import os


from app.config import settings

dense_embeddings = HuggingFaceEmbeddings(
    model_name=settings.DENSE_EMBEDDING_MODEL
)

sparse_embeddings = FastEmbedSparse(
    model_name=settings.SPARSE_EMBEDDING_MODEL
)

reranker = CrossEncoder(
    model_name_or_path = settings.RERANKING_MODEL
)

llm = ChatGroq(
    model=settings.LLM_MODEL,
    api_key=os.getenv("GROQ_API_KEY"),
    temperature=0
)