from pydantic_settings import BaseSettings
from dotenv import load_dotenv

load_dotenv(override=True)

class Settings(BaseSettings):
    QDRANT_URL: str
    QDRANT_COLLECTION : str
    DENSE_MBEDDING_MODEL: str
    SPARSE_EMBEDDING_MODEL : str
    RERANKING_MODEL : str

settings = Settings()