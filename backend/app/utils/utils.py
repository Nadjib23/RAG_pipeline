from fileinput import filename
import os
import shutil
from fastapi import UploadFile, HTTPException, status
from uuid import uuid4
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
import logging
from sentence_transformers import SentenceTransformer
from langchain_qdrant import QdrantVectorStore
from app.models import embedding_model
from langchain_core.documents import Document
from app.config import settings



logger = logging.getLogger(__name__)


BASE_DIR = Path(__file__).resolve().parents[2]  # backend/
UPLOADS_FOLDER = BASE_DIR / "uploads"


def save_document(file: UploadFile) -> tuple[str, str, str]:

    doc_id = str(uuid4())
    filename = f"{doc_id}_{file.filename.replace(" ", "_")}"

    try:
        os.makedirs(UPLOADS_FOLDER, exist_ok=True)
        filepath = os.path.join(UPLOADS_FOLDER, filename)
        
        # Stream binaries chunk by chunk
        logger.info(f"Starting uploading {filename}")
        with open(filepath, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        logger.info(f'File : {filename} was successfully saved in {filepath}')
                
    except PermissionError as e:
        logger.error(f'error while uploading {filename}. Server permission error: Cannot write to storage.')
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Server permission error: Cannot write to storage."
        ) from e
        
    except OSError as e:
        logger.error(f'error while uploading {filename}. Disk storage error occurred')

        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Disk storage error occurred: {e}"
        ) from e
        
    return doc_id, filename, filepath




def chunk_document(document_id: str, filename:str, filepath: str) -> list[Document]: #list[str]

    reader = PdfReader(filepath)

    logger.debug('Started extracting text page by page from the pdf')
    document = ""
    for page in reader.pages:
        text = page.extract_text()
        if text:
            document += text + "\n"
    logger.debug('Successfuly extracted text from pdf')

    logger.debug("Starting chunking using RecursiveCharacterTextSplitter ...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=100, chunk_overlap=10)
    texts = text_splitter.split_text(document)
    logger.debug("Chunking done")

    # return document instead of chunks (Here texts mean chunks)
    docs = [
        Document(page_content=chunk,
            metadata={
                "document_id": document_id,
                "filename": filename,
                "chunk_index": idx,
                "source": filepath,
            },
        )
        for idx, chunk in enumerate(texts)
    ]

    return docs

def embed_document(chunks: list[str]) -> list[list[float]]:   

    pass

def save_to_vectorstore(docs: list[Document], document_id: str) -> None:

    ids = [str(uuid4()) for _ in docs]
    
    try :
        QdrantVectorStore.from_documents(
            docs,
            embedding_model,
            url=settings.QDRANT_URL,
            collection_name=settings.QDRANT_COLLECTION,
            ids = ids
        )
        logger.info("Stored %s chunks in Qdrant", len(docs))

    except Exception as e:
        logger.error("Failed to save to Qdrant: %s", e)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to save document to vector store.",
        ) from e

def retrieve (query: str, k=4):

    vector_store = QdrantVectorStore(
        url=settings.QDRANT_URL,
        collection_name=settings.QDRANT_COLLECTION,
        embedding=embedding_model,
    )
    
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )