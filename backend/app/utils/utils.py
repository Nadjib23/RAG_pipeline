from langchain_core.documents.base import Document
import os
import shutil
from fastapi import UploadFile, HTTPException, status
from uuid import uuid4
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter
import logging
from langchain_qdrant import QdrantVectorStore, RetrievalMode
from app.models import dense_embeddings, sparse_embeddings, reranker, llm
from langchain_core.documents import Document
from app.config import settings
from langchain_community.document_loaders import PyPDFLoader
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
import re
from langchain_core.prompts import ChatPromptTemplate
import time
from app.vectorstore import vector_store




logger = logging.getLogger(__name__)


BASE_DIR = Path(__file__).resolve().parents[2]  # backend/
UPLOADS_FOLDER = BASE_DIR / "uploads"

def clean_pdf_text(text: str) -> str:
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text) 
    return text.strip()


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

    loader = PyPDFLoader(filepath)

    logger.debug('Started extracting text page by page from the pdf')
    raw_pages = loader.load()
    logger.debug('Successfuly extracted text from pdf')

    for page in raw_pages:
        page.page_content = clean_pdf_text(page.page_content)
    
    logger.debug("Starting chunking using RecursiveCharacterTextSplitter ...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=900, chunk_overlap=150)
    chunks = text_splitter.split_documents(raw_pages)
    logger.debug("Chunking done")


    for idx, chunk in enumerate[Document](chunks):
        chunk.metadata["document_id"]= document_id
        chunk.metadata["source"]= filename
        chunk.metadata["chunk_index"]= idx

    return chunks

def embed_document(chunks: list[str]) -> list[list[float]]:   

    pass

def save_to_vectorstore(docs: list[Document]) -> None:

    ids = [str(uuid4()) for _ in docs]
    
    try :
        QdrantVectorStore.from_documents(
            docs,
            embedding=dense_embeddings,
            sparse_embedding=sparse_embeddings,
            retrieval_mode=RetrievalMode.HYBRID,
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


'''
    The retrieval is meant to be built through multiple ways

    - simple retrievak with similarity search
    - retrieval with metadata filtering
    - Hybrid retrieval with Embedding + BM25

'''

def simple_retrieve (query: str, metadata: dict = None, k=4) -> list[Document]:
    
    '''
    This is a simple retrieval with only similarity search on embedding (dense embeddings) and metadata

    This method uses as input:
        - Query : The user's query
        - metadata : A set of metadata
    '''

    # Retrieval using embedding (dense)
    
    must_conditions = [
        FieldCondition(key=key, match=MatchValue(value=val))
        for key, val in metadata.items()
    ] if metadata else None

    metadata_filters = Filter(must=must_conditions) if must_conditions else None
        
    try:

        retriever = vector_store.as_retriever(
            search_kwargs={
                "k":k,
                "filter": metadata_filters
            }
        )
        docs = retriever.invoke(query)

    except Exception as e:
        logger.error("Qdrant search failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vector store is unavailable.",
        ) from e

    
    return docs


def hybrid_retrieve(query : str, metadata : dict = None, retrieval_mode = RetrievalMode.HYBRID, K_before_rerank:int = 20, K_after_rerank:int = 5) -> list[Document]:

    '''
    This is a hybrid retrieval meant to use dense and sparse vectors for similarity (with bm25)

    This method uses as input:
        - Query : The user's query
        - metadata : A set of metadata
    '''

    must_conditions = [
        FieldCondition(key=key, match=MatchValue(value=val))
        for key, val in metadata.items()
    ] if metadata else None

    metadata_filters = Filter(must=must_conditions) if must_conditions else None

    try:
        retriever = vector_store.as_retriever(
            search_kwargs={"k": K_before_rerank, "filter": metadata_filters}
        )
        docs = retriever.invoke(query)
    except Exception as e:
        logger.error("Qdrant search failed: %s", e)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vector store is unavailable.",
        ) from e


    reranked_docs = reranking(query, docs)[:K_after_rerank]

    final_docs = [doc for _,_,doc in reranked_docs]

    return final_docs

def reranking(query:str, docs:list[Document]) -> list[tuple[float, float, Document]]:

    pairs = [
        [query, doc.page_content]
    for doc in docs
    ]

    scores = reranker.predict(pairs)

    ranked = sorted(
        zip(docs, scores),
        key = lambda x:x[1],
        reverse = True
    )

    ranked_docs = [(rank, score, doc) for rank, (doc, score) in enumerate(ranked, start=1)]


    return ranked_docs



def chat(query:str, metadata : dict =None) -> str:
    t0 = time.perf_counter()

    
    SYSTEM_PROMPT = """
        You are a question-answering assistant.

        Answer the user's question using ONLY the information provided in the context.

        Rules:
        - Do not use outside knowledge.
        - Do not invent or infer facts that are not supported by the context.
        - If the answer cannot be found in the context, say:
        "I don't have enough information in the provided documents to answer this question."
        - When possible, cite the relevant source or page from the provided metadata.
    """

    USER_PROMPT = """
        Context:
        {context}

        Question:
        {question}
    """

    prompt = ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", USER_PROMPT)
    ])


    docs = hybrid_retrieve(query, metadata=metadata)
    t_retrieve = time.perf_counter()

    context = "\n\n".join(
        doc.page_content
        for doc in docs
    )
    sources = "\n".join(list(set(doc.metadata['source'] for doc in docs)))

    response = llm.invoke(
        prompt.format_messages(
            context=context,
            question=query
        )
    )
    t_llm = time.perf_counter()

    return {
        'response' : response,
        'answer': response.content,
        'sources': sources,
        "timings_ms": {
            "retrieve_rerank": (t_retrieve - t0) * 1000,
            "llm": (t_llm - t_retrieve) * 1000,
            "total": (t_llm - t0) * 1000,
        },
    }