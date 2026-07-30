from datetime import datetime, timezone
from uuid import uuid4
from app.utils.utils import save_document, chunk_document, save_to_vectorstore


from fastapi import APIRouter, File, UploadFile, HTTPException, status
from app.schemas.documents import DocumentOut


# fake for testing
DOCUMENTS: list[DocumentOut] = [
    DocumentOut(id=str(uuid4()), filename="test.pdf", status="ready", created_at=datetime.now(timezone.utc), file_path="test.pdf"),
    DocumentOut(id=str(uuid4()), filename="test2.pdf", status="ready", created_at=datetime.now(timezone.utc), file_path="test2.pdf"),
    DocumentOut(id=str(uuid4()), filename="test3.pdf", status="ready", created_at=datetime.now(timezone.utc), file_path="test3.pdf"),
]

router = APIRouter(prefix="/documents", tags=["documents"])

MAX_FILE_SIZE = 50 * 1024 * 1024 # 50MB


@router.get('', response_model=list[DocumentOut])
def list_documents():
    return DOCUMENTS


@router.post('', response_model=DocumentOut)
async def upload_document(file: UploadFile = File(...)):

    # Save document to disk
    if file.size is not None and file.size > MAX_FILE_SIZE:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail="File is too large. Maximum size is 50MB."
        )

    # Save document to disk
    doc_id, filename, filepath = save_document(file)

    # chunk & embed
    docs = chunk_document(doc_id, filename, filepath)
    
    # Save to vectorstore

    save_to_vectorstore(docs, doc_id)

    # create and return the document object
    doc = DocumentOut(
        id=doc_id,
        filename=filename or "unnamed",
        status = "ready",
        created_at=datetime.now(timezone.utc),
        file_path=filepath   # I should remove this after debugging
    )
    DOCUMENTS.append(doc)

    return doc

