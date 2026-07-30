# RAG Pipeline

Complete advanced RAG pipeline 

## Stack
- Frontend: Next.js
- Backend: FastAPI
- Vector DB: Qdrant
- Embeddings: sentence-transformers / HuggingFace

## Prerequisites
- Python 3.13+
- uv
- Node.js + npm
- Docker Desktop

## Setup

### 1. Start Qdrant
docker compose up -d
# Dashboard: http://localhost:6333/dashboard

### 2. Backend
cd backend
# create .env from example (see Environment variables section)
uv sync
uv run uvicorn main:app --reload --port 8000
# Docs: http://127.0.0.1:8000/docs

### 3. Frontend
cd frontend
npm install
npm run dev
# App: http://localhost:3000

## Environment variables

### backend/env.example

QDRANT_URL=http://localhost:XXX
QDRANT_COLLECTION=docs
EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2



## API overview

### Backend
| Method | Path | Description |
|--------|------|-------------|
| GET | /health | Health check |
| GET/POST | /documents | List / upload PDF |
| GET/POST | /conversations | List / create chat |
| GET | /conversations/{id} | Get conversation |
| POST | /conversations/{id}/messages | Send message |


## ToDo
- [x] Document upload + chunk + Qdrant
- [ ] RAG answers in chat
- [ ] Frontend wired to API
- [ ] Auth


## NB
first run is slow because it's importing the embedding model fro HF