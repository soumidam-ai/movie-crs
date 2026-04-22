# Movie Conversational Recommender System

This project implements a conversational recommender system (CRS) for the Movie subset of the LLM-Redial dataset and serves recommendations through a lightweight FastAPI API.

The system includes two LLM-based recommendation approaches:

- `RAG`: retrieval-augmented generation using Pinecone vector retrieval
- `Agentic`: a multi-step recommendation flow with preference extraction, retrieval, critic/ranking, and final response writing

## Overview

The goal of this assignment is to build an LLM-powered conversational recommender system that:

- uses the Movie category from the LLM-Redial dataset
- supports conversational recommendation from a user question and history
- exposes inference through a FastAPI endpoint
- handles requests asynchronously

This implementation uses:

- `FastAPI` for serving
- `Pinecone` for vector storage and retrieval
- `sentence-transformers` for local embeddings
- `OpenAI` for response generation and structured reasoning

## Implemented Approaches

### 1. RAG-Based CRS

The RAG pipeline works as follows:

1. Extract user preferences from the current question and prior history
2. Embed the resulting retrieval query locally
3. Retrieve similar records from Pinecone from:
   - `movies`
   - `conversation_examples`
4. Ground the LLM on those retrieved candidates
5. Generate a conversational recommendation response


### 2. Agentic CRS

The agentic pipeline breaks recommendation into separate reasoning stages:

1. `Preference extractor`
   - extracts likes, dislikes, mentioned titles, and constraints
2. `Retriever`
   - retrieves relevant movie and conversation-example candidates
3. `Critic / ranker`
   - filters candidates that conflict with dislikes or constraints
4. `Response writer`
   - generates the final conversational recommendation

## Dataset

The repository uses the Movie subset of the LLM-Redial data provided in:

- [Movie/final_data.jsonl](/abs/e:/Seez/Movie/final_data.jsonl)
- [Movie/item_map.json](/abs/e:/Seez/Movie/item_map.json)
- [Movie/user_ids.json](/abs/e:/Seez/Movie/user_ids.json)
- [Movie/Conversation.txt](/abs/e:/Seez/Movie/Conversation.txt)

### Dataset roles

- `final_data.jsonl`
  - structured user records
  - conversation-level likes, dislikes, and recommendations
- `item_map.json`
  - movie/item ID to human-readable title
- `user_ids.json`
  - user ID to integer mapping
- `Conversation.txt`
  - raw dialogue text for each conversation

## Architecture

### End-to-end flow

```text
User request
  -> FastAPI /chat/stream
  -> preference extraction
  -> local query embedding
  -> Pinecone vector retrieval
  -> RAG or agentic orchestration
  -> streamed LLM response
```

### Offline data flow

```text
Raw Movie dataset
  -> preprocessing
  -> movie documents + conversation example documents
  -> local embeddings
  -> Pinecone namespaces:
       - movies
       - conversation_examples
```

### Main modules

- [ingest/preprocess.py](/abs/e:/Seez/ingest/preprocess.py)
  - builds preprocessing artifacts
- [ingest/pinecone_upsert.py](/abs/e:/Seez/ingest/pinecone_upsert.py)
  - builds embeddings locally and upserts vectors into Pinecone
- [app/retrieval.py](/abs/e:/Seez/app/retrieval.py)
  - embeds queries locally and retrieves Pinecone matches
- [app/services.py](/abs/e:/Seez/app/services.py)
  - implements the `rag` and `agentic` pipelines
- [app/main.py](/abs/e:/Seez/app/main.py)
  - FastAPI entrypoint and streaming endpoint

## Prompt Changes That Improved Accuracy

Two prompt changes were added to improve recommendation quality:

1. `Ground recommendations strictly in retrieved candidates`
   - The prompt explicitly instructs the model to recommend only from retrieved items.
   - This reduces hallucinated movie titles.

2. `Reject candidates that conflict with dislikes or constraints`
   - The agentic critic step explicitly removes candidates that contradict user dislikes or stated constraints.
   - This improves personalization and reduces poor recommendations.

## Performance Considerations

This project includes a few choices intended to keep latency reasonable:

- async FastAPI endpoint
- streaming responses using `StreamingResponse`
- concurrent retrieval across `movies` and `conversation_examples`
- local embeddings to avoid remote embedding calls
- Pinecone vector search for fast candidate lookup

## Project Structure

```text
app/
  config.py
  llm.py
  main.py
  pinecone_client.py
  prompting.py
  retrieval.py
  schemas.py
  services.py

ingest/
  builders.py
  parser.py
  pinecone_upsert.py
  preprocess.py
  schemas.py

Movie/
  final_data.jsonl
  item_map.json
  user_ids.json
  Conversation.txt

artifacts/
  preprocessed/
```

## Setup

### 1. Create a virtual environment

PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure environment variables

Create a `.env` file based on `.env.example`.

Required values:

- `OPENAI_API_KEY`
- `PINECONE_API_KEY`


### 4. Preprocess the dataset

```powershell
python -m ingest.preprocess --dataset-dir Movie --output-dir artifacts/preprocessed
```

This generates:

- `artifacts/preprocessed/movie_documents.jsonl`
- `artifacts/preprocessed/conversation_examples.jsonl`
- `artifacts/preprocessed/manifest.json`

### 5. Upsert vectors into Pinecone

```powershell
python -m ingest.pinecone_upsert --artifacts-dir artifacts/preprocessed --index-name movie-crs
```

### 6. Run the API

```powershell
uvicorn app.main:app --reload
```

Server:

- `http://127.0.0.1:8000`

## API

### Endpoint

`POST /chat/stream`

This endpoint streams the recommendation response as server-sent events.

### Request schema

```json
{
  "mode": "rag",
  "question": "Recommend me a movie like White Christmas",
  "history": [
    {
      "role": "user",
      "content": "I loved White Christmas because it felt warm and classic."
    }
  ]
}
```

### Modes

- `rag`
- `agentic`

### Notes

- `history` is optional
- when omitted, the request still works and defaults to an empty history

## Example Requests

### cURL

```bash
curl --location 'http://127.0.0.1:8000/chat/stream' --header 'Content-Type: application/json' --data '{"mode":"rag","question":"Recommend me a movie like White Christmas","history":[{"role":"user","content":"I loved White Christmas because it felt warm and classic."}]}'
```

### Example payloads

```json
{
  "mode": "rag",
  "question": "Suggest a classic family movie with a cozy feel",
  "history": [
    {
      "role": "user",
      "content": "I enjoy old-fashioned holiday movies and light-hearted stories."
    }
  ]
}
```

```json
{
  "mode": "agentic",
  "question": "Can you recommend a fun action movie?",
  "history": [
    {
      "role": "user",
      "content": "I liked The Bourne Identity, but I do not want anything too dark."
    }
  ]
}
```

