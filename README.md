# 🤖 Fluid AI Enterprise Knowledge Assistant

A **production-ready AI enterprise assistant** built with **FastAPI + RAG + GPT-4o-mini**.
Answers questions from the Fluid AI company knowledge base, creates IT support tickets, generates company reports, and retrieves contact information — all grounded in verified PDF documents.

---

## ✨ Features

| Feature | Description |
|---|---|
| **RAG-powered Q&A** | Answers from Fluid AI PDF knowledge base — no hallucinations |
| **Ticket Creation** | Detects intent → creates support ticket → stores in `tickets.json` |
| **Company Report** | Generates structured overview: founders, industries, deployments |
| **Contact Info** | Extracts address, phone, email, website, demo link from PDF |
| **Conversation Memory** | Per-session history for follow-up questions |
| **RAG Comparison** | Side-by-side demo of answers with vs without RAG |
| **Full Validation** | Pydantic v2 request validation + friendly error messages |

---

## 🏗️ Architecture

```
User Request (POST /ask)
       │
       ▼
   FastAPI app.py
       │
       ├── Intent Detection (services/intent_service.py)
       │         │
       │    ┌────┴───────────────────────────────────┐
       │    │                                         │
       ▼    ▼                                         ▼
  Ticket  Report/Contact                       General Q&A
  Service   Service                               │
  (JSON)  (Multi-query RAG)              ┌────────┴────────┐
                │                        │                 │
                ▼                        ▼                 ▼
          Retriever                 FAISS Search      sentence-transformers
       (rag/retriever.py)         (rag/vector_store)  (all-MiniLM-L6-v2)
                │                        │
                └──────────┬─────────────┘
                           ▼
                    Top 3 Chunks
                           │
                           ▼
                   LLM Service
               (GPT-4o-mini via OpenAI)
                           │
                           ▼
                 Grounded Answer Response
```

---

## 📁 Project Structure

```
fluid-ai-assistant/
├── app.py                         # FastAPI app — 8 endpoints, routing, session memory
├── requirements.txt               # Python dependencies
├── .env.example                   # Environment variable template
├── README.md                      # This file
│
├── knowledge/
│   └── Fluid_AI_Knowledge_Base.pdf   # ← Company knowledge source
│
├── rag/
│   ├── __init__.py
│   ├── build_index.py             # PDF → chunks → FAISS index (runs at startup)
│   ├── vector_store.py            # FAISSVectorStore wrapper (cosine similarity)
│   └── retriever.py               # Retriever class (embed query → top-k chunks)
│
├── services/
│   ├── __init__.py
│   ├── intent_service.py          # Regex intent detection (4 intents)
│   ├── ticket_service.py          # Ticket CRUD with tickets.json
│   ├── report_service.py          # Company report + contact info via multi-query RAG
│   └── llm_service.py             # OpenAI GPT-4o-mini service
│
├── models/
│   ├── __init__.py
│   └── request_models.py          # Pydantic v2 request/response schemas
│
└── data/
    ├── tickets.json               # Persistent ticket storage
    ├── faiss_index.bin            # Auto-generated FAISS index (after first run)
    └── chunks.json                # Auto-generated text chunks (after first run)
```

---

## ⚡ Quick Start

### Prerequisites
- Python 3.10+
- OpenAI API key → https://platform.openai.com/api-keys

### 1. Set Up Virtual Environment

```bash
cd fluid-ai-assistant

python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

> **Note:** `sentence-transformers` downloads the `all-MiniLM-L6-v2` model (~80 MB) on first run. The FAISS index is also built from the PDF on first startup (~30–60 seconds). Subsequent startups are instant.

### 3. Configure Environment

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=sk-your-key-here
```

### 4. Start the Server

```bash
python app.py
```

The API will be available at: **http://localhost:8000**
Interactive Swagger docs: **http://localhost:8000/docs**

---

## 🔌 API Reference

### `POST /ask` — Main Endpoint

The unified endpoint for all queries and actions.

**Request:**
```json
{
  "question": "string (3–2000 chars)",
  "session_id": "optional-string-for-memory"
}
```

**Q&A Response:**
```json
{
  "status": "success",
  "action": "answer",
  "session_id": "abc-123",
  "answer": "Fluid AI was founded by Abhinav Aggarwal...",
  "chunks_retrieved": 3,
  "processing_time_ms": 1240.5
}
```

**Ticket Response:**
```json
{
  "status": "success",
  "action": "create_ticket",
  "session_id": "abc-123",
  "answer": "Your support ticket has been created successfully...",
  "ticket_id": "TKT-1001",
  "ticket_status": "OPEN",
  "message": "Ticket created successfully",
  "ticket_details": {
    "ticket_id": "TKT-1001",
    "status": "OPEN",
    "issue": "Enterprise demo request",
    "priority": "LOW",
    "created_at": "2025-01-15T10:30:00Z"
  }
}
```

**Report Response:**
```json
{
  "status": "success",
  "action": "generate_report",
  "session_id": "abc-123",
  "answer": "## 1. Company Overview\n\nFluid AI is...",
  "report": "## 1. Company Overview\n\n...",
  "chunks_retrieved": 12
}
```

---

## 🧪 cURL Examples

### 1. Company Q&A
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who founded Fluid AI?"}'
```

### 2. Create Support Ticket
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Create a support ticket for enterprise demo request"}'
```

### 3. Generate Company Report
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Generate company overview report"}'
```

### 4. Get Contact Information
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is Fluid AI contact information?"}'
```

### 5. Deployment Models (RAG Q&A)
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What deployment models are supported?"}'
```

### 6. Conversation Memory (Multi-turn)
```bash
# First turn
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "Who founded Fluid AI?", "session_id": "my-session-1"}'

# Follow-up (uses conversation history)
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What did they build?", "session_id": "my-session-1"}'
```

### 7. RAG vs No-RAG Comparison (Engineering Demo)
```bash
curl -X POST http://localhost:8000/compare \
  -H "Content-Type: application/json" \
  -d '{"question": "What industries does Fluid AI serve?"}'
```

### 8. List All Tickets
```bash
curl http://localhost:8000/tickets
```

### 9. Health Check
```bash
curl http://localhost:8000/health
```

### 10. Error — Empty Question
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "   "}'
# Returns HTTP 422 with validation error
```

---

## 🧠 Engineering Improvement: RAG vs No-RAG

> **Use the `/compare` endpoint to see this live.**

### Without RAG (❌ Prone to Hallucination)

```
Question: "Who founded Fluid AI?"

LLM Answer (no context):
"Fluid AI was founded in 2015 by John Smith and Jane Doe, 
who previously worked at Google and Microsoft..."
→ HALLUCINATED — the LLM doesn't know Fluid AI specifics.
```

### With RAG (✅ Grounded and Accurate)

```
Question: "Who founded Fluid AI?"

Step 1: Retrieve top 3 chunks from Fluid_AI_Knowledge_Base.pdf
Step 2: Pass chunks as context to GPT-4o-mini
Step 3: LLM answers ONLY from context

LLM Answer (with RAG):
"According to the Fluid AI knowledge base, Fluid AI was founded by..."
→ ACCURATE — grounded in the actual company documents.
```

### How RAG Reduces Hallucinations

| Aspect | Without RAG | With RAG |
|---|---|---|
| Knowledge source | LLM training data | Company PDF documents |
| Accuracy for company-specific data | Low (hallucination risk) | High (grounded) |
| Updatability | Requires model retraining | Just add/update PDF |
| Transparency | Black box | Shows retrieved chunks |

---

## ⚙️ Configuration

| Variable | Required | Default | Description |
|---|---|---|---|
| `OPENAI_API_KEY` | ✅ Yes | — | OpenAI API key for GPT-4o-mini |
| `DEBUG` | ❌ No | `false` | Show error details in responses |

### RAG Tuning (`rag/build_index.py`)

| Constant | Default | Effect |
|---|---|---|
| `CHUNK_SIZE` | `500` chars | Larger = more context per chunk, less precision |
| `CHUNK_OVERLAP` | `100` chars | Larger = better cross-chunk continuity |
| `MIN_CHUNK_LEN` | `60` chars | Filters out header/footer noise |

### Retrieval Tuning (`rag/retriever.py`, `app.py`)
- `top_k=3` — number of chunks retrieved per query (increase for more context)

---

## ➕ Adding New Documents

1. Add `.pdf` or convert to text and add to `knowledge/`
2. Update `build_index.py` to process additional files (or just restart — it reads the PDF)
3. Restart the server; the index rebuilds automatically if `data/faiss_index.bin` is missing
4. To force rebuild: delete `data/faiss_index.bin` and `data/chunks.json`

---

## 🔒 Security Best Practices

- Never commit `.env` to version control → add `.env` to `.gitignore`
- Restrict CORS `allow_origins` in `app.py` for production deployments
- Use an API gateway / nginx reverse proxy in front of uvicorn in production
- Rotate your OpenAI API key periodically
- Set `DEBUG=false` in production

---

## 🐛 Troubleshooting

**`OPENAI_API_KEY` not set error on startup**
→ Create `.env` from `.env.example` and add your API key.

**`FileNotFoundError: Fluid_AI_Knowledge_Base.pdf`**
→ Ensure the PDF is at `knowledge/Fluid_AI_Knowledge_Base.pdf`.

**Slow first startup (~60 seconds)**
→ Normal — downloading `all-MiniLM-L6-v2` model and building FAISS index. Subsequent starts are instant.

**"Information not found in enterprise knowledge base"**
→ The PDF may not contain the answer, or try rephrasing the question.

**Ticket not saved**
→ Ensure `data/` directory exists and is writable. It's auto-created by the service.

---

## 📦 Key Dependencies

| Package | Version | Purpose |
|---|---|---|
| `fastapi` | ≥0.110 | Web framework |
| `uvicorn` | ≥0.29 | ASGI server |
| `openai` | ≥1.30 | GPT-4o-mini API client |
| `sentence-transformers` | ≥2.7 | Local `all-MiniLM-L6-v2` embeddings |
| `faiss-cpu` | ≥1.8 | Vector similarity search |
| `pypdf` | ≥4.0 | PDF text extraction |
| `pydantic` | ≥2.7 | Request/response validation |
| `python-dotenv` | ≥1.0 | Environment variable loading |

---

## 📄 License

MIT License — Fluid AI Enterprise Use.
