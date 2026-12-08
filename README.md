# MediTrace — Ambient Clinical Copilot with Real-Time Safety Verification

An AI-assisted clinical documentation and safety verification platform built with **LangGraph**, **FastAPI**, **Qdrant**, **Google Gemini**, **faster-whisper**, and **Streamlit**. MediTrace transforms raw patient-clinician consultation transcripts (or ambient audio recordings) into structured clinical extractions, evidence-grounded **SOAP notes**, and **real-time safety review flags** for human clinician verification.

> **Clinical Safety Notice:** MediTrace is an educational clinical documentation prototype. It does **not** autonomously diagnose, prescribe, or make treatment decisions. Every extracted clinical entity, draft SOAP note, and safety alert requires independent review by a qualified, licensed clinician. The absence of a safety flag must never be interpreted as confirmation that a patient or treatment plan is safe.

---

## Problem Statement

Clinicians spend a significant portion of their workday manually converting unstructured encounter conversations into Electronic Health Record (EHR) SOAP notes while simultaneously cross-checking allergies, active medications, contraindications, and clinical guidelines. Manual documentation increases burnout and creates risk of missed clinical details or medication safety oversights.

**MediTrace** addresses this workflow with a deterministic, auditable multi-stage AI pipeline:
- Separates **structured extraction**, **evidence retrieval**, **safety verification**, and **SOAP note generation** into isolated, testable LangGraph nodes.
- Preserves uncertainty and explicitly tracks **missing clinical information** rather than fabricating missing facts.
- Runs on-device speech-to-text via `faster-whisper` (with a deterministic mock engine available for offline testing and CI).

---

## Key Features

- **7-Stage LangGraph Clinical Workflow (`backend/workflows/clinical_graph.py`)**: Stateful orchestration across input validation, clinical extraction, retrieval query formulation, RAG reference lookup, safety verification, SOAP drafting, and response finalization.
- **Structured Clinical Information Extraction (`app/services/clinical_extraction.py`)**: Extracts chief complaints, symptoms, vitals, allergies, medication mentions (with status tracking), and missing clinical data into strict Pydantic v2 schemas.
- **RAG Clinical Evidence Retrieval (`app/services/retrieval_service.py` & `vector_store.py`)**: Uses Gemini embeddings and Qdrant vector search to retrieve clinical guideline passages with provenance metadata.
- **Real-Time Safety Verification (`app/services/safety_verification.py`)**: Cross-references patient allergies, existing medications, extracted entities, and clinical guidelines to emit categorized safety review flags.
- **SOAP Note Generation (`app/services/soap_note_service.py`)**: Synthesizes Subjective, Objective, Assessment, and Plan drafts anchored strictly to extracted evidence.
- **Modular Speech-to-Text (`backend/services/transcription.py`)**: Local audio transcription powered by `faster-whisper` supporting `.wav`, `.mp3`, `.m4a`, `.ogg`, `.webm`, `.flac`, and `.aac` uploads (up to 25 MB), with a configurable `mock` mode for development.
- **Full-Stack Interface**: RESTful FastAPI backend with OpenAPI docs (`/docs`) paired with an interactive Streamlit clinician review dashboard (`frontend/app.py`) featuring patient context entry, audio upload/recording, transcript editing, and tabbed SOAP/safety inspection.

---

## Architecture & Workflow

```mermaid
flowchart TD
    UI["Streamlit Clinician UI (frontend/app.py)"] -->|HTTP / JSON / Audio| API["FastAPI Backend (backend/main.py)"]
    API -->|/api/v1/transcribe| STT["Transcription Service (faster-whisper / mock)"]
    API -->|/api/v1/consultation| LG["LangGraph Clinical Workflow"]

    subgraph LG["LangGraph State Machine (backend/workflows/clinical_graph.py)"]
        N1["1. validate_input"] --> N2["2. extract_clinical_information"]
        N2 --> N3["3. formulate_retrieval_query"]
        N3 --> N4["4. retrieve_references"]
        N4 --> N5["5. verify_safety"]
        N5 --> N6["6. generate_soap_draft"]
        N6 --> N7["7. finalize_response"]
    end

    N2 --- LLM["GeminiLLMService (google-genai)"]
    N4 --- RAG["RetrievalService + Qdrant VectorStore + Gemini Embeddings"]
    N5 --- SAFE["ClinicalSafetyVerificationService"]
    N6 --- SOAP["SOAPNoteService"]
```

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Workflow Orchestration** | LangGraph (`StateGraph`), Typed State Schemas |
| **AI / LLM & Embeddings** | Google Gemini (`google-genai`), Gemini Embeddings |
| **Vector Search (RAG)** | Qdrant (`qdrant-client`) |
| **Speech-to-Text** | `faster-whisper` (local CTranslate2 Whisper) + Mock STT Engine |
| **Backend API** | FastAPI, Uvicorn, Pydantic v2, `python-multipart`, `httpx` |
| **Frontend UI** | Streamlit, `requests` |
| **Testing** | Pytest (unit, integration, API, and workflow suites) |

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Service overview, version, and engine mode |
| `GET` | `/health` | Backend health check and active engine status |
| `POST` | `/api/v1/consultation` | Runs full clinical extraction, RAG, safety verification, and SOAP draft generation |
| `POST` | `/api/v1/transcribe` | Transcribes uploaded consultation audio files (`.wav`, `.mp3`, `.m4a`, `.ogg`, `.webm`, `.flac`, `.aac`) |
| `GET` | `/docs` | Interactive Swagger / OpenAPI documentation |

---

## Installation & Setup

### Prerequisites
- Python 3.10+
- (Optional for live AI mode) A Google Gemini API key

### 1. Clone the Repository
```bash
git clone https://github.com/usha1101/MediTrace.git
cd MediTrace
```

### 2. Create a Virtual Environment & Install Dependencies
```bash
python -m venv .venv

# Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# Linux / macOS
source .venv/bin/activate

pip install -r requirements.txt
```

### 3. Configure Environment Variables
Copy `.env.example` to `.env` and update values as needed:

```bash
cp .env.example .env
```

Key environment variables documented in [`.env.example`](.env.example):
- `GEMINI_API_KEY`: API key for Google Gemini (required when `MEDITRACE_MOCK_MODE=false`)
- `GEMINI_MODEL`: Gemini generation model name (default: `gemini-2.5-flash`)
- `GEMINI_EMBEDDING_MODEL` / `GEMINI_EMBEDDING_DIMENSION`: Embedding model and vector dimension
- `MEDITRACE_MOCK_MODE`: Set `true` to run end-to-end with deterministic mock responses (no external API calls)
- `MEDITRACE_STT_ENGINE`: `faster-whisper` (local audio) or `mock` (development/testing)
- `MEDITRACE_WHISPER_MODEL`: Whisper model size (`tiny`, `base`, `small`, etc.)
- `MEDITRACE_BACKEND_URL`: FastAPI URL used by the Streamlit frontend (default: `http://127.0.0.1:8000`)

---

## Running the Application

### Start the FastAPI Backend
```bash
# Live mode (requires GEMINI_API_KEY)
uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000

# Offline / Demo Mock Mode (Windows PowerShell)
$env:MEDITRACE_MOCK_MODE="true"; $env:MEDITRACE_STT_ENGINE="mock"; uvicorn backend.main:app --reload --port 8000
```

### Start the Streamlit Frontend (in a second terminal)
```bash
streamlit run frontend/app.py
```

Open the Streamlit UI at `http://localhost:8501` and API docs at `http://127.0.0.1:8000/docs`.

---

## Project Structure

```text
MediTrace/
├── .env.example                                # Safe environment variable template
├── .gitignore
├── README.md
├── requirements.txt
├── app/
│   ├── schemas.py                              # Core clinical domain Pydantic v2 schemas
│   └── services/
│       ├── clinical_extraction.py              # Transcript-to-structured clinical entity extraction
│       ├── document_processor.py               # Clinical guideline document chunking & preprocessing
│       ├── embedding_service.py                # Gemini text embedding client
│       ├── llm_service.py                      # Gemini LLM abstraction with error handling
│       ├── retrieval_service.py                # Clinical reference retrieval orchestration
│       ├── safety_verification.py              # Allergy, medication, and guideline safety checks
│       ├── soap_note_service.py                # Evidence-grounded SOAP note generator
│       └── vector_store.py                     # Qdrant vector store wrapper
├── backend/
│   ├── config.py                               # Environment-backed backend settings
│   ├── main.py                                 # FastAPI application & REST endpoints
│   ├── schemas/
│   │   ├── consultation.py                     # Consultation request/response contracts
│   │   └── transcription.py                    # Transcription response contract
│   ├── services/
│   │   ├── clinical_ai.py                      # Real & mock clinical engine factory
│   │   └── transcription.py                    # faster-whisper & mock STT engine factory
│   └── workflows/
│       └── clinical_graph.py                   # 7-node LangGraph clinical state machine
├── frontend/
│   ├── api_client.py                           # HTTP client connecting Streamlit to FastAPI
│   └── app.py                                  # Interactive Streamlit clinician review UI
├── scripts/
│   └── test_embedding_live.py                  # Optional live Gemini embedding smoke script
└── tests/
    ├── conftest.py
    ├── integration/
    │   ├── test_application_workflow.py        # Full workflow integration tests
    │   ├── test_clinical_ai_pipeline.py        # Clinical AI pipeline integration tests
    │   └── test_fastapi_clinical_workflow.py   # FastAPI endpoint-to-graph tests
    ├── test_clinical_extraction.py
    ├── test_consultation.py
    ├── test_document_processor.py
    ├── test_embedding_service.py
    ├── test_frontend_api_client.py
    ├── test_health.py
    ├── test_llm_service.py
    ├── test_retrieval_service.py
    ├── test_safety_verification.py
    ├── test_schemas.py
    ├── test_soap_note_service.py
    ├── test_transcription.py
    └── test_vector_store.py
```

---

## Testing & Verified Results

All automated tests run offline using in-memory Qdrant (`:memory:`) and mocked Gemini/STT services with zero external API calls.

```bash
pytest -q
```

**Verified Test Output:**
```text
493 passed, 1 warning in 25.03s
```

Test coverage spans schemas, document processing, embeddings, Qdrant vector storage, clinical extraction, safety verification, SOAP note generation, transcription, FastAPI endpoints, Streamlit API client error handling, and end-to-end LangGraph workflows.

---

## Author

**Ushashree M** — Computer Science & Engineering, REVA University  
GitHub: [@usha1101](https://github.com/usha1101)
