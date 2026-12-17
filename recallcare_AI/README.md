# RecallCare AI — Self-Improving Customer Support Agent Using Hindsight Persistent Memory & Hybrid RAG

**Tagline:** *Every Conversation Remembered. Every Customer Understood.*

**HackwithHyderabad 4.0 Edition** — Built as an intelligent, self-improving customer support platform using **Python Flask**, **Hindsight Persistent Memory**, **Hybrid RAG (ChromaDB + Multilingual Sentence Transformers + LangChain)**, **Google Gemini** (with optional **Groq** fallback), and **10 Pydantic-validated Agent Tools**.

---

## Core Architecture

`Customer Query → Intent Detection → Agent Tool Calling (Hindsight Recall / Reflect + ChromaDB Semantic Search + Ticket/Complaint Checks) → Context Fusion → Gemini / Optional Groq Response → Source Citation Validation → Customer Outcome Loop ("Yes, it worked" / "No, still facing issue") → Hindsight Retain → SQLite & Evaluation Telemetry`

---

## Technology Stack

- **Backend:** Python Flask, Flask-Login, Flask-SQLAlchemy, Flask-WTF (CSRF), Pydantic
- **Primary LLM:** Google Gemini API (`gemini-3.5-flash-lite`)
- **Optional LLM Fallback:** Groq API (`openai/gpt-oss-120b`, enabled via `GROQ_API_KEY`)
- **Persistent Customer Memory:** Official Hindsight (`hindsight-client`) with isolated per-customer memory banks supporting **Retain**, **Recall**, and **Reflect**
- **RAG Vector Store & Embeddings:** ChromaDB persistent vector database + Local Multilingual Sentence Transformers (`paraphrase-multilingual-MiniLM-L12-v2` supporting English & Telugu queries) + LangChain text splitters
- **Database:** SQLite3 (`recallcare.db`)
- **Frontend & Analytics:** HTML5, CSS3, JavaScript, Bootstrap 5, Chart.js, Font Awesome, AOS

---

## Hackathon Compliance & Setup

### 1. Mandatory Hindsight Integration
Hindsight (`https://hindsight.vectorize.io/` | `https://github.com/vectorize-io/hindsight`) powers RecallCare AI's isolated per-customer memory banks (`Retain`, `Recall`, `Reflect`).
Configure either:
- **Self-hosted Docker Hindsight:** `HINDSIGHT_BASE_URL=http://localhost:8888`
- **Hindsight Cloud:** `HINDSIGHT_BASE_URL=https://api.hindsight.vectorize.io` and `HINDSIGHT_API_KEY=<your-hindsight-key>`

### 2. Mandatory Band AI Desktop Requirement
Per **HackwithHyderabad 4.0** hackathon rules, **Band AI Desktop** usage is mandatory for all participating teams. Team members must download and run Band AI Desktop (`https://www.band.ai`) according to the official organizer instructions. *(RecallCare AI does not implement an unofficial or invented Band AI API.)*

---

## Intelligent Agent Tools (10 Validated Tools)

Defined in `services/agent_tools.py` with Pydantic argument validation, authorization scoping, and full persistence to `ToolExecutionLog` (`/admin-portal/tool-logs/`):

1. `recall_customer_memory`
2. `retain_customer_memory`
3. `reflect_on_customer_history`
4. `search_knowledge_base`
5. `detect_recurring_complaints`
6. `check_failed_solutions`
7. `get_ticket_status`
8. `create_support_ticket`
9. `escalate_to_human`
10. `record_solution_feedback`

---

## Key Hackathon Modules & Routes

- **AI Assistant & Self-Improving Loop (`/assistant/`):** Displays **Hindsight Contributed** badges, **Source Citations**, **Tool Executions**, and customer-confirmed **"Yes, it worked" / "No, still facing issue"** buttons (`POST /assistant/api/solution-outcome/`).
- **Memory Comparison Dashboard (`/assistant/memory-comparison/`):** Functional Memory ON/OFF toggle + 3 live comparison modes (`Gemini + RAG without Hindsight`, `Gemini + Hindsight without RAG`, `Gemini + RAG + Hindsight`) showing latency, recalled memories, failed solutions, tool calls, and citations side by side.
- **Interactive Memory Timeline (`/assistant/memory-centre/`):** Chronological customer memory timeline, learned preferences, failed vs. successful solution history, recurring patterns, and memory privacy controls.
- **Admin Agent Tool Logs (`/admin-portal/tool-logs/`):** Inspect every validated, malformed, unauthorized, or failed tool execution.
- **API Health & Solution Analytics (`/admin-portal/ai-performance/`):** Live health probes for SQLite, ChromaDB, Gemini, Groq, and Hindsight alongside successful/failed solution analytics.
- **Evaluation Dashboard (`/admin-portal/evaluation/`):** Repeatable test suite & real database-driven metrics for memory recall, failed solution non-repetition, recurring complaint detection, tool execution success, latency, and cross-customer isolation.

---

## Installation & Running in VS Code

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure `.env`
Copy `.env.example` to `.env`:
```bash
copy .env.example .env
```
Configure your credentials in `.env`:
- `LLM_API_KEY`: Your Gemini API key (`LLM_MODEL=gemini-3.5-flash-lite`)
- `GROQ_API_KEY` *(optional)*: Your Groq API key (`GROQ_MODEL=openai/gpt-oss-120b`)
- `HINDSIGHT_BASE_URL` / `HINDSIGHT_API_KEY`: Hindsight endpoint and optional key
- `PORT=5000`: Runs on port `5000` (avoiding Oracle port `8080` conflicts)

### 3. Seed Synthetic ISP Demo Data & Build ChromaDB Vector Store
```bash
python seed.py
```

### 4. Start the Flask Server
```bash
python app.py
```
Open **`http://127.0.0.1:5000/`** in your browser.

---

## Synthetic ISP Demo Accounts (Created by `seed.py`)

- **Customer Login (`/auth/login/`):**
  - `demo_customer` / `Customer@12345` *(Aarav Sharma — FiberMax 300 Mbps, pre-seeded Session 1 & 2 failed router restart scenario; ask `"The same problem happened again."` in a new conversation to verify Session 3 Hindsight recall)*
  - `priya_nair` / `Customer@12345` *(Priya Nair — resolved Ethernet packet-loss scenario)*
  - `rohan_verma` / `Customer@12345` *(Rohan Verma — escalated duplicate invoice scenario)*
- **Administrator Login (`/auth/admin-login/`):**
  - `admin` / `Admin@12345`

---

## Running Automated Tests

```bash
python -m pytest -v
```
