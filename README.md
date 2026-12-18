# ⚽ Football Match Prediction, Tactical Camera CV & Hybrid RAG Platform

An end-to-end **Football Tactical Intelligence & Match Prediction SaaS Platform** built on FastAPI, BentoML, PyTorch Geometric (`TEA-GNN`), Computer Vision (`YOLO + ByteTrack`), Hybrid RAG (`Neo4j` / `PostgreSQL + pgvector` / `FAISS + BM25`), and fine-tuned local Small Language Models (`Qwen3-0.6B` via Unsloth / vLLM / ONNX) — tuned to run locally in Docker on a single **6 GB GPU**.

> **Full Engineering Manual & C1–C4 Diagrams:** See [football_project_book.md](football_project_book.md) or [football_project_book.pdf](football_project_book.pdf) for complete C4 Level 1–4 diagrams and annotated code explanations.

---

## Key Capabilities

1. **🎥 Tactical Camera Computer Vision & 90-Minute Streaming (`vision/`):**
   - Upload match clips or full 90-minute tactical camera videos (`Full 90m Tactical 5 Hz`, `Fast Scout 3 Hz`, or `Short Clip HD`).
   - Detects & tracks players, goalkeepers, referees, and the ball (`Football YOLOv11m`, `Mostafa-Nafie SoccerNet YOLOv8m`, or `MS COCO` comparison).
   - Calibrates pixels onto a metric `105m × 68m` pitch via 32-keypoint RANSAC homography and filters out sideline managers, staff, and spare balls (`is_point_on_pitch` + `is_foot_on_turf`) before HSV/CIE-LAB team clustering.
   - Builds Delaunay + MST passing networks, detects half-time side swaps, tracks 15-minute timelines, evaluates comparative team strengths/weaknesses, streams H.264 annotated MP4 video (`HTTP 206` Range), and hands telemetry to the local SLM after flushing CV VRAM.
2. **📊 Two-Expert Match Prediction & Live In-Match Engine:**
   - **Expert 1 (Quantitative):** `TEA-GNN` (Temporal Edge-Attention Network, served via CUDA ONNX Runtime & BentoML adaptive batching) + Poisson-conditioned live in-match win probabilities.
   - **Expert 2 (Qualitative):** Fine-tuned `Qwen3-0.6B` (`aliosama8399/football-analysisN`) grounded via Dual-RAG (Knowledge Graph + Vector Store).
3. **🧠 Hybrid RAG, Scouting, Best XI & Counterfactual Simulator:**
   - Intent-routed SSE Tactical Chat, Best XI lineup engine (Season / Through-Date / H2H blend), multi-league player scouting with style-fit cosine scoring, and What-If Tactical Simulator.
4. **🔐 Enterprise SaaS, Observability & MLOps:**
   - Multi-tenant subscription plans & `fk_live_` B2B API keys (`X-API-Key`), scrollable 11-tab Tactical Cockpit UI (`/ui`), **Langfuse Cloud v3** tracing, **Prometheus + Grafana** drift dashboards, **MLflow** registry, **Apache Airflow 2.10** DAGs, and 4-stage **GitHub Actions CI/CD** (`Ruff`, `Pylint 10/10`, `Flynt`, `Pytest`).

---

## 🏗️ C4 Architecture (Context & Containers)

### C4 Level 1 — System Context Diagram (`C1`)

```mermaid
flowchart TB
    Analyst["Coach / Tactical Analyst (Web Cockpit User)"]
    Scout["Club Scout & B2B API Client (REST / X-API-Key / GraphQL)"]
    Supervisor["MLOps Supervisor (Approvals & Pipeline Control)"]

    Platform["Football Tactical Intelligence Platform (GNN + CV Vision + Hybrid RAG + SLM)"]

    MatchFeeds["External Football Data (football-data.co.uk / Understat / FBRef / API-Football / Open-Meteo)"]
    HFHub["Hugging Face Hub (YOLO Football Weights & Champion Qwen3-0.6B SLM)"]
    LangfuseCloud["Langfuse Cloud (cloud.langfuse.com OpenTelemetry Traces)"]
    GitHubCI["GitHub Actions CI/CD (Ruff / Pylint / Flynt / Pytest)"]

    Analyst -->|"Uploads match video, inspects passing networks & predictions"| Platform
    Scout -->|"Queries Best XI, Scouting & B2B endpoints"| Platform
    Supervisor -->|"Approves submissions, triggers retraining & shadow evals"| Platform

    Platform -->|"Scrapes fixtures, xG, weather & squad stats"| MatchFeeds
    Platform -->|"Downloads CV checkpoints & pushes Champion SLM"| HFHub
    Platform -->|"Streams traced spans & RAG evaluation scores"| LangfuseCloud
    GitHubCI -->|"Validates code quality, AST & unit suites"| Platform
```

### C4 Level 2 — Container Diagram (`C2`)

```mermaid
flowchart TB
    UserBrowser["Tactical Cockpit SPA (Browser: Vanilla JS, 2D Pitch Network, H.264 Player, Scrollable Sidebar)"]

    subgraph DockerStack["Docker Compose Runtime Stack (Single 6 GB GPU Host)"]
        Bento["football-bento (BentoML + FastAPI + Strawberry GraphQL on :8001)"]
        VLLM["football-vllm (vLLM OpenAI Sidecar on :8356 serving Qwen3-0.6B)"]
        Postgres["football-postgres (PostgreSQL 16 + pgvector HNSW + ORM + KG on :5432)"]
        Neo4j["football-neo4j (Neo4j 5 Community Property Graph on :7687)"]
        MLflow["football-mlflow (MLflow 3.16 Tracking & Model Registry on :5000)"]
        Airflow["football-airflow (Airflow 2.10 Webserver & Scheduler on :8080)"]
        PromGraf["Prometheus + Grafana (:9090 / :3000 Drift & Latency Dashboards)"]
        Artifacts["Shared Volume Stores (FAISS Index, Vision Trajectories .jsonl.gz, H.264 MP4)"]
    end

    LangfuseExt["Langfuse Cloud (EU/US Trace Storage)"]

    UserBrowser -->|"REST / SSE / GraphQL / HTTP 206 Video Range"| Bento
    Bento -->|"OpenAI /v1 inference after CV VRAM flush"| VLLM
    Bento -->|"Async ORM, pgvector cosine search & SQL KG"| Postgres
    Bento -->|"Cypher team & head-to-head queries"| Neo4j
    Bento -->|"Reads/writes videos, trajectories & FAISS"| Artifacts
    Bento -->|"Exports OpenTelemetry spans & scores"| LangfuseExt
    Bento -->|"Exposes /metrics Gauges"| PromGraf
    Airflow -->|"Triggers scrape, retrain, eval & hot-reload"| Bento
    Airflow -->|"Logs runs & promotes Champion models"| MLflow
```

---

## 📁 Repository Layout

```text
football/
├── api/                    # FastAPI REST, Strawberry GraphQL, Auth, DI & Static Cockpit UI
│   ├── graphql/            # Strawberry types & resolvers (teamProfile, leagueTeams, best11, scout, visionJobs)
│   ├── repositories/       # User, Chat, Feedback, Graph, Best11, KB, Scout & Vision repositories
│   ├── routes/             # REST endpoints (/auth, /predictions, /live, /chat, /vision, /best11, /scout, /jobs)
│   ├── services/           # Business services + TacticalVisionService streaming facade & SaaSTenantManager
│   └── static/             # Cyber-Green HUD SPA (index.html, app.js, style.css)
├── vision/                 # 7-Stage Tactical Camera CV Pipeline
│   ├── config.yaml         # fp16=false Turing guard, pitch_filter bounds, streaming windows & presets
│   ├── pipeline/           # Scene gate, YOLO+ByteTrack detector, 32-kpt homography & off-pitch filter, HSV/LAB kits
│   ├── analytics/          # Possession/passes, Delaunay+MST network, tactical shape, comparative rules, SLM bridge
│   └── viz/                # Single-pass H.264 ffmpeg video writer + live pitch & radar overlays
├── rag/                    # Dual-RAG Orchestrator, KnowledgeBase Q&A facade, Neo4j/Postgres & pgvector/FAISS
├── models/                 # TEA-GNN, baseline GNNs, Unsloth QLoRA fine-tuning, vLLM/ONNX/TRT-LLM providers
├── serving/bentoml/        # BentoML ASGI mount + ONNX adaptive batching service
├── eval/                   # Langfuse Cloud v3 client + RAG, Prediction & SLM evaluation suites
├── monitoring/             # Prometheus metrics registry + Grafana provisioning/dashboards
├── data/                   # Collectors, preprocessing, FootballGraphBuilder & Airflow MLOps DAGs
└── tests/                  # FastAPI, Auth, SaaS, DAGs, MLOps gates & Tactical Vision E2E test suites
```

---

## 🚀 How to Run the System

### Step 1 — Configure Environment Variables (`.env`)

Create a `.env` file in the project root (optional for basic usage; required for **Langfuse Cloud** tracing or optional external APIs):

```ini
# Langfuse Cloud Observability (EU: https://cloud.langfuse.com | US: https://us.cloud.langfuse.com)
LANGFUSE_ENABLED=true
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_BASE_URL=https://cloud.langfuse.com

# Optional External APIs
HF_TOKEN=hf_...
API_FOOTBALL_KEY=...
API_FOOTBALL_HOST=v3.football.api-sports.io
```

---

### Step 2 — Option A (Recommended): Run Full Stack with Docker Compose

**Prerequisites:** Docker Desktop, NVIDIA GPU driver, and `nvidia-container-toolkit` (`docker run --rm --gpus all nvidia/cuda:12.6.3-runtime-ubuntu22.04 nvidia-smi`).

1. **Build the GPU image once:**
   ```powershell
   docker compose build bento
   ```

2. **Start the core stack** (`football-bento` on `:8001`, `postgres+pgvector` `:5432`, `neo4j` `:7474/:7687`, `mlflow` `:5000`, `prometheus` `:9090`, `grafana` `:3000`):
   ```powershell
   docker compose up -d
   ```
   On first startup, `entrypoint.sh` automatically bootstraps any missing CV/`langfuse` wheels and seeds **PostgreSQL** (`20,263` matches / `167` clubs), **Neo4j**, and **pgvector** (`21,598` embeddings) with zero manual scripts required.

3. **Optional — Start the local vLLM SLM sidecar (`Qwen3-0.6B`, tuned for 6 GB VRAM):**
   ```powershell
   docker compose --profile vllm up -d
   ```

4. **Optional — Start Apache Airflow 2.10 MLOps Scheduler & Webserver (`:8080`):**
   ```powershell
   docker compose --profile airflow up -d
   ```

5. **Applying local code or `.env` changes later:**  
   All source folders (`api/`, `vision/`, `rag/`, `models/`, `eval/`, `data/`) are bind-mounted into `football-bento`. **Never pass `--build` again** after the initial build:
   ```powershell
   docker compose up -d bento   # reloads .env / compose changes
   docker restart football-bento # reloads Python/JS/CSS changes
   ```

6. **Verify live health & Langfuse Cloud status:**
   ```powershell
   Invoke-RestMethod http://localhost:8001/api/v1/health
   ```
   Expected response includes `"status": "healthy"` and `"langfuse_connected": true`.

---

### Step 3 — Service URLs & Default Credentials

| Service / UI | URL | Credentials / Notes |
|---|---|---|
| **Tactical Cockpit Web UI** | `http://localhost:8001/ui` | Admin login: `admin` / `AdminPass123!` |
| **API Health & Langfuse Probe** | `http://localhost:8001/api/v1/health` | Shows `kg_provider`, `vector_provider`, `langfuse_connected` |
| **REST Swagger & GraphQL** | `http://localhost:8001/docs` · `http://localhost:8001/graphql` | REST + Strawberry GraphQL playground |
| **vLLM SLM Sidecar** | `http://localhost:8356/v1` | OpenAI-compatible endpoint (`--profile vllm`) |
| **Neo4j Browser / Bolt** | `http://localhost:7474` · `bolt://localhost:7687` | `neo4j` / `password` |
| **PostgreSQL 16 + pgvector** | `localhost:5432` | `postgres` / `123` · DB: `football_rag` |
| **MLflow Registry** | `http://localhost:5000` | Experiment runs & Champion checkpoints |
| **Grafana & Prometheus** | `http://localhost:3000` · `http://localhost:9090` | Grafana: `admin` / `admin` |
| **Airflow Webserver** | `http://localhost:8080` | `admin` / `admin` (`--profile airflow`) |

---

### Step 4 — Option B: Run Locally with Python / `uv`

If you want to run FastAPI directly on the host while keeping Postgres, Neo4j, and MLflow in Docker:

```powershell
# 1. Start backing databases
docker compose up -d postgres neo4j mlflow

# 2. Install/sync dependencies via uv (Python 3.12)
uv sync

# 3. Start the FastAPI + GraphQL server on port 8001
python -m uvicorn api.main:app --reload --port 8001
```

Open **`http://localhost:8001/ui`**.

---

### Step 5 — Running Tactical Camera Video Analysis

1. Open **`http://localhost:8001/ui`** and click **🎥 TACTICAL CAM** in the scrollable left sidebar.
2. Upload any `.mp4`, `.mkv`, `.avi`, `.mov`, or `.webm` match clip or full 90-minute tactical camera recording.
3. Choose the **League Filter** (`All Top 5 Leagues` or a specific league) and select **Team A** and **Team B** from the Knowledge-Graph dropdowns.
4. Pick a detector (`Football YOLOv11m — Recommended` or `Mostafa-Nafie SoccerNet YOLOv8m`) and sampling profile (`Full 90m Match — Tactical (5 Hz)`, `Full 90m Match — Fast Scout (3 Hz)`, or `Short Clip / Highlight — HD`).
5. Click **`▶ ANALYZE MATCH & TEAM NETWORK`** to watch live window progress, then inspect the **H.264 annotated match video**, **interactive 2D pitch passing network / attack shape / defence block**, **comparative Strengths & Weaknesses**, **15-minute chronological timeline**, and **SLM Coaching Dossier**.

---

### Step 6 — Running Tests & CI Quality Checks

```powershell
# Fast non-CV unit & security suites
python -m pytest tests/test_auth_security.py tests/test_dags_and_collectors.py tests/test_mlops_release_gate.py tests/test_saas_enterprise_features.py -v --tb=short

# Full Tactical Vision CV + API + UI E2E suite (requires cv2/torch/ultralytics installed)
python -m pytest tests/test_tactical_vision_api.py -v --tb=short

# Code quality checks (matching GitHub Actions CI)
python -m ruff check api data rag eval serving vision tests --config pyproject.toml
python -m pylint --rcfile=pyproject.toml api data rag eval serving vision tests
python -m flynt --dry-run --fail-on-change --line-length 120 api data rag eval serving vision tests
node --check api/static/app.js
```

---

## 🔄 Data, Training & Export Pipelines (Manual / CLI)

> In Docker Compose, `entrypoint.sh` and Apache Airflow automate DB seeding and periodic retraining. Use the commands below when running pipelines manually on the host. Everything reads leagues and seasons from `data/config.yaml` and team aliases from `data/team_registry.py`.

### Stage 1 — Collect Raw Data

```powershell
# football-data.co.uk match results + Understat xG
python data/collect_all.py

# Per-match player stats (minutes, goals, xG, xA, shots, key passes)
python -m data.collectors.player_match_stats --leagues E0,SP1,D1,I1,F1 --seasons 2425

# Optional: warm Best-11 & scouting squad caches
python -m data.collectors.prewarm_squads --season 2425
```

### Stage 2 — Preprocessing & Feature Engineering

```powershell
python data/preprocess.py
python data/sanity_check.py
```

Outputs: `data/processed/processed_matches.csv`, `data/features/ml_ready_data.csv`.

### Stage 3 — Train `TEA-GNN` & Fine-Tune `Qwen3-0.6B` SLM

```powershell
# Bootstrap MLflow experiments/models
python models/mlflow_bootstrap.py

# Train TEA-GNN (logs metrics & checkpoints to MLflow)
python models/train_gnn.py

# Traditional ensemble & hyperparameter tuning
python models/train_traditional.py
python models/tune_gnn.py

# Fine-tune Qwen3-0.6B on 6 GB VRAM (Unsloth QLoRA)
python models/finetune_unsloth.py --studio-config models/unsloth_studio_1660ti.yaml
```

### Stage 4 — Best XI & Scouting Endpoints

Both features are served via REST (`:8001/api/v1/`) and Strawberry GraphQL (`/graphql`):

```powershell
# Best XI lineup (auto formation + H2H blend against Real Madrid)
curl "http://localhost:8001/api/v1/best11?team=Barcelona&league=La_Liga&season=2425&formation=auto&opponent=Real+Madrid"

# Top-5 forwards across all 5 leagues
curl "http://localhost:8001/api/v1/scout?position=FW&league=all&season=2425"

# Academy midfielders in La Liga fitting Barcelona's playing style
curl "http://localhost:8001/api/v1/scout?position=MF&league=SP1&season=2425&youth=true&team_needing=Barcelona"
```

### Stage 5 — Build RAG Knowledge Base & Export ONNX Artifacts

```powershell
# Rebuild tactical baselines, KG & vector stores manually
python data/extract_tactics.py
python rag/build_neo4j_kg.py
python rag/build_postgres_db.py
python rag/build_pgvector_index.py
python rag/build_faiss_index.py

# Export TEA-GNN & SLM to ONNX Runtime (gitignored under models/export/)
python models/export_gnn.py --checkpoint models/saved/gnn_tea-gnn_tuned.pt --out models/export/gnn
python -m onnxruntime_genai.models.builder -m aliosama8399/football-analysisN -o models/export/slm_gpu -p fp16 -e cuda -c ./models/export/genai_cache
```

### Stage 6 — Optional TensorRT-LLM Sidecar

```powershell
python models/export_trtllm.py --verify
python models/export_trtllm.py
docker compose --profile trtllm up -d trtllm
python models/eval_providers.py --ref huggingface --cand trtllm --max 80
```

---

## 💡 Python RAG Usage

```python
from rag import FootballRAGSystem

# Automatically uses kg_provider, vector_provider, gnn_model_path & llm_provider from models/llm_config.yaml
rag = FootballRAGSystem()

# Hybrid GNN + Dual-RAG + SLM match prediction (automatically traced to Langfuse Cloud if enabled)
report = rag.predict_match("Arsenal", "Chelsea")
print(report)
```
