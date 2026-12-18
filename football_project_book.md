# ⚽ Football Analysis Platform — Technical Book & Architecture Manual

> **A complete, annotated engineering manual covering the C4 Architecture Model, tools & libraries with real code snippets, Tactical Camera Computer Vision & 90-Minute Streaming Networks, TEA-GNN + Live Poisson Conditioning, Hybrid Dual-RAG, Enterprise SaaS, MLOps & Langfuse Cloud Observability.**
>
> **Repository:** `aliosama8399/football-analysis`  
> **Version:** 3.0 (C4 Architecture, Tactical Camera CV, Enterprise SaaS, 6 GB GPU Serving & Langfuse Cloud)

---

## Table of Contents

1. [C4 Architecture Model (Levels 1 to 4)](#1-c4-architecture-model-levels-1-to-4)
   - 1.1 [Level 1 — System Context Diagram](#11-level-1-system-context-diagram)
   - 1.2 [Level 2 — Container Diagram](#12-level-2-container-diagram)
   - 1.3 [Level 3 — Component Diagram](#13-level-3-component-diagram)
   - 1.4 [Level 4 — Code & SOLID Class Diagram](#14-level-4-code-solid-class-diagram)
2. [Tools, Libraries & Stack — Explained with Code Snippets](#2-tools-libraries-stack-explained-with-code-snippets)
   - 2.1 [Computer Vision, Tracking & Pitch Geometry](#21-computer-vision-tracking-pitch-geometry)
   - 2.2 [Graph Deep Learning, ONNX & Adaptive Serving](#22-graph-deep-learning-onnx-adaptive-serving)
   - 2.3 [Small Language Model Fine-Tuning & 6 GB VRAM Serving](#23-small-language-model-fine-tuning-6-gb-vram-serving)
   - 2.4 [Hybrid Knowledge Graph & Dense/Lexical Vector Retrieval](#24-hybrid-knowledge-graph-dense-lexical-vector-retrieval)
   - 2.5 [Web API, GraphQL, Async ORM & Security](#25-web-api-graphql-async-orm-security)
   - 2.6 [Observability, Evaluation, MLOps & CI/CD](#26-observability-evaluation-mlops-cicd)
3. [Data Pipeline & Preprocessing Engine](#3-data-pipeline-preprocessing-engine)
   - 3.1 [Data Sources & Collectors](#31-data-sources-collectors)
   - 3.2 [Team Name Standardization Registry](#32-team-name-standardization-registry)
   - 3.3 [Feature Engineering & Memory-Safe Preprocessing](#33-feature-engineering-memory-safe-preprocessing)
4. [Graph Construction — FootballGraphBuilder](#4-graph-construction-footballgraphbuilder)
5. [Machine Learning & GNN Architectures](#5-machine-learning-gnn-architectures)
   - 5.1 [Edge Classification Formulation](#51-edge-classification-formulation)
   - 5.2 [Shared EdgeClassifier MLP Head](#52-shared-edgeclassifier-mlp-head)
   - 5.3 [The Novel Architecture: TEA-GNN](#53-the-novel-architecture-tea-gnn)
   - 5.4 [Model Architectural Comparison](#54-model-architectural-comparison)
6. [Live In-Match Prediction Module](#6-live-in-match-prediction-module)
   - 6.1 [Module Architecture & Data Flow](#61-module-architecture-data-flow)
   - 6.2 [Pure-Math Engine: Poisson Inversion & Conditioning](#62-pure-math-engine-poisson-inversion-conditioning)
   - 6.3 [Live Pace Multipliers & Logistic Blending](#63-live-pace-multipliers-logistic-blending)
7. [RAG System & Two-Expert Orchestrator](#7-rag-system-two-expert-orchestrator)
8. [Knowledge Graph & Vector Providers](#8-knowledge-graph-vector-providers)
9. [Extensible LLM Provider Registry](#9-extensible-llm-provider-registry)
10. [API Infrastructure, Async Bridge & Auth](#10-api-infrastructure-async-bridge-auth)
11. [Business Logic & Repository Layer](#11-business-logic-repository-layer)
12. [Tactical Camera Computer Vision & 90-Minute Streaming Engine](#12-tactical-camera-computer-vision-90-minute-streaming-engine)
    - 12.1 [Bounded-RAM Rolling-Window Architecture & Presets](#121-bounded-ram-rolling-window-architecture-presets)
    - 12.2 [Pretrained Football Detectors, Tracking & COCO Comparison](#122-pretrained-football-detectors-tracking-coco-comparison)
    - 12.3 [32-Keypoint Pitch Homography & Off-Pitch Sideline Filtering](#123-32-keypoint-pitch-homography-off-pitch-sideline-filtering)
    - 12.4 [Hybrid Team Kit Extraction, Passing Networks & Half-Time Normalization](#124-hybrid-team-kit-extraction-passing-networks-half-time-normalization)
    - 12.5 [Comparative Rule Engine, Single-Pass Video & Sequential SLM Handoff](#125-comparative-rule-engine-single-pass-video-sequential-slm-handoff)
13. [Enterprise SaaS Cockpit, Simulator, Scouting & Scrollable HUD](#13-enterprise-saas-cockpit-simulator-scouting-scrollable-hud)
14. [Observability, Langfuse Cloud v3, MLOps & GitHub Actions CI/CD](#14-observability-langfuse-cloud-v3-mlops-cicd)
15. [Design Patterns & SOLID Principles](#15-design-patterns-solid-principles)
16. [Concurrency, 6 GB VRAM Budget & Production Gotchas](#16-concurrency-6-gb-vram-budget-production-gotchas)

---

## 1. C4 Architecture Model (Levels 1 to 4)

Before diving into individual modules and code, the four C4 views below map the entire platform from high-level external actors down to runtime containers, internal components, and SOLID class contracts.

### 1.1 Level 1 — System Context Diagram

Shows **who uses the platform** and **which external systems** it integrates with.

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

### 1.2 Level 2 — Container Diagram

Shows the **deployable runtime containers** orchestrated inside `docker-compose.yml` alongside local GPU/disk stores and cloud observability.

```mermaid
flowchart TB
    UserBrowser["Tactical Cockpit SPA (Chrome/Edge Browser: Vanilla JS, 2D Canvas, H.264 Player, Scrollable Sidebar)"]

    subgraph DockerStack["Docker Compose Runtime Stack (Single 6 GB GPU Host)"]
        Bento["football-bento (BentoML + FastAPI + Strawberry GraphQL on :8001)"]
        VLLM["football-vllm (vLLM OpenAI Sidecar on :8356 serving Qwen3-0.6B)"]
        Postgres["football-postgres (PostgreSQL 16 + pgvector HNSW + ORM + KG on :5432)"]
        Neo4j["football-neo4j (Neo4j 5 Community Property Graph on :7687)"]
        MLflow["football-mlflow (MLflow 3.16 Tracking & Model Registry on :5000)"]
        Airflow["football-airflow (Airflow 2.10 Webserver & Scheduler on :8080)"]
        PromGraf["Prometheus + Grafana (:9090 / :3000 Drift & Latency Dashboards)"]
        Artifacts["Shared Volume Stores (FAISS Index, Visiontrajectories .jsonl.gz, H.264 MP4)"]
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

### 1.3 Level 3 — Component Diagram

Zooms inside **`football-bento`** to show the four internal tiers: API/Security, Application/Domain Services, Two-Expert Hybrid RAG, and the 7-Stage Tactical Vision Engine.

```mermaid
flowchart TB
    subgraph APILayer["API, GraphQL & Security Layer (api/)"]
        Routers["FastAPI Routers (predictions, live, chat SSE, vision, best11, scout, jobs, auth)"]
        GQL["Strawberry GraphQL (teamProfile, leagueTeams, best11, scout, visionJobs)"]
        Middleware["Enterprise Middleware (SaaSTenantManager fk_live_ Quotas & OWASP Headers)"]
    end

    subgraph ServiceLayer["Application & Domain Services (api/services/)"]
        PredSvc["PredictionService & LivePredictionService (Poisson Engine)"]
        ChatSvc["ChatService (SSE + 6-turn Memory) & TacticalSimulatorService"]
        ScoutSvc["Best11ApiService, ScoutApiService & ShadowModelService"]
        VisionApi["VisionApiService -> TacticalVisionService (Bounded-RAM Windows)"]
    end

    subgraph RAGLayer["Two-Expert Orchestrator & Hybrid RAG (rag/ & eval/)"]
        Orch["FootballRAGSystem & KnowledgeBase Facade"]
        GNNProv["ONNXPredictionProvider (CUDA) / GNNPredictionProvider (TEA-GNN)"]
        KGs["Neo4jProvider / PostgreSQLProvider (Team & Match KG)"]
        Vectors["PgVectorProvider / FAISSProvider + BM25 RRF + CrossEncoder"]
        LLMs["LLM_REGISTRY (vLLM, ONNX GenAI, Ollama, OpenAI, Gemini, HF)"]
        LFClient["Langfuse Client (EU/US Auto-Region trace_step & flush_traces)"]
    end

    subgraph VisionEngine["7-Stage Tactical Camera Vision Engine (vision/)"]
        SceneGate["1. SceneAndCameraGate (Green Pitch Ratio & Histogram Cut Reset)"]
        DetTrack["2. FootballDetectorTracker (YOLO + ByteTrack + On-Pitch Ball Select)"]
        Homog["3. PitchHomographyMapper (32-Keypoint RANSAC + Sideline Manager/Ball Filter)"]
        TeamExt["4. HybridTeamExtractor (HSV Grass Mask + CIE-LAB cv2.kmeans + Clip Lock)"]
        NetShape["5. Possession, Delaunay+MST Networks, Half-Time Swap & Comparative Rules"]
        VidSLM["6-7. Single-Pass H.264 Streamer & CUDA Flush -> Sequential SLM Synthesis"]
    end

    Routers --> Middleware --> PredSvc
    Routers --> ChatSvc
    Routers --> VisionApi
    GQL --> ScoutSvc
    GQL --> VisionApi

    PredSvc --> Orch
    ChatSvc --> Orch
    Orch --> GNNProv
    Orch --> KGs
    Orch --> Vectors
    Orch --> LLMs
    Orch --> LFClient

    VisionApi --> SceneGate --> DetTrack --> Homog --> TeamExt --> NetShape --> VidSLM
    VidSLM --> LFClient
    VidSLM --> Orch
```

### 1.4 Level 4 — Code & SOLID Class Diagram

Shows key abstractions (`ABC` contracts), domain facades, repositories, and concrete providers across Vision and RAG.

```mermaid
classDiagram
    class BaseDetectorProvider {
        <<interface>>
        +detect_and_track(frame_bgr, is_new_clip)
        +release()
    }
    class FootballDetectorTracker {
        +model_key: str
        +last_ball_candidates: list
        +detect_raw_batch(frames_bgr)
        +track_from_raw(res, is_new_clip)
        +select_on_pitch_ball(H, margin_x_m, margin_y_m)
    }
    class BaseHomographyProvider {
        <<interface>>
        +get_homography(frame_bgr, frame_idx, clip_id)
        +release()
    }
    class PitchHomographyMapper {
        +is_point_on_pitch(H, px_xy, margin_x_m, margin_y_m) bool
        +is_foot_on_turf(frame_bgr, px_xy, radius_px) bool
        +smooth_keypoint_homography(H_new, shape)
    }
    class VisionApiService {
        +repository: VisionRepository
        +domain: TacticalVisionService
        +save_uploaded_video(filename, stream)
        +start_analysis_job(req)
        +cancel_job(job_id)
    }
    class TacticalVisionService {
        +resolve_sampling_plan(req, src_fps, src_total)
        +run_pipeline(ctx, video_path, req, rag_system)
    }
    class VisionRepository {
        +save_upload_stream(filename, file_obj)
        +append_window_telemetry(job_id, win_idx, frames, states)
        +save_result(job_id, result)
    }
    class BaseKGProvider {
        <<interface>>
        +get_team_profile(team_name)
        +get_head_to_head(team_a, team_b, limit)
    }
    class BaseVectorProvider {
        <<interface>>
        +search(query, k, filter_meta, as_of)
    }
    class BasePredictionProvider {
        <<interface>>
        +predict(home_team, away_team)
    }
    class BaseLLMProvider {
        <<interface>>
        +generate(prompt, system_prompt)
    }
    class FootballRAGSystem {
        +kg: BaseKGProvider
        +vector: BaseVectorProvider
        +predictor: BasePredictionProvider
        +llm: BaseLLMProvider
        +query_with_context(question, as_of, teams)
        +predict_match(home_team, away_team)
    }

    BaseDetectorProvider <|-- FootballDetectorTracker
    BaseHomographyProvider <|-- PitchHomographyMapper
    VisionApiService --> TacticalVisionService : orchestrates
    VisionApiService --> VisionRepository : persists via
    TacticalVisionService --> VisionRepository : streams windows to
    TacticalVisionService --> BaseDetectorProvider : resolves factory
    TacticalVisionService --> BaseHomographyProvider : calibrates pitch

    BaseKGProvider <|-- Neo4jProvider
    BaseKGProvider <|-- PostgreSQLProvider
    BaseVectorProvider <|-- PgVectorProvider
    BaseVectorProvider <|-- FAISSProvider
    BasePredictionProvider <|-- ONNXPredictionProvider
    BaseLLMProvider <|-- VllmProvider
    FootballRAGSystem --> BaseKGProvider
    FootballRAGSystem --> BaseVectorProvider
    FootballRAGSystem --> BasePredictionProvider
    FootballRAGSystem --> BaseLLMProvider
```

---

## 2. Tools, Libraries & Stack — Explained with Code Snippets

Below is the complete engineering toolchain powering the platform (`pyproject.toml`, `Dockerfile`, and `.github/workflows/ci_cd.yml`), followed by real code snippets illustrating why each library was chosen and how it is integrated.

| Layer | Tools & Libraries | Role in Platform |
|---|---|---|
| **Computer Vision & Geometry** | `ultralytics`, `supervision`, `opencv-python-headless`, `scipy`, `networkx`, `imageio-ffmpeg` | Pretrained Football YOLO detection, dual-backend ByteTrack, 32-keypoint RANSAC homography, off-pitch filtering, Delaunay+MST graphs, H.264 streaming |
| **GNN & High-Speed Serving** | `torch`, `torch-geometric`, `onnxruntime-gpu`, `bentoml`, `pandas`, `scikit-learn` | TEA-GNN temporal edge-attention model, CUDA ONNX Runtime inference, adaptive request batching |
| **Local SLM & Serving** | `unsloth`, `trl`, `peft`, `bitsandbytes`, `vllm`, `openai`, `onnxruntime-genai` | QLoRA 4-bit fine-tuning of `Qwen3-0.6B` on 6 GB VRAM, vLLM OpenAI-compatible sidecar, local CUDA ONNX GenAI fallback |
| **Knowledge Graph & Vector RAG** | `neo4j`, `psycopg2`, `pgvector`, `faiss-cpu`, `sentence-transformers`, `rank-bm25` | Dual KG (Neo4j Cypher + Postgres SQL), HNSW cosine search (`<=>`), CPU-pinned MiniLM embeddings, BM25 + RRF fusion |
| **Web, GraphQL & Auth** | `fastapi`, `strawberry-graphql`, `SQLAlchemy`, `asyncpg`, `alembic`, `python-jose`, `bcrypt` | Async ASGI REST + HTTP 206 streaming, GraphQL resolvers, schema migrations, JWT & 72-byte safe password hashing |
| **Observability, MLOps & CI** | `langfuse`, `ragas`, `prometheus_client`, `mlflow`, `apache-airflow`, `dvc`, `ruff`, `pylint`, `flynt`, `pytest` | EU/US Cloud LLM tracing, RAG faithfullness, Prometheus/Grafana metrics, model registry, scheduled retraining, automated linting & tests |

---

### 2.1 Computer Vision, Tracking & Pitch Geometry

- **`ultralytics` + `supervision`**: Runs batch GPU detection (`conf_player=0.22`, `fp16=False` to prevent Turing GTX 1660 Ti FP16 NaN bounding boxes) and seamlessly bridges `sv.ByteTrack` on host (`0.25.x`) or Ultralytics `BYTETracker` in container (`0.32.x`). Ranked ball candidates preserve alternatives when a high-confidence sideline spare ball appears outside the pitch.
- **`opencv-python-headless`**: Computes 32-keypoint RANSAC perspective homographies, checks unclamped coordinates via `is_point_on_pitch()` and local HSV grass ratio via `is_foot_on_turf()` so sideline managers and ad-board circles are rejected before team clustering, and executes deterministic 2-cluster CIE-LAB jersey segmentation with `cv2.kmeans` (avoiding Windows OpenBLAS `threadpoolctl` crashes).

```python
# vision/pipeline/homography.py — Off-pitch detection & foot turf verification
@staticmethod
def is_point_on_pitch(
    H: np.ndarray,
    px_xy: Tuple[float, float],
    margin_x_m: float = 1.0,
    margin_y_m: float = 0.9,
    allow_goal_mouth_x_m: Optional[float] = None,
) -> Tuple[bool, Optional[Tuple[float, float]]]:
    pt = np.array([[[float(px_xy[0]), float(px_xy[1])]]], dtype=np.float64)
    xm, ym = [float(v) for v in cv2.perspectiveTransform(pt, H)[0, 0]]
    if not (np.isfinite(xm) and np.isfinite(ym)):
        return (False, None)
    x_min, x_max = -margin_x_m, PITCH_LENGTH_M + margin_x_m
    if allow_goal_mouth_x_m is not None and 28.5 <= ym <= 39.5:
        x_min, x_max = -allow_goal_mouth_x_m, PITCH_LENGTH_M + allow_goal_mouth_x_m
    if not (x_min <= xm <= x_max and -margin_y_m <= ym <= PITCH_WIDTH_M + margin_y_m):
        return (False, None)
    return (True, (round(float(np.clip(xm, 0.0, PITCH_LENGTH_M)), 3),
                   round(float(np.clip(ym, 0.0, PITCH_WIDTH_M)), 3)))
```

- **`scipy` + `networkx`**: Uses `scipy.optimize.linear_sum_assignment` (Hungarian assignment) to align players into canonical tactical roles (`GK`, `LB`..`ST`), `scipy.spatial.Delaunay` + `ConvexHull` for team shape polygons, and `networkx.DiGraph` (`nx.degree_centrality`, `nx.betweenness_centrality`, `nx.density`, `minimum_spanning_tree`) for passing networks.
- **`imageio-ffmpeg`**: Pipes raw annotated BGR frames directly into `ffmpeg` (`libx264`, `yuv420p`, `-movflags +faststart`) in a single streaming pass so full 90-minute videos stay H.264 browser-seekable without loading all frames into RAM.

---

### 2.2 Graph Deep Learning, ONNX & Adaptive Serving

- **`torch` & `torch-geometric`**: Powers custom `MessagePassing` layers in `TEA_GNN_Model` (Section 5.3).
- **`onnxruntime-gpu` (`CUDAExecutionProvider`) & `bentoml`**: Exports `TEA-GNN` to `tea_gnn.onnx` with dynamic query edges and exposes adaptive request batching in `serving/bentoml/service.py` while mounting the entire FastAPI app at `/`.

```python
# serving/bentoml/service.py — Unified BentoML + FastAPI adaptive batching
@bentoml.asgi_app(fastapi_app, path="/")
@bentoml.service(name="football_rag_service", traffic={"timeout": 300, "max_concurrency": 64})
class FootballBentoService:
    @bentoml.api(batchable=True, batch_dim=0)
    def predict_match_batch(self, matchups: List[Dict[str, str]]) -> List[Dict[str, Any]]:
        provider = self.gnn_provider  # Prefers ONNXPredictionProvider (CUDA), falls back to PyG
        if provider and provider._loaded:
            batch_preds = provider.predict_batch(matchups)
            return [{"match": m, "prediction": pred} for m, pred in zip(matchups, batch_preds)]
        return [{"match": m, "prediction": None} for m in matchups]
```

---

### 2.3 Small Language Model Fine-Tuning & 6 GB VRAM Serving

- **`unsloth`, `trl` (`SFTTrainer`), `peft`, `bitsandbytes`**: Fine-tunes `unsloth/Qwen3-0.6B-unsloth-bnb-4bit` (`models/finetune_unsloth.py`) on GTX 1660 Ti (6 GB Turing `sm_75`) using native `fp16=True, bf16=False`, `adamw_8bit`, `use_gradient_checkpointing="unsloth"`, and `lora_dropout=0.0` for fused Triton QLoRA kernels without spilling to slow Windows shared GPU memory.
- **`vllm` + `openai` (`VllmProvider`) + `onnxruntime-genai`**: Serves the fine-tuned Hugging Face champion (`aliosama8399/football-analysisN`) in the `vllm` container sidecar (`:8356 -> :8000`) via OpenAI-compatible HTTP calls, automatically clamping `max_tokens` if an input prompt approaches the 2048-token limit, with local `onnxruntime-genai` CUDA fallback.

```python
# models/llm_providers/vllm.py — vLLM OpenAI sidecar with automatic context safety
class VllmProvider(BaseLLMProvider):
    def __init__(self, model_name: str = "", api_url: str = "", **kwargs):
        from openai import OpenAI
        self.api_url = (os.environ.get("VLLM_API_URL") or api_url or "http://localhost:8356/v1").rstrip("/")
        if not self.api_url.endswith("/v1"):
            self.api_url += "/v1"
        self._client = OpenAI(base_url=self.api_url, api_key="not-needed")
```

---

### 2.4 Hybrid Knowledge Graph & Dense/Lexical Vector Retrieval

- **`neo4j` + `psycopg2`**: Dual Knowledge Graph backends (`Neo4jProvider` for Cypher property graphs, `PostgreSQLProvider` for SQL fallback). `neo4j` is imported lazily inside `connect()` so lightweight CI runners stay fast.
- **`pgvector` + `faiss-cpu` + `sentence-transformers` + `rank-bm25`**: Embeds match summaries with `all-MiniLM-L6-v2` (default `FOOTBALL_EMBED_DEVICE=cpu` to preserve ~650 MB CUDA VRAM for YOLO), searches PostgreSQL `kb_vectors` using HNSW cosine distance (`<=>`) via a `ThreadedConnectionPool`, and fuses lexical `BM25Okapi` hits via Reciprocal Rank Fusion (RRF).

```python
# rag/providers/vector_provider.py — Thread-safe pgvector HNSW cosine retrieval
sql = (f"SELECT text, metadata, embedding <=> %s::vector AS dist "
       f"FROM {self.table} {clause} ORDER BY dist LIMIT %s")
with self._get_conn() as conn:
    with conn.cursor() as cur:
        cur.execute(sql, [literal, *params, k])
        rows = cur.fetchall()
```

---

### 2.5 Web API, GraphQL, Async ORM & Security

- **`fastapi` + `strawberry-graphql`**: Exposes REST endpoints (SSE chat, multipart streaming video uploads, HTTP `206 Partial Content` MP4 range streaming) alongside type-safe GraphQL queries (`teamProfile`, `leagueTeams`, `best11`, `scout`, `visionJobs`).
- **`SQLAlchemy` (`AsyncSession`) + `asyncpg` + `alembic` + `python-jose` + `bcrypt`**: Manages users, conversations, feedback overrides, and schema migrations asynchronously with 72-byte safe `bcrypt` password verification and HS256 JWTs.

```python
# api/main.py — Enterprise SaaS X-API-Key quota enforcement & OWASP headers
@app.middleware("http")
async def enterprise_observability_and_security_headers(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
    start = time.perf_counter()
    response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{(time.perf_counter() - start) * 1000.0:.2f}"
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    return response
```

---

### 2.6 Observability, Evaluation, MLOps & CI/CD

- **`langfuse` SDK v3 + `ragas` + `prometheus_client`**: Traces dual-RAG retrieval, Tactical Chat (`kb_tactical_chat`), and CV Vision SLM synthesis (`vision_tactical_slm_report`) directly to **Langfuse Cloud** (auto-detecting EU `cloud.langfuse.com` vs US `us.cloud.langfuse.com`), while `prometheus_client` publishes live Gauges for Grafana.
- **`mlflow` + `apache-airflow` + `dvc`**: Tracks GNN/SLM training experiments, validates Champion promotion gates with SHA-256 checksums (`models/upload_slm_hf.py`), and orchestrates automated weekly/24h data scraping, retraining, and API hot-reload.
- **`ruff` + `pylint` + `flynt` + `pytest`**: 4-stage CI pipeline (`10.00/10` Pylint, zero Ruff/Flynt issues) aided by PEP 562 `__getattr__` lazy loading in `rag/__init__.py` so non-CV unit tests run in ~6 seconds even without GPU wheels installed.

```python
# eval/langfuse_client.py — EU/US Cloud auto-region authentication & tracing
for cand_host in _candidate_hosts(primary_host):
    os.environ["LANGFUSE_HOST"] = cand_host
    os.environ["LANGFUSE_BASE_URL"] = cand_host
    client = Langfuse(public_key=pk, secret_key=sk, host=cand_host)
    if client is not None and client.auth_check():
        _CLIENT = client
        _STATUS = f"connected to {cand_host}"
        return _CLIENT
```

---

## 3. Data Pipeline & Preprocessing Engine

### 3.1 Data Sources & Collectors

The platform aggregates multi-source raw match and squad data:
1. **football-data.co.uk:** Results, shots, corners, fouls, cards, and referees across the top 5 European leagues (`Premier_League`, `La_Liga`, `Serie_A`, `Bundesliga`, `Ligue_1`).
2. **Understat:** Match-level expected goals ($xG$, $xGA$).
3. **Open-Meteo Weather API:** Hourly stadium temperature, precipitation, and wind speed.
4. **FBRef / football-data.org / API-Football:** Player-level positional statistics, Best XI shares, and scouting metrics.

### 3.2 Team Name Standardization Registry

`data/team_registry.py` implements league-scoped team name canonicalization to solve cross-source naming discrepancies across 167+ clubs.

```python
# data/team_registry.py
def normalize_text(text: str) -> str:
    """Strip accents and lower case for match-key lookups."""
    s = unicodedata.normalize("NFKD", str(text))
    s = "".join(c for c in s if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", s).strip().lower()

def normalize_team_name(name: str, league_code: Optional[str] = None) -> str:
    """Standardize a team name using league-scoped alias dictionary with fallback."""
    clean = normalize_text(name)
    if league_code and league_code in TEAM_ALIAS_MAP and clean in TEAM_ALIAS_MAP[league_code]:
        return TEAM_ALIAS_MAP[league_code][clean]
    for mapping in TEAM_ALIAS_MAP.values():
        if clean in mapping:
            return mapping[clean]
    return name.strip()
```

### 3.3 Feature Engineering & Memory-Safe Preprocessing

`data/preprocess.py` processes raw match CSVs (`20,263+` matches, `117` columns) using vectorized pandas `groupby` and strict temporal shifting (`shift(1)`) so rolling 5-match and cumulative form features never leak future goal outcomes.

```python
# Core of data/preprocess.py
for side, prefix in [("HomeTeam", "Home"), ("AwayTeam", "Away")]:
    grouped = df.groupby(side, observed=True)
    for raw_col, feat_name in stat_cols:
        if raw_col in df.columns:
            prior_stats = grouped[raw_col].shift(1)
            df[f"{prefix}{feat_name}_5"] = (
                prior_stats.rolling(window=5, min_periods=1).mean()
            )
```

---

## 4. Graph Construction — FootballGraphBuilder

`data/graph_builder.py` builds PyTorch Geometric graph tensors for transductive edge classification (`24` node features per team, `12` match shot/foul/corner edge features without goals, and recency `edge_time` scalars in years). For unseen or cross-league fixtures (Champions League, What-If simulations), `ONNXPredictionProvider` injects synthetic query edges on the fly.

---

## 5. Machine Learning & GNN Architectures

### 5.1 Edge Classification Formulation

Matches are directed edges $e_{ij} = (v_i \to v_j)$ from Home Team $v_i$ to Away Team $v_j$, classified into 3 outcomes: **Away Win (0)**, **Draw (1)**, **Home Win (2)**.

### 5.2 Shared EdgeClassifier MLP Head

```python
# models/gnn_models.py
class EdgeClassifier(nn.Module):
    """Concatenates source embedding, target embedding, and match edge features."""
    def __init__(self, node_embed_dim: int, edge_feat_dim: int, num_classes: int = 3, dropout: float = 0.3):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(node_embed_dim * 2 + edge_feat_dim, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, 64), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(64, num_classes),
        )

    def forward(self, node_embeds: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
        edge_repr = torch.cat([node_embeds[edge_index[0]], node_embeds[edge_index[1]], edge_attr], dim=-1)
        return self.mlp(edge_repr)
```

### 5.3 The Novel Architecture: TEA-GNN

`models/tea_gnn.py` implements the **Temporal Edge-Attention Network (`TEA_GNN_Model`)**, combining:
1. Edge-conditioned multi-head graph attention (`TemporalEdgeAttention`) with learned positive exponential time-decay (`F.softplus(self.decay_rate_raw)`).
2. `CrossLeagueContext`: Gated multi-head self-attention pooling across all 5 European leagues so cross-league fixtures share structural strength calibration.

```python
# models/tea_gnn.py (core attention decay)
if edge_time is not None:
    decay_rate = F.softplus(self.decay_rate_raw)
    alpha = alpha + (-decay_rate.unsqueeze(0) * edge_time.unsqueeze(-1))
alpha = softmax(alpha, index, ptr, size_i)
return (h_src_j + edge_embed) * alpha.unsqueeze(-1)
```

### 5.4 Model Architectural Comparison

| Architecture | Edge Features in Conv | Node Attention | Match Recency Decay | Cross-League Pooling |
|---|---|---|---|---|
| GCN / GraphSAGE / GIN | No | No | No | No |
| GAT | No | Node-only | No | No |
| EdgeConv / Hybrid | Yes | No | No | No |
| **TEA-GNN (Champion)** | **Full Match Embeddings** | **Edge-Conditioned** | **Learned Exponential** | **Gated Multi-Head** |

---

## 6. Live In-Match Prediction Module

### 6.1 Module Architecture & Data Flow

`rag/live_adjustment.py` and `api/services/live_prediction_service.py` dynamically condition `TEA-GNN` pre-match priors on live match events (minute, score, live $xG$, shots, SOT, corners, red cards):
`Pre-Match Prior` -> `Poisson Rate Inversion` -> `Live Pace Multiplier + Red-Card Penalty` -> `Remaining-Time Poisson Distribution` -> `Logistic Minute Blending` -> `Coach-Actionable SLM Advisory`.

### 6.2 Pure-Math Engine: Poisson Inversion & Conditioning

`rates_from_probs()` inverts `P_pre = {H, D, A}` via coordinate hill-climbing into expected goal rates $(\lambda_H, \lambda_A)$, then `conditional_remaining_probs()` integrates over Poisson future goal distributions added to the current scoreline.

### 6.3 Live Pace Multipliers & Logistic Blending

Weighted live pacing compares in-match per-minute stats (`xg: 0.35, sot: 0.25, shots: 0.20, corners: 0.10, fouls: 0.05, yellows: 0.05`) against each club's season baselines, applies a `-25%` output penalty per red card, and shifts weight smoothly from pre-match prior toward live math via:

$$w_{\text{live}}(\text{min}) = \frac{1}{1 + \exp\left(-\frac{\text{minute} - 45}{12}\right)}$$

---

## 7. RAG System & Two-Expert Orchestrator

`rag/rag_orchestrator.py` (`FootballRAGSystem`) coordinates two complementary experts:
- **Expert 1 (Quantitative):** Dynamic-batch `ONNXPredictionProvider` (`CUDAExecutionProvider`, fallback `GNNPredictionProvider`).
- **Expert 2 (Qualitative):** Fine-tuned `Qwen3-0.6B` / LLM provider grounded concurrently via a `ThreadPoolExecutor` querying both the **Knowledge Graph** and **Vector Store** (dual-RAG) inside traced `trace_step` spans flushed to Langfuse Cloud.

`rag/knowledge_base/kb.py` (`KnowledgeBase`) adds a lightweight, none-safe intent-classified Q&A facade backed by CSV, PostgreSQL `TeamProfileStore`, `BM25Okapi`, and dense vector hits.

---

## 8. Knowledge Graph & Vector Providers

- **Knowledge Graph (`rag/providers/kg_provider.py`):** Strategy factory supporting **Neo4j** (default in Docker: 167 Team nodes, Cypher relationship traversal) and **PostgreSQL** (`teams` & `matches` tables).
- **Vector Store (`rag/providers/vector_provider.py`):** Supports **pgvector** (`kb_vectors` table, `21,598+` vectors indexed via HNSW cosine similarity `<=>`, backed by `ThreadedConnectionPool`) and embedded **FAISS** fallback, using CPU-pinned `sentence-transformers/all-MiniLM-L6-v2` to keep GPU VRAM free for Vision and SLM.

---

## 9. Extensible LLM Provider Registry

`models/llm_providers/__init__.py` implements a clean Strategy + Registry factory (`LLM_REGISTRY`) supporting 8 providers across local GPU, sidecars, and cloud APIs:
- `vllm` (`VllmProvider` — default production sidecar serving `aliosama8399/football-analysisN` on port `8356 -> 8000`)
- `onnx` (`OnnxLLMProvider` — CUDA `onnxruntime-genai`)
- `trtllm` (`TrtLLMProvider`), `ollama`, `huggingface`, `openai`, `gemini`, `anthropic`.

---

## 10. API Infrastructure, Async Bridge & Auth

- **Lifespan & Startup (`api/main.py`):** Initializes Async Postgres ORM, seeds supervisor accounts, connects Neo4j/Postgres KG pool, loads `FootballRAGSystem` & `KnowledgeBase`, verifies `langfuse_status()`, and starts the 24h autonomous MLOps scheduler.
- **Lazy DI & Non-Blocking Threads (`api/dependencies.py`, `api/async_rag.py`):** Defer heavy ML/RAG imports until initialization and execute blocking PyTorch/FAISS/vLLM calls via `ThreadPoolExecutor` so FastAPI remains non-blocking.
- **Security (`api/auth.py`):** HS256 JWT bearer authentication + bcrypt password hashing (truncated safely to 72 bytes) + constant-time `X-Internal-Token` supervisor guard.

---

## 11. Business Logic & Repository Layer

Clean separation across `api/services/` and `api/repositories/`:
- **`PredictionService` & `LivePredictionService`**: Check supervisor match overrides, run Expert 1 GNN + Expert 2 LLM, parse variant JSON outputs cleanly.
- **`ChatService` & `ChatRepository`**: Persist user/assistant turns, inject a 6-message memory window, and stream SSE events (`stage`, `token`, `citations`, `done`).
- **`VisionApiService` & `VisionRepository`**: Chunk-stream video uploads (1 MB buffers), run async background worker jobs with cooperative cancellation (`POST /jobs/{id}/cancel`), store compressed `trajectories.jsonl.gz` + `vision_ledger.jsonl`, and serve HTTP `206` MP4 streams.
- **`Best11ApiService` & `ScoutRepository`**: Compute form/H2H-blended Best XI lineups and rank multi-league transfer targets filtering out low-minute cameos.

---

## 12. Tactical Camera Computer Vision & 90-Minute Streaming Engine

### 12.1 Bounded-RAM Rolling-Window Architecture & Presets

Unlike naive video pipelines that buffer an entire 90-minute match in memory, `TacticalVisionService` (`api/services/vision/service.py`) processes matches in **bounded rolling windows** (`window_size_frames = 360`, holding `< 150 MB` RAM even across `150,000+` source frames):
- **Sampling Presets:** `full_match_tactical` (`5 Hz`, unlimited `max_frames=0`), `full_match_fast` (`3 Hz`, unlimited), `clip_hd` (`12 Hz`, up to `450` frames), plus `start_minute`/`end_minute` range slicing and selectable `render_mode` (`full`, `highlights`, `none`).
- **O(1) Global Aggregation:** Streams each window's JPEG frames into a single-pass H.264 MP4 writer, persists gzip-compressed trajectories to disk, and accumulates weighted KPIs and 15-minute `TacticalPeriodSummary` buckets incrementally.

### 12.2 Pretrained Football Detectors, Tracking & COCO Comparison

`vision/pipeline/detector_tracker.py` (`FootballDetectorTracker`) supports live empirical benchmarking (`POST /api/v1/vision/compare-detectors`) between:
1. **`football_yolo11m`** (`martinjolif/yolo-football-player-detection`) — Recommended balanced detector separating `player`, `goalkeeper`, `referee`, and `ball`.
2. **`nafie_soccernet`** (`Mostafa-Nafie/Football-Object-Detection` YOLOv8m).
3. **`coco_baseline`** (`yolo11n.pt` generic person + sports ball).

Key stability fixes implemented in `FootballDetectorTracker`:
- `fp16: false` in `vision/config.yaml` (eliminated Turing GTX 1660 Ti `cu126` FP16 NaN bounding boxes) + `np.isfinite` safety guards.
- Class-agnostic `_deduplicate_person_boxes()` (`iou=0.60`) eliminating dual-class shadow tracks on overlapping players.
- Low-confidence pass-through (`track_low_conf=0.10`) into dual-backend ByteTrack, per-track EMA bbox smoothing (`alpha=0.45`), majority role voting, and up to 4-frame occlusion coasting.

### 12.3 32-Keypoint Pitch Homography & Off-Pitch Sideline Filtering

`vision/pipeline/homography.py` (`PitchHomographyMapper`) maps broadcast/tactical camera pixels onto FIFA's canonical `[105m x 68m]` coordinate plane:
- **Exact 32-Keypoint Layout & Turf-Viewport Validation:** Aligned with `roboflow/sports` (`0..31`), anchoring RANSAC validation and 4-corner EMA smoothing (`ema_alpha=0.25`) strictly inside `_turf_viewport_quad()` (`y = 0.34h..0.92h`) rather than sky/stadium corners, rejecting >18m homography spikes cleanly.
- **Off-Pitch Manager & Spare-Ball Filtering:** Previously, `project_point(..., clamp=True)` silently pulled technical-area managers, behind-goal staff, and spare sideline balls onto the pitch touchlines. Now:
  1. Homography runs **before** team kit clustering.
  2. `is_point_on_pitch()` checks **unclamped** metric projection bounds (`player_margin_x_m=1.0`, `player_margin_y_m=0.9`, widening `x` to `1.8m` inside goal mouths for goalkeepers).
  3. `is_foot_on_turf()` checks HSV green turf density around feet near borders or under trapezoid fallback.
  4. `select_on_pitch_ball()` inspects all ranked `last_ball_candidates` and picks the highest-scoring on-pitch match ball instead of higher-confidence off-pitch spare balls, preserving tracking continuity without poisoning `_last_ball_px`.

```python
# api/services/vision/service.py — Stage 2 pre-clustering off-pitch filter
H, H_inv, h_src = homography.get_homography(frame, r_idx, scene_info.clip_id)
players = _filter_person_group(frame, H, h_src, players)
gks = _filter_person_group(frame, H, h_src, gks, allow_gk_mouth=True)
refs = _filter_person_group(frame, H, h_src, refs)
ball = _filter_on_pitch_ball(frame, H, h_src, ball, use_detector_cands=True)
team_extractor.assign_teams(frame, scene_info.clip_id, players, gks)
```

### 12.4 Hybrid Team Kit Extraction, Passing Networks & Half-Time Normalization

- **Team Extraction (`vision/pipeline/team_classifier.py`):** Crops inner upper torsos, strips pitch-green pixels in HSV (with corner-cluster fallback), clusters CIE-LAB colors weighted `[0.45, 1.35, 1.35]` via `cv2.kmeans`, locks majority votes per clip via `harmonize_clip_tracks()`, and assigns goalkeepers to the nearest team half.
- **Passing Networks (`vision/analytics/team_network.py`):** Locks top-10 persistent outfield roles via Hungarian assignment, builds Delaunay + MST structural meshes with temporal edge hysteresis (`enter>=0.45, exit<0.22`), tracks live carrier lanes and 2-frame-persisted `>16m` defensive channel gaps, detects **half-time side swaps** across windows via `infer_window_attack_dirs()`, and normalizes display coordinates consistently.

### 12.5 Comparative Rule Engine, Single-Pass Video & Sequential SLM Handoff

- **Comparative Strengths & Weaknesses (`vision/analytics/tactical_rules.py`):** Evaluates Team A vs Team B using **scale-invariant match rates** (turnover %, exposed-gap % of defending frames, progressive/final-third rates, block posture, hub zone, channel asymmetry, H1->H2 trends) via `evaluate_matchup()`, ensuring non-duplicate, team-specific tactical cards.
- **Single-Pass Streaming & Sequential SLM (`vision/viz/annotator.py`, `vision/analytics/slm_bridge.py`):** Streams annotated MP4 frames directly to `ffmpeg`, frees GPU YOLO + Keypoint VRAM (`detector.release()`, `homography.release()`, `torch.cuda.empty_cache()`), and then invokes the fine-tuned SLM (with deterministic synthesis fallback) logged as a traced `vision_tactical_slm_report` generation in Langfuse Cloud.

---

## 13. Enterprise SaaS Cockpit, Simulator, Scouting & Scrollable HUD

`api/static/index.html`, `api/static/app.js`, and `api/static/style.css` implement an 11-tab Cyber-Green dark tactical dashboard featuring:
- **Scrollable Sidebar (`.hud-nav`) & Live System Status HUD:** Flex `min-height: 0` + `overflow-y: auto` + `flex-shrink: 0` prevents icon clipping on 720p/1080p laptop screens, while `#connection-status` polls `/api/v1/health` live to show `KG: NEO4J | VECTOR: PGVECTOR | LANGFUSE: CLOUD LIVE`.
- **Tactical Cam League & Team Dropdowns:** Cross-league (`All Top 5 Leagues`) and single-league filters dynamically populated via GraphQL `leagueTeams`, plus live MB XHR upload progress bars, cancel job button, 2D interactive pitch network tabs (`NET`, `ATTACK SHAPE`, `DEFENCE BLOCK`), and chronological 15-minute timelines.
- **Enterprise SaaS & Workspace API (`SaaSTenantManager`):** Self-serve `free` / `pro` / `club_enterprise` plans, `fk_live_` SHA-256 hashed B2B API keys, and per-minute / daily sliding-window quotas (`X-RateLimit-*`).
- **What-If Simulator, Champion-Challenger Shadow & Pre-Match Dossiers:** Counterfactual formation/pressing simulations, side-by-side Champion vs Challenger scoring, Best XI pitch visualizer, and SSE streaming Tactical Chat.

---

## 14. Observability, Langfuse Cloud v3, MLOps & GitHub Actions CI/CD

### 14.1 Langfuse Cloud v3 Integration

`docker-compose.yml` passes `.env` credentials (`LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY`, `LANGFUSE_BASE_URL`) into `fastapi` and `bento`, `entrypoint.sh` auto-installs `langfuse>=3.0.0`, and `eval/langfuse_client.py` automatically probes both EU (`https://cloud.langfuse.com`) and US (`https://us.cloud.langfuse.com`) endpoints with `auth_check()`. Traces are opened and explicitly flushed after every live **Prediction** (`rag_query_pipeline`), **Tactical Chat** (`kb_tactical_chat`), and **Tactical Cam SLM Report** (`vision_tactical_slm_report`).

### 14.2 Airflow, MLflow & GitHub Actions CI/CD

- **Airflow DAGs (`data/dags/`):** `football_master_pipeline_dag.py` and `football_gnn_mlflow_dag.py` schedule automated match/player scraping, GNN retraining, Unsloth SLM fine-tuning, season-end Champion release gating with SHA-256 verification (`models/upload_slm_hf.py`), and `POST /api/v1/admin/reload`.
- **GitHub Actions (`.github/workflows/ci_cd.yml`):** 4-job pipeline enforcing `ruff` syntax/AST checks, `pylint` (`10.00/10`), `flynt` f-string checks, Airflow DAG AST validation, and `pytest` unit execution in lightweight runners.

---

## 15. Design Patterns & SOLID Principles

1. **Domain Facade + Application Service + Repository:** `VisionApiService` (job lifecycle) -> `TacticalVisionService` (streaming CV orchestration) -> `VisionRepository` (media & ledger persistence).
2. **Strategy + Factory Registry:** `BaseDetectorProvider`, `BaseHomographyProvider`, `BaseKGProvider`, `BaseVectorProvider`, `BasePredictionProvider`, `BaseLLMProvider`.
3. **Adapter Pattern:** `AsyncRAGWrapper` bridges synchronous PyTorch/FAISS/vLLM calls onto FastAPI async routes; `_update_tracker()` adapts across `sv.ByteTrack` (`0.25.x`) and Ultralytics `BYTETracker` (`0.32.x`).
4. **Pure-Function Rule Engine:** `vision/analytics/tactical_rules.py` evaluates rate-normalized snapshots deterministically with zero side effects.
5. **Lazy Module Boundaries (PEP 562):** `__getattr__` in `rag/__init__.py` and `rag/providers/__init__.py` plus `TYPE_CHECKING` guards decouple lightweight API/auth unit tests from multi-GB GPU libraries.

---

## 16. Concurrency, 6 GB VRAM Budget & Production Gotchas

1. **Single 6 GB GPU Sequential Handoff:** YOLO (`imgsz=960`), Keypoints (`imgsz=640`), MiniLM (`FOOTBALL_EMBED_DEVICE=cpu`), and `Qwen3-0.6B` (`vllm --gpu-memory-utilization 0.60`) cannot reside in CUDA memory simultaneously during full-match video analysis. `TacticalVisionService` releases CV detectors and empties CUDA cache before Stage 7 SLM synthesis.
2. **Turing GTX 1660 Ti (`cu126`) FP16 Overflow:** YOLO FP16 / `quantize=16` produced NaN bounding boxes inside Docker (`56/65` boxes); keeping `fp16: false` in `vision/config.yaml` and guarding `np.isfinite` restores clean detections.
3. **Windows `sklearn.KMeans` OpenBLAS Conflict:** Replaced `sklearn.cluster.KMeans` in `HybridTeamExtractor` with OpenCV `cv2.kmeans` and explicit `Optional[bool]` typing.
4. **OpenCV H.264 Codec Portability:** Windows `cv2.VideoWriter("avc1")` fails without OpenH264; piping raw frames via `imageio-ffmpeg` (`libx264`, `+faststart`) ensures instant Chrome/Edge/HTML5 video seeking.
5. **Container `docker compose up -d` vs `docker restart`:** Updating `.env` or `docker-compose.yml` environment variables requires `docker compose up -d bento` (recreation) rather than `docker restart`, without passing `--build`.
6. **Bcrypt 72-Byte Safety & Non-Blocking Thread Pool:** Passwords are byte-truncated safely to 72 bytes; blocking ML inference runs inside bounded thread pools (`max_workers=4`).

---

*End of Technical Book (v3.0) — Football Tactical Intelligence & RAG Platform*
