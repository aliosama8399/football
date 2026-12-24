#!/bin/bash
set -e

echo "==> [Entrypoint] Zero-CLI Automated Container Bootstrap Starting..."

# 0. Self-healing Tactical Vision CV wheels for GPU images (skipped on slim Cloud/Cloider builds)
if [ "${DISABLE_VISION_BOOTSTRAP:-0}" != "1" ]; then
    if ! python -c "import cv2, supervision, deprecate, av, polars, lap, ultralytics, torchvision, imageio_ffmpeg" >/dev/null 2>&1; then
        echo "==> [Entrypoint] Installing missing Tactical Vision CV wheels into /app/.venv..."
        uv pip install --python /app/.venv/bin/python --index-url https://download.pytorch.org/whl/cu126 --no-deps "torchvision==0.28.0" && \
        uv pip install --python /app/.venv/bin/python "opencv-python-headless>=4.10.0" "imageio-ffmpeg>=0.5.1" "supervision>=0.25.0" "polars>=0.20.0" "lap>=0.5.12" "py-cpuinfo" "ultralytics-thop>=2.2.4" "seaborn" && \
        uv pip install --python /app/.venv/bin/python --no-deps "ultralytics>=8.3.0" || \
        echo "==> [Entrypoint] Warning: Vision CV wheel bootstrap deferred."
    fi
else
    echo "==> [Entrypoint] DISABLE_VISION_BOOTSTRAP=1: skipping heavy CV wheel install (slim Cloud mode)."
fi

# 0b. Self-healing Langfuse Cloud SDK installation (without full image rebuild)
if ! python -c "import langfuse" >/dev/null 2>&1; then
    echo "==> [Entrypoint] Installing Langfuse Cloud SDK into /app/.venv..."
    uv pip install --python /app/.venv/bin/python "langfuse>=3.0.0" || \
    echo "==> [Entrypoint] Warning: Langfuse SDK bootstrap deferred."
fi

# 1. Ensure processed dataset and tactical profiles exist if raw data is present
if [ ! -f "/app/data/processed/processed_matches.csv" ]; then
    echo "==> [Entrypoint] processed_matches.csv missing; running data/preprocess.py..."
    python data/preprocess.py || echo "==> [Entrypoint] preprocess.py skipped or deferred."
fi

if [ ! -f "/app/rag/knowledge_base/team_tactics.json" ] && [ -f "/app/data/processed/processed_matches.csv" ]; then
    echo "==> [Entrypoint] team_tactics.json missing; running data/extract_tactics.py..."
    python data/extract_tactics.py || echo "==> [Entrypoint] extract_tactics.py skipped or deferred."
fi

# 2. Auto-export dynamic-batch ONNX GNN artifact if checkpoint exists and ONNX is missing
if [ ! -f "/app/models/onnx/tea_gnn.onnx" ] && [ -f "/app/models/checkpoints/tea_gnn_best.pt" ]; then
    echo "==> [Entrypoint] Exporting dynamic-batch ONNX GNN model (models/onnx/tea_gnn.onnx)..."
    python models/export_gnn.py --dynamic || echo "==> [Entrypoint] ONNX GNN export skipped or deferred."
fi

# 3. Seed PostgreSQL relational tables (matches, teams, match_corrections, team_overrides)
echo "==> [Entrypoint] Checking & auto-seeding PostgreSQL matches & teams knowledge base..."
python -c "
import os, subprocess, sys
try:
    import psycopg2
    dsn = os.getenv('POSTGRES_DSN', 'postgresql://postgres:123@postgres:5432/football_rag')
    conn = psycopg2.connect(dsn)
    with conn.cursor() as cur:
        cur.execute(\"SELECT to_regclass('teams'), to_regclass('matches')\")
        t_exists, m_exists = cur.fetchone()
        if t_exists and m_exists:
            cur.execute('SELECT COUNT(*), COUNT(DISTINCT name) FROM teams')
            t_cnt, t_dist = cur.fetchone()
            cur.execute('SELECT COUNT(*) FROM matches')
            m_cnt = cur.fetchone()[0]
        else:
            t_cnt, t_dist, m_cnt = 0, 0, 0
    conn.close()
    if t_cnt >= 160 and m_cnt > 0 and t_cnt == t_dist:
        print(f'==> [Entrypoint] PostgreSQL already populated ({t_cnt} teams, {m_cnt} matches).')
    else:
        print(f'==> [Entrypoint] PostgreSQL needs seed/repair (teams={t_cnt}, distinct={t_dist}, matches={m_cnt}); running rag/build_postgres_db.py...')
        rc = subprocess.run([sys.executable, 'rag/build_postgres_db.py'], check=False).returncode
        if rc != 0:
            print(f'==> [Entrypoint] PostgreSQL seed exited with {rc}.')
except Exception as e:
    print(f'==> [Entrypoint] PostgreSQL check/seed error: {e}')
" || echo "==> [Entrypoint] PostgreSQL seed completed or skipped."

# 4. Seed Neo4j Knowledge Graph if KG_PROVIDER is neo4j and Neo4j is reachable
if [ "${KG_PROVIDER}" = "neo4j" ]; then
    echo "==> [Entrypoint] Checking & auto-seeding Neo4j Knowledge Graph..."
    python -c "
import os
try:
    from neo4j import GraphDatabase
    uri = os.getenv('NEO4J_URI', 'bolt://neo4j:7687')
    user = os.getenv('NEO4J_USER', 'neo4j')
    pw = os.getenv('NEO4J_PASSWORD', 'password')
    driver = GraphDatabase.driver(uri, auth=(user, pw))
    with driver.session() as s:
        cnt = s.run('MATCH (t:Team) RETURN count(t) AS c').single()['c']
    driver.close()
    if cnt == 0:
        import subprocess
        print('==> [Entrypoint] Neo4j has 0 Team nodes; running rag/build_neo4j_kg.py...')
        subprocess.run(['python', 'rag/build_neo4j_kg.py'], check=False)
    else:
        print(f'==> [Entrypoint] Neo4j already populated ({cnt} Team nodes).')
except Exception as e:
    print(f'==> [Entrypoint] Neo4j check deferred (FastAPI startup will retry): {e}')
" || true
fi

# 5. Seed pgvector HNSW index if VECTOR_PROVIDER is pgvector and table is empty
if [ "${VECTOR_PROVIDER}" = "pgvector" ]; then
    echo "==> [Entrypoint] Checking & auto-seeding pgvector index..."
    python -c "
import os
try:
    import psycopg2
    dsn = os.getenv('POSTGRES_DSN', 'postgresql://postgres:123@postgres:5432/football_rag')
    conn = psycopg2.connect(dsn)
    with conn.cursor() as cur:
        cur.execute(\"SELECT to_regclass('kb_vectors')\")
        exists = cur.fetchone()[0] is not None
        cnt = 0
        if exists:
            cur.execute('SELECT COUNT(*) FROM kb_vectors')
            cnt = cur.fetchone()[0]
    conn.close()
    if cnt == 0:
        import subprocess
        print('==> [Entrypoint] pgvector kb_vectors has 0 rows; running rag/build_pgvector_index.py...')
        subprocess.run(['python', 'rag/build_pgvector_index.py'], check=False)
    else:
        print(f'==> [Entrypoint] pgvector already populated ({cnt} vectors).')
except Exception as e:
    print(f'==> [Entrypoint] pgvector check deferred (FastAPI startup will retry): {e}')
" || true
fi

echo "==> [Entrypoint] Bootstrap complete. Launching main command: $@"
exec "$@"
