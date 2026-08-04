#!/bin/bash
# Lanza PubStats.
# La API key se toma (en orden): .env local del proyecto, variables de
# entorno ya exportadas, o se ingresa por la interfaz web (campo password).
cd "$(dirname "$0")"

if [ -f .env ]; then
    set -a
    # shellcheck disable=SC1091
    source .env
    set +a
fi

exec ./venv/bin/streamlit run app.py --server.port 8501 --server.headless true --server.address localhost
