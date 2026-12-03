#!/bin/sh
# Start the API in the background and the Streamlit UI in the foreground.
set -e
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 &
exec streamlit run ui/streamlit_app.py --server.address 0.0.0.0 --server.port "${PORT:-8501}" --server.headless true
