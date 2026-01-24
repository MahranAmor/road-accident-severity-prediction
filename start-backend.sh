#!/bin/bash
# Start Backend Server

echo "Starting Backend API Server..."
echo ""
echo "Backend will be available at: http://localhost:8000"
echo "API Documentation: http://localhost:8000/api/docs"
echo ""

cd "$(dirname "$0")"
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
