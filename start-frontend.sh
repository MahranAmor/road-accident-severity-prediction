#!/bin/bash
# Start Frontend Server

echo "Starting Frontend Server..."
echo ""
echo "Frontend will be available at: http://localhost:3000"
echo ""
echo "Make sure the backend is running on http://localhost:8000"
echo ""

cd "$(dirname "$0")/frontend/src"
python -m http.server 3000
