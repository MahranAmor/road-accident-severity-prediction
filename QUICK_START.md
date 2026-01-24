# Quick Start Guide

## 🚀 Run the Application (2 Simple Steps)

### Step 1: Start the Backend

**Windows:**
```bash
# Double-click this file:
start-backend.bat
```

**Linux/Mac:**
```bash
chmod +x start-backend.sh
./start-backend.sh
```

**Or manually:**
```bash
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

✅ Backend running at: http://localhost:8000
📖 API Docs: http://localhost:8000/api/docs

---

### Step 2: Start the Frontend

**Windows:**
```bash
# Double-click this file:
start-frontend.bat
```

**Linux/Mac:**
```bash
chmod +x start-frontend.sh
./start-frontend.sh
```

**Or manually:**
```bash
cd frontend/src
python -m http.server 3000
```

✅ Frontend running at: http://localhost:3000

---

## 📁 Project Organization

```
📦 road-accident-severity-prediction
│
├── 🔧 backend/              ← Backend API code (FastAPI)
│   ├── app/                 ← API routes and main app
│   ├── core/                ← Configuration
│   ├── models/              ← Data schemas
│   ├── services/            ← Business logic (ML model)
│   └── utils/               ← Helper functions
│
├── 🎨 frontend/             ← Frontend code (HTML/JS/CSS)
│   └── src/                 ← Web interface files
│       ├── index.html       ← Main page
│       ├── app.js           ← API calls logic
│       └── styles.css       ← Styling
│
├── 📊 data/                 ← Dataset files
│   └── dataset_final_processed.csv
│
├── 🤖 models/               ← Trained ML models
│   └── xgb_model.joblib
│
├── 📓 notebooks/            ← Jupyter notebooks
│   ├── Analyze_accident.ipynb
│   └── final Model.executed.ipynb
│
├── ✅ tests/                ← Test suite
│   ├── unit/
│   └── integration/
│
└── 📜 scripts/              ← Utility scripts
    └── save_model.py
```

---

## 🎯 What's Different?

### ✅ Backend (New: `/backend`)
- **Clean architecture** with separation of concerns
- **FastAPI** with automatic API documentation
- **Environment configuration** for settings
- **Proper logging** and error handling
- **Testable code** structure

### ✅ Frontend (New: `/frontend/src`)
- **Separated from backend** for clarity
- **Updated API calls** to communicate with FastAPI
- **Modern styling** and better UX
- **Easy to serve** with any web server

### ⚠️ Old Code (Keep for reference)
- `/src/` - Old backend code (deprecated)
- `/static/` - Old frontend code (deprecated)
- README files added to guide you to new code

---

## 💡 Tips

1. **Always run backend first**, then frontend
2. **Check API docs** at http://localhost:8000/api/docs to explore endpoints
3. **Use the test suite** to verify everything works: `pytest`
4. **Frontend talks to backend** via http://localhost:8000/api/v1

---

## 🐛 Troubleshooting

**Backend won't start?**
- Make sure Python 3.8+ is installed
- Install dependencies: `pip install -r requirements.txt`
- Check if port 8000 is free

**Frontend can't reach backend?**
- Ensure backend is running on port 8000
- Check browser console for errors
- Verify CORS is enabled (it is by default)

**Model not found?**
- Ensure `models/xgb_model.joblib` exists
- If not, train the model using notebooks
- Or run the training endpoint: `POST /api/v1/train`
