# OLD CODE - DO NOT USE

This `src/` folder contains the original/legacy code.

## ⚠️ This code is deprecated!

**Please use the new organized structure:**

- **Backend API**: `/backend/app/main.py`
- **Frontend**: `/frontend/src/`

## How to run the new version:

### Backend:
```bash
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

Or simply double-click: `start-backend.bat` (Windows) or `start-backend.sh` (Linux/Mac)

### Frontend:
```bash
cd frontend/src
python -m http.server 3000
```

Or simply double-click: `start-frontend.bat` (Windows) or `start-frontend.sh` (Linux/Mac)

---

The files in this folder are kept for reference only and will be removed in future updates.
