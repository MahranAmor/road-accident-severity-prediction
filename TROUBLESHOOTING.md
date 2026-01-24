# Browser Connection Issues - Troubleshooting Guide

## 🔍 Quick Diagnostics

### Test Connection Page
Open this file in your browser to diagnose the issue:
```
frontend/src/test-connection.html
```

Or navigate to: http://localhost:3000/test-connection.html (if frontend server is running)

---

## ✅ Step-by-Step Fix

### 1. **Start Backend First**

```bash
# In terminal 1 - Start backend
cd d:\sca\road-accident-severity-prediction
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

**Test it works:**
- Open browser: http://localhost:8000/health
- Should see: `{"status": "healthy", "version": "1.0.0"}`

---

### 2. **Start Frontend Second**

```bash
# In terminal 2 - Start frontend
cd d:\sca\road-accident-severity-prediction\frontend\src
python -m http.server 3000
```

**Test it works:**
- Open browser: http://localhost:3000/test-connection.html
- Click "Test Backend Connection"

---

### 3. **Open Main Application**

After both servers are running:
- Open: http://localhost:3000/index.html
- Or: http://localhost:3000/

---

## 🐛 Common Issues & Solutions

### Issue 1: "Cannot connect to backend"
**Symptoms:** Frontend can't reach backend, fetch errors

**Solutions:**
1. Make sure backend is running on port 8000
   ```bash
   # Check if backend is running
   curl http://localhost:8000/health
   ```

2. Check if another program is using port 8000
   ```bash
   netstat -ano | findstr :8000
   ```

3. Try changing backend to run on 0.0.0.0 instead of 127.0.0.1
   ```bash
   python -m uvicorn backend.app.main:app --reload --host 0.0.0.0 --port 8000
   ```

---

### Issue 2: "CORS policy" error
**Symptoms:** Browser console shows CORS error

**Solution:** The backend already has CORS enabled for all origins. If still seeing errors:

1. Clear browser cache (Ctrl+Shift+Delete)
2. Try in incognito/private mode
3. Restart both servers

---

### Issue 3: "404 Not Found" for API calls
**Symptoms:** API endpoints return 404

**Check:**
- Backend URL is correct: `http://localhost:8000`
- API endpoints start with `/api/v1/`
- Full URL example: `http://localhost:8000/api/v1/features`

---

### Issue 4: Frontend shows blank page
**Symptoms:** Page loads but nothing appears

**Solutions:**
1. Open browser console (F12) and check for errors
2. Make sure you're accessing the correct URL:
   - ✅ http://localhost:3000/index.html
   - ❌ file:///d:/sca/... (file:// URLs won't work)

3. Check if Python HTTP server is running:
   ```bash
   cd frontend/src
   python -m http.server 3000
   ```

---

### Issue 5: "Model not available" error
**Symptoms:** Backend starts but predictions fail

**Solution:**
1. Check if model file exists:
   ```bash
   # Should exist
   models/xgb_model.joblib
   ```

2. If missing, train the model by running the notebook:
   - Open: `notebooks/final Model.executed.ipynb`
   - Run all cells
   - Model will be saved automatically

3. Or use the training endpoint:
   ```bash
   curl -X POST http://localhost:8000/api/v1/train
   ```

---

## 🎯 Quick Test Checklist

Run these commands to verify everything:

```bash
# 1. Backend health check
curl http://localhost:8000/health

# 2. Get features
curl http://localhost:8000/api/v1/features

# 3. Test prediction
curl -X POST http://localhost:8000/api/v1/predict \
  -H "Content-Type: application/json" \
  -d "{\"features\": {\"agg\": 2, \"col\": 1, \"nb_usagers\": 2, \"nb_vehicules\": 1, \"v1\": 50, \"plan\": 1, \"situ\": 1, \"vma\": 50}}"
```

---

## 📞 Still Not Working?

1. **Check backend logs** - Look at the terminal running the backend for error messages

2. **Check browser console** (F12) - Look for JavaScript errors

3. **Verify ports**:
   - Backend should be on port 8000
   - Frontend should be on port 3000

4. **Try alternate method** - Use VS Code Live Server extension:
   - Install "Live Server" extension
   - Right-click `frontend/src/index.html`
   - Choose "Open with Live Server"
   - It will open on a different port (usually 5500)

5. **Update frontend API URL** if using different port:
   - Edit `frontend/src/app.js`
   - Change line 1: `const API_BASE = 'http://localhost:8000/api/v1'`

---

## 🔄 Complete Restart

If nothing works, try a complete restart:

```bash
# 1. Stop all servers (Ctrl+C in terminals)

# 2. Kill any lingering Python processes
# Windows:
taskkill /F /IM python.exe

# 3. Start fresh
cd d:\sca\road-accident-severity-prediction

# 4. Backend
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000

# 5. In new terminal - Frontend
cd frontend/src
python -m http.server 3000

# 6. Open: http://localhost:3000/test-connection.html
```
