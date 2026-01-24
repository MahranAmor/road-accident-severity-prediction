# 🚀 START HERE - Getting Your Application Running

## 📋 Simple 3-Step Process

### Step 1️⃣: Start Backend (Port 8000)

**Windows - Just double-click:**
```
start-backend.bat
```

**Or manually in terminal:**
```bash
cd d:\sca\road-accident-severity-prediction
python -m uvicorn backend.app.main:app --reload --host 127.0.0.1 --port 8000
```

**✅ You'll see:**
```
INFO:     Uvicorn running on http://127.0.0.1:8000
INFO:     Application startup complete.
```

**🧪 Test it works:**
Open browser → http://localhost:8000/health
Should show: `{"status": "healthy", "version": "1.0.0"}`

---

### Step 2️⃣: Start Frontend (Port 3000)

**IMPORTANT:** Open a **NEW terminal window** (don't close backend!)

**Windows - Just double-click:**
```
start-frontend.bat
```

**Or manually in new terminal:**
```bash
cd d:\sca\road-accident-severity-prediction\frontend\src
python -m http.server 3000
```

**✅ You'll see:**
```
Serving HTTP on :: port 3000 (http://[::]:3000/) ...
```

**Browser will automatically open!**

---

### Step 3️⃣: Use the Application

**Option A - Test Connection (Recommended First Time):**
```
http://localhost:3000/test-connection.html
```
- Click each test button
- All should show ✅ green checkmarks

**Option B - Main Application:**
```
http://localhost:3000/index.html
```
or simply:
```
http://localhost:3000/
```

---

## 🎯 What You Should See

### Backend Terminal:
```
INFO:     Started server process [12345]
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

### Frontend Terminal:
```
Serving HTTP on :: port 3000 (http://[::]:3000/) ...
```

### Browser - Test Page:
```
✅ Backend is running!
✅ Health endpoint working!
✅ Features endpoint working!
✅ Prediction endpoint working!
```

---

## ❌ Something Wrong?

### Problem: "Backend is NOT running"

**Fix:**
1. Make sure you ran `start-backend.bat`
2. Wait for "Application startup complete" message
3. Check if port 8000 is free:
   ```bash
   netstat -ano | findstr :8000
   ```
4. If port is busy, kill the process or change port

### Problem: "Cannot connect to backend"

**Fix:**
1. Backend must start BEFORE frontend
2. Check backend URL in browser: http://localhost:8000/health
3. If page doesn't load, backend isn't running
4. Read error messages in backend terminal

### Problem: "Frontend shows blank page"

**Fix:**
1. Don't open file directly (file:///) - won't work!
2. Must use HTTP server (port 3000)
3. Check correct URL: http://localhost:3000/index.html
4. Press F12 to open browser console, check for errors

### Problem: "CORS error" in browser console

**Fix:**
1. This should not happen (CORS is enabled)
2. Clear browser cache: Ctrl+Shift+Delete
3. Try incognito/private mode
4. Make sure URLs are exactly:
   - Backend: http://localhost:8000
   - Frontend: http://localhost:3000

---

## 🆘 Still Not Working?

Run the automated test:
```
Double-click: test-system.bat
```

Or read the full troubleshooting guide:
```
Open: TROUBLESHOOTING.md
```

---

## 💡 Pro Tips

1. **Keep both terminals open** - You need both servers running
2. **Start backend first** - Frontend needs backend to be ready
3. **Use test page first** - Easier to diagnose issues
4. **Check browser console** - Press F12 to see errors
5. **Read terminal messages** - Errors will show there

---

## 📁 Quick Reference

| Component | URL | File |
|-----------|-----|------|
| Backend API | http://localhost:8000 | `backend/app/main.py` |
| API Docs | http://localhost:8000/api/docs | Auto-generated |
| Health Check | http://localhost:8000/health | Endpoint |
| Frontend App | http://localhost:3000/index.html | `frontend/src/index.html` |
| Test Page | http://localhost:3000/test-connection.html | Diagnostic tool |

---

## 🎓 Understanding the Structure

```
You have TWO separate servers:

1. BACKEND (Port 8000)
   └─ Python FastAPI
   └─ ML Model
   └─ Handles predictions

2. FRONTEND (Port 3000)
   └─ HTML/JavaScript
   └─ User interface
   └─ Calls backend API

They communicate via HTTP!
```

---

## ✨ Everything Working?

Congratulations! 🎉

You can now:
- Enter accident data in the form
- Click "Predict Severity"
- See the prediction results
- Use API docs to explore endpoints

**Next Steps:**
- Try the sample data button
- Explore the notebooks for model training
- Read API_DOCUMENTATION.md for endpoint details
- Modify the code and see changes (auto-reload enabled!)

---

Need help? Check [TROUBLESHOOTING.md](TROUBLESHOOTING.md)
