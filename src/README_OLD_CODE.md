# IMPORTANT: This is old code - Use /backend instead!
# This file is kept for reference only.
# New API is in: backend/app/main.py

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
import pandas as pd
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from xgboost import XGBClassifier
import os

print("⚠️  WARNING: This is the OLD API file.")
print("⚠️  Please use the NEW backend: backend/app/main.py")
print("⚠️  Run: python -m uvicorn backend.app.main:app --reload")

# Rest of the old code remains for reference...
