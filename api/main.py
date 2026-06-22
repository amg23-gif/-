"""
Neural Phantom API — FastAPI REST Interface
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
import tempfile, os, shutil
from loguru import logger

from api.routes import embed, verify, audit

app = FastAPI(
    title="Neural Phantom API",
    description="نظام البصمة الخفية غير القابلة للكشف — Adversarial Steganography Engine",
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(embed.router, prefix="/api/v1/embed", tags=["تضمين البصمة"])
app.include_router(verify.router, prefix="/api/v1/verify", tags=["التحقق"])
app.include_router(audit.router, prefix="/api/v1/audit", tags=["تقرير المقاومة"])


@app.get("/")
async def root():
    return {
        "system": "Neural Phantom",
        "version": "2.0.0",
        "status": "operational",
        "description": "Adversarial steganography — undetectable by FFT, MFCC, pHash, DWT, SRNet",
        "docs": "/docs",
    }


@app.get("/health")
async def health():
    import torch
    return {
        "status": "ok",
        "cuda": torch.cuda.is_available(),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
    }
