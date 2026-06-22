"""
Verify Routes — التحقق من البصمة عبر API
"""

from fastapi import APIRouter, File, UploadFile, Form, HTTPException
import tempfile, os, json
from pathlib import Path
from core.phantom_key import PhantomKey
from verify.extractor import PhantomExtractor

router = APIRouter()
_extractor: PhantomExtractor = None

def get_extractor() -> PhantomExtractor:
    global _extractor
    if _extractor is None:
        _extractor = PhantomExtractor(model_path="pretrained/phantom_best.pt")
    return _extractor


@router.post("/")
async def verify_file(
    file: UploadFile = File(..., description="الملف المشتبه به"),
    key_file: UploadFile = File(..., description="ملف المفتاح السري (.json)"),
    export_proof: bool = Form(False),
):
    """
    التحقق من وجود البصمة في ملف.
    يتطلب ملف المفتاح السري للمالك — بدونه التحقق مستحيل.
    """
    ext = Path(file.filename).suffix.lower()

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, f"suspect{ext}")
        key_path = os.path.join(tmpdir, "key.json")

        with open(in_path, "wb") as f:
            f.write(await file.read())
        with open(key_path, "wb") as f:
            f.write(await key_file.read())

        key = PhantomKey.load(key_path)
        extractor = get_extractor()
        result = extractor.verify(in_path, key)

        response = {
            "is_match": result.is_match,
            "confidence": round(result.confidence, 4),
            "owner": result.owner,
            "content_id": result.content_id,
            "media_type": result.media_type,
        }

        if export_proof and result.is_match:
            proof_path = f"/tmp/proof_{key.owner}_{key.content_id}.pdf"
            result.export_legal_proof(proof_path)
            response["proof_file"] = proof_path

    return response
