"""
Audit Routes — تقرير مقاومة الكشف عبر API
"""

from fastapi import APIRouter, File, UploadFile, Form
import tempfile, os
from pathlib import Path
from core.phantom_key import PhantomKey
from attacks.attack_suite import AttackSuite

router = APIRouter()


@router.post("/resistance")
async def audit_resistance(
    file: UploadFile = File(...),
    key_file: UploadFile = File(...),
):
    """
    تشغيل مجموعة الهجمات الكاملة على ملف محمي وإرجاع التقرير.
    """
    ext = Path(file.filename).suffix.lower()
    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, f"test{ext}")
        key_path = os.path.join(tmpdir, "key.json")

        with open(in_path, "wb") as f:
            f.write(await file.read())
        with open(key_path, "wb") as f:
            f.write(await key_file.read())

        key = PhantomKey.load(key_path)
        suite = AttackSuite()
        report = suite.run_all(in_path, key)

    results = []
    for r in report.results:
        results.append({
            "attack": r.name,
            "detectable": r.is_detectable,
            "surviving": r.is_surviving,
            "score": round(r.score, 4),
            "status": "✓ آمن" if (r.is_surviving and not r.is_detectable) else "✗ فشل",
        })

    passed = sum(1 for r in report.results if r.is_surviving and not r.is_detectable)
    return {
        "file": file.filename,
        "total_attacks": len(results),
        "passed": passed,
        "failed": len(results) - passed,
        "resistance_score": f"{passed / len(results):.1%}",
        "results": results,
    }
