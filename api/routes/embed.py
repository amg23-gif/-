"""
Embed Routes — تضمين البصمة عبر API
"""

from fastapi import APIRouter, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse
import tempfile, os
from core.phantom_key import PhantomKey
from audio.audio_phantom import AudioPhantom
from video.video_phantom import VideoPhantom
from pathlib import Path

router = APIRouter()

_audio_phantom: AudioPhantom = None
_video_phantom: VideoPhantom = None

def get_audio_phantom() -> AudioPhantom:
    global _audio_phantom
    if _audio_phantom is None:
        _audio_phantom = AudioPhantom(model_path="pretrained/phantom_best.pt")
    return _audio_phantom

def get_video_phantom() -> VideoPhantom:
    global _video_phantom
    if _video_phantom is None:
        _video_phantom = VideoPhantom()
    return _video_phantom

AUDIO_EXT = {".mp3", ".wav", ".flac", ".ogg", ".aac"}
VIDEO_EXT = {".mp4", ".avi", ".mkv", ".mov"}


@router.post("/audio")
async def embed_audio(
    file: UploadFile = File(...),
    owner: str = Form(...),
    content_id: str = Form(...),
    strength: float = Form(0.7),
):
    """
    تضمين بصمة خفية في ملف صوتي.
    يُعيد الملف المحمي + مفتاح التحقق.
    """
    ext = Path(file.filename).suffix.lower()
    if ext not in AUDIO_EXT:
        raise HTTPException(400, f"نوع غير مدعوم: {ext}. المدعوم: {AUDIO_EXT}")

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, f"input{ext}")
        out_path = os.path.join(tmpdir, f"protected{ext}")
        key_path = os.path.join(tmpdir, "phantom_key.json")

        content = await file.read()
        with open(in_path, "wb") as f:
            f.write(content)

        key = PhantomKey.generate(owner=owner, content_id=content_id)
        key.save(key_path)

        phantom = get_audio_phantom()
        result = phantom.embed(in_path, key, strength=strength)
        result.save(out_path)

        # نسخ الملفات قبل حذف tmpdir
        final_audio = f"/tmp/np_audio_{owner}_{content_id}{ext}"
        final_key = f"/tmp/np_key_{owner}_{content_id}.json"
        import shutil
        shutil.copy(out_path, final_audio)
        shutil.copy(key_path, final_key)

    return {
        "success": True,
        "owner": owner,
        "content_id": content_id,
        "snr_db": result.snr_db,
        "delta_max": result.delta_max,
        "protected_file": final_audio,
        "key_file": final_key,
        "note": "احفظ ملف المفتاح بأمان — بدونه لا يمكن التحقق",
    }


@router.post("/video")
async def embed_video(
    file: UploadFile = File(...),
    owner: str = Form(...),
    content_id: str = Form(...),
):
    """تضمين بصمة خفية في ملف فيديو."""
    ext = Path(file.filename).suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"نوع غير مدعوم: {ext}")

    with tempfile.TemporaryDirectory() as tmpdir:
        in_path = os.path.join(tmpdir, f"input{ext}")
        out_path = f"/tmp/np_video_{owner}_{content_id}.mp4"
        key_path = f"/tmp/np_key_vid_{owner}_{content_id}.json"

        content = await file.read()
        with open(in_path, "wb") as f:
            f.write(content)

        key = PhantomKey.generate(owner=owner, content_id=content_id)
        key.save(key_path)

        phantom = get_video_phantom()
        result = phantom.embed(in_path, out_path, key)

    return {
        "success": True,
        "owner": owner,
        "content_id": content_id,
        "psnr_db": result.psnr_db,
        "embedded_frames": result.embedded_frames,
        "protected_file": out_path,
        "key_file": key_path,
    }
