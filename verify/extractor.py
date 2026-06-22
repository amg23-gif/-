"""
PhantomExtractor — استخراج البصمة والتحقق منها
الواجهة النهائية للتحقق من ملكية المحتوى
"""

import torch
import numpy as np
from pathlib import Path
from core.phantom_key import PhantomKey
from audio.audio_phantom import AudioPhantom
from video.video_phantom import VideoPhantom
from dataclasses import dataclass
from typing import Optional


@dataclass
class VerificationResult:
    is_match: bool
    confidence: float
    owner: Optional[str]
    content_id: Optional[str]
    media_type: str

    def __repr__(self):
        if self.is_match:
            return (
                f"✓ MATCH — Owner: {self.owner}, "
                f"Content: {self.content_id}, "
                f"Confidence: {self.confidence:.1%}"
            )
        return f"✗ NO MATCH — Confidence: {self.confidence:.1%}"

    def export_legal_proof(self, output_path: str):
        """إنشاء وثيقة PDF كدليل قانوني على الملكية"""
        from verify.proof_generator import ProofGenerator
        gen = ProofGenerator()
        gen.generate(self, output_path)


class PhantomExtractor:
    """
    الواجهة الموحّدة للتحقق من أي نوع ملف.
    تكتشف نوع الملف تلقائياً وتستخدم الـ Phantom المناسب.
    """

    AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".ogg", ".aac", ".m4a"}
    VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".mov", ".wmv", ".flv"}

    def __init__(self, model_path: str = "pretrained/phantom_best.pt"):
        self.model_path = model_path
        self._audio_phantom: Optional[AudioPhantom] = None
        self._video_phantom: Optional[VideoPhantom] = None

    @property
    def audio_phantom(self) -> AudioPhantom:
        if self._audio_phantom is None:
            self._audio_phantom = AudioPhantom(model_path=self.model_path)
        return self._audio_phantom

    @property
    def video_phantom(self) -> VideoPhantom:
        if self._video_phantom is None:
            self._video_phantom = VideoPhantom(model_path=self.model_path)
        return self._video_phantom

    def verify(self, file_path: str, key: PhantomKey) -> VerificationResult:
        ext = Path(file_path).suffix.lower()

        if ext in self.AUDIO_EXTENSIONS:
            result = self.audio_phantom.verify(file_path, key)
            return VerificationResult(**result, media_type="audio")

        elif ext in self.VIDEO_EXTENSIONS:
            result = self.video_phantom.verify(file_path, key)
            return VerificationResult(**result, media_type="video")

        else:
            raise ValueError(f"نوع الملف غير مدعوم: {ext}")

    def batch_verify(self, files: list, key: PhantomKey) -> list:
        """التحقق من عدة ملفات دفعة واحدة"""
        return [self.verify(f, key) for f in files]
