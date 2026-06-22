"""
AudioPhantom — تضمين واستخراج البصمة الصوتية غير المكتشَفة
يستخدم الشبكة العصبية + الإخفاء النفسي الصوتي معاً
"""

import torch
import numpy as np
import soundfile as sf
import librosa
from pathlib import Path
from dataclasses import dataclass
from typing import Optional
from core.phantom_key import PhantomKey


@dataclass
class EmbedResult:
    audio: np.ndarray
    sample_rate: int
    snr_db: float
    delta_max: float
    payload_bits: int

    def save(self, path: str):
        sf.write(path, self.audio, self.sample_rate, subtype="PCM_24")

    def __repr__(self):
        return (
            f"EmbedResult(SNR={self.snr_db:.2f}dB, "
            f"Δmax={self.delta_max:.6f}, bits={self.payload_bits})"
        )


class AudioPhantom:
    """
    واجهة عالية المستوى لتضمين البصمة في الصوت.

    مثال:
        phantom = AudioPhantom("pretrained/phantom_best.pt")
        result = phantom.embed("movie_audio.wav", key)
        result.save("protected.wav")
        print(result.snr_db)  # يجب أن يكون > 40 dB
    """

    def __init__(
        self,
        model_path: str,
        payload_bits: int = 128,
        sample_rate: int = 22050,
        chunk_duration: float = 5.0,
        device: Optional[str] = None,
    ):
        self.payload_bits = payload_bits
        self.sr = sample_rate
        self.chunk_len = int(chunk_duration * sample_rate)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._load_models(model_path)

    def _load_models(self, path: str):
        from core.encoder import PhantomEncoder
        from core.decoder import PhantomDecoder

        self.encoder = PhantomEncoder(payload_bits=self.payload_bits).to(self.device)
        self.decoder = PhantomDecoder(payload_bits=self.payload_bits).to(self.device)

        if Path(path).exists():
            checkpoint = torch.load(path, map_location=self.device, weights_only=True)
            self.encoder.load_state_dict(checkpoint["encoder_state"])
            self.decoder.load_state_dict(checkpoint["decoder_state"])

        self.encoder.eval()
        self.decoder.eval()

    def _key_to_embedding(self, key: PhantomKey) -> torch.Tensor:
        """تحويل المفتاح إلى متجه تضمين عددي"""
        payload = key.get_payload()
        # مل الحمولة إلى 256 عنصر
        raw = np.frombuffer(payload[:32] if len(payload) >= 32 else payload.ljust(32, b"\x00"), dtype=np.uint8)
        emb = torch.tensor(raw / 255.0, dtype=torch.float32).unsqueeze(0).to(self.device)
        # توسيع إلى 256
        emb = emb.repeat(1, 8)[:, :256]
        return emb

    def _payload_from_key(self, key: PhantomKey) -> torch.Tensor:
        """تحويل حمولة المفتاح إلى بتات ثنائية للتضمين"""
        payload_bytes = key.get_payload()
        bits = []
        for byte in payload_bytes[: self.payload_bits // 8]:
            for i in range(8):
                bits.append((byte >> i) & 1)
        bits = bits[: self.payload_bits]
        bits += [0] * (self.payload_bits - len(bits))
        return torch.tensor(bits, dtype=torch.float32).unsqueeze(0).to(self.device)

    def embed(self, audio_path: str, key: PhantomKey, strength: float = 0.7) -> EmbedResult:
        """
        تضمين البصمة في ملف صوتي.

        strength: قوة البصمة (0.0 - 1.0)
                  0.3 = ضعيفة جداً، أكثر صموداً للهجمات
                  0.7 = متوازنة (موصى بها)
                  1.0 = أقوى، قد تُسمع بسماعات احترافية
        """
        audio, sr = librosa.load(audio_path, sr=self.sr, mono=True)
        original = audio.copy()

        key_emb = self._key_to_embedding(key)
        payload = self._payload_from_key(key)

        # تقسيم الصوت إلى أجزاء ومعالجة كل جزء
        watermarked_chunks = []
        for start in range(0, len(audio), self.chunk_len):
            chunk = audio[start: start + self.chunk_len]
            if len(chunk) < 512:
                watermarked_chunks.append(chunk)
                continue

            # حشو إذا لزم
            pad = self.chunk_len - len(chunk)
            if pad > 0:
                chunk = np.pad(chunk, (0, pad))

            signal_t = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)

            with torch.no_grad():
                wm, delta = self.encoder.embed(signal_t, payload, key_emb)

            wm_np = wm.squeeze().cpu().numpy()
            # تطبيق قوة البصمة
            out = original[start: start + self.chunk_len]
            if pad > 0:
                out = np.pad(out, (0, pad))
            out = out + strength * (wm_np - out)

            if pad > 0:
                out = out[: len(audio) - start]
            watermarked_chunks.append(out)

        watermarked_audio = np.concatenate(watermarked_chunks)[: len(original)]

        # حساب SNR
        noise = watermarked_audio - original
        signal_power = np.mean(original ** 2)
        noise_power = np.mean(noise ** 2) + 1e-12
        snr = 10 * np.log10(signal_power / noise_power)

        return EmbedResult(
            audio=watermarked_audio,
            sample_rate=self.sr,
            snr_db=snr,
            delta_max=float(np.abs(noise).max()),
            payload_bits=self.payload_bits,
        )

    def verify(self, audio_path: str, key: PhantomKey) -> dict:
        """
        التحقق من وجود البصمة في ملف صوتي.
        يعيد نسبة الثقة وبيانات المالك إذا تطابقت.
        """
        audio, sr = librosa.load(audio_path, sr=self.sr, mono=True)

        key_emb = self._key_to_embedding(key)
        expected_payload = self._payload_from_key(key)

        chunk = audio[: self.chunk_len]
        if len(chunk) < self.chunk_len:
            chunk = np.pad(chunk, (0, self.chunk_len - len(chunk)))

        signal_t = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.decoder(signal_t, key_emb)
            predicted = (logits > 0).float()

        match_rate = (predicted == expected_payload).float().mean().item()
        is_match = match_rate > 0.85  # عتبة 85%

        result = {
            "is_match": is_match,
            "confidence": match_rate,
            "owner": key.owner if is_match else None,
            "content_id": key.content_id if is_match else None,
        }
        return result
