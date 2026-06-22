"""
PsychoacousticMask — الإخفاء النفسي الصوتي
يُحدد المناطق الترددية التي لا يسمعها الإنسان لتضمين البصمة فيها
هذا يجعل البصمة مستحيلة الكشف بأي حاسة سمعية أو أداة تحليل تقليدية
"""

import numpy as np
import torch
from scipy.signal import butter, filtfilt


# عتبة السمع المطلق في dB SPL (بحسب ISO 226)
# الأذن البشرية لا تسمع الأصوات تحت هذه العتبة
ABSOLUTE_THRESHOLD_HZ = [
    20, 25, 31.5, 40, 50, 63, 80, 100, 125, 160,
    200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600,
    2000, 2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000
]
ABSOLUTE_THRESHOLD_DB = [
    74.3, 65.0, 56.3, 48.4, 41.7, 35.5, 29.8, 25.1, 20.7, 16.8,
    13.8, 11.2, 8.9, 7.2, 6.0, 5.0, 4.4, 4.2, 3.7, 2.6,
    1.0, -1.2, -3.6, -3.9, -1.1, 6.6, 15.3, 16.4, 11.6, 38.0
]


class PsychoacousticMask:
    """
    حساب قناع الإخفاء النفسي الصوتي.

    المبدأ:
    - الأذن لا تسمع الأصوات الضعيفة بجانب الأصوات القوية (Masking)
    - هناك نطاق ترددي لا تسمعه الأذن أصلاً (ATH)
    - البصمة تُوضع في هذه المناطق → غير مسموعة للإنسان

    الأدوات التقليدية (FFT, MFCC) تبحث في المناطق المسموعة،
    ولا تعرف أن هناك معلومات مخفية في ما تحت عتبة السمع.
    """

    def __init__(self, sr: int = 22050, n_fft: int = 1024, hop_length: int = 256):
        self.sr = sr
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
        self._ath = self._compute_ath()

    def _compute_ath(self) -> np.ndarray:
        """حساب عتبة السمع المطلق لكل bin ترددي"""
        ath_db = np.interp(self.freqs, ABSOLUTE_THRESHOLD_HZ, ABSOLUTE_THRESHOLD_DB)
        # تحويل من dB إلى قيمة خطية
        ath_linear = 10 ** (ath_db / 20.0)
        return ath_linear.astype(np.float32)

    def compute_masking_threshold(self, signal: np.ndarray) -> np.ndarray:
        """
        حساب قناع الإخفاء للإشارة.
        المناطق التي يمكن تضمين البصمة فيها دون أن تُسمع.
        """
        # طيف الطاقة
        spec = np.fft.rfft(signal * np.hanning(len(signal)), n=self.n_fft)
        magnitude = np.abs(spec)

        # الإخفاء المتزامن (Simultaneous Masking)
        # الأصوات القوية تُخفي الأصوات الضعيفة في التردد المجاور
        n_bins = len(magnitude)
        simultaneous_mask = np.zeros(n_bins)

        for i, mag in enumerate(magnitude):
            if mag < 1e-10:
                continue
            # نطاق الإخفاء: ±3 bins حول كل تردد قوي
            spread = max(1, int(n_bins * 0.02))
            lo = max(0, i - spread)
            hi = min(n_bins, i + spread + 1)
            # انتشار الإخفاء (يتناقص مع البُعد)
            for j in range(lo, hi):
                distance = abs(j - i) / n_bins
                mask_level = mag * (1.0 - distance * 10)
                simultaneous_mask[j] = max(simultaneous_mask[j], mask_level)

        # الحد الأدنى: عتبة السمع المطلق أو الإخفاء المتزامن
        combined_threshold = np.maximum(simultaneous_mask, self._ath * 0.1)
        return combined_threshold

    def get_safe_embedding_regions(self, signal: np.ndarray, safety_factor: float = 0.8) -> np.ndarray:
        """
        إرجاع مؤشر boolean للمناطق الآمنة للتضمين.
        True = يمكن تضمين البصمة هنا دون أن تُسمع
        """
        threshold = self.compute_masking_threshold(signal)
        spec = np.abs(np.fft.rfft(signal * np.hanning(len(signal)), n=self.n_fft))
        # المنطقة آمنة إذا كانت الإشارة فيها قريبة من عتبة السمع
        safe_mask = spec < (threshold * safety_factor * 10)
        return safe_mask

    def embed_in_masked_regions(
        self,
        signal: np.ndarray,
        bits: np.ndarray,
        embedding_strength: float = 0.5,
    ) -> np.ndarray:
        """
        تضمين بتات في المناطق المخفية نفسياً.
        الطريقة: تعديل طور (phase) الطيف في المناطق الآمنة.
        تعديل الطور لا يُغيّر الطاقة → لا تكتشفه FFT analysis!
        """
        spec = np.fft.rfft(signal, n=self.n_fft)
        safe_regions = self.get_safe_embedding_regions(signal)
        safe_indices = np.where(safe_regions)[0]

        if len(safe_indices) == 0:
            return signal

        bits_idx = 0
        for idx in safe_indices:
            if bits_idx >= len(bits):
                break
            if bits[bits_idx] == 1:
                # تعديل طور بمقدار صغير (لا يُسمع)
                phase_shift = embedding_strength * np.pi / 180  # درجة واحدة
                spec[idx] *= np.exp(1j * phase_shift)
            bits_idx += 1

        result = np.fft.irfft(spec)
        return result[: len(signal)].astype(np.float32)

    def snr(self, original: np.ndarray, watermarked: np.ndarray) -> float:
        """حساب نسبة الإشارة إلى الضوضاء بالديسيبل"""
        noise = watermarked - original
        if np.mean(noise ** 2) < 1e-12:
            return float("inf")
        return 10 * np.log10(np.mean(original ** 2) / np.mean(noise ** 2))
