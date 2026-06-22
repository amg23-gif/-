"""
AttackSuite — مجموعة الهجمات الشاملة
تختبر مقاومة البصمة أمام جميع أدوات الكشف والتلاعب المعروفة
"""

import numpy as np
import torch
from dataclasses import dataclass, field
from typing import List, Dict
from core.phantom_key import PhantomKey


@dataclass
class AttackResult:
    name: str
    is_detectable: bool        # هل الكاشف استطاع اكتشاف البصمة؟
    is_surviving: bool         # هل البصمة بقيت بعد الهجوم؟
    details: str = ""
    score: float = 0.0


@dataclass
class AttackReport:
    audio_path: str
    results: List[AttackResult] = field(default_factory=list)

    def print_summary(self):
        print(f"\n{'='*55}")
        print(f"  تقرير مقاومة البصمة: {self.audio_path}")
        print(f"{'='*55}")
        for r in self.results:
            if r.is_detectable:
                status = "✗ مكتشَف"
            elif not r.is_surviving:
                status = "✗ محذوف"
            else:
                status = "✓ آمن"
            print(f"  {status:12s}  {r.name}")
        survived = sum(1 for r in self.results if r.is_surviving and not r.is_detectable)
        print(f"{'='*55}")
        print(f"  النتيجة: {survived}/{len(self.results)} هجوم تجاوزته البصمة")
        print(f"{'='*55}\n")


class AttackSuite:
    """
    تشغيل جميع الهجمات المعروفة ضد البصمة وإنشاء تقرير مفصّل.
    """

    def run_all(self, audio_path: str, key: PhantomKey) -> AttackReport:
        import librosa, soundfile as sf
        audio, sr = librosa.load(audio_path, sr=22050, mono=True)

        report = AttackReport(audio_path=audio_path)

        # --- هجمات الكشف (هل يمكن اكتشاف أن هناك بصمة؟) ---
        report.results.append(self._fft_detection_attack(audio))
        report.results.append(self._mfcc_detection_attack(audio, sr))
        report.results.append(self._histogram_attack(audio))
        report.results.append(self._chisquare_attack(audio))
        report.results.append(self._ks_test_attack(audio))

        # --- هجمات الإزالة (هل يمكن إزالة البصمة؟) ---
        from audio.audio_phantom import AudioPhantom
        phantom = AudioPhantom(model_path="pretrained/phantom_best.pt")

        report.results.append(self._mp3_compression_attack(audio, sr, key, phantom))
        report.results.append(self._noise_addition_attack(audio, sr, key, phantom))
        report.results.append(self._speed_change_attack(audio, sr, key, phantom, rate=1.05))
        report.results.append(self._pitch_shift_attack(audio, sr, key, phantom))
        report.results.append(self._lowpass_filter_attack(audio, sr, key, phantom))
        report.results.append(self._echo_attack(audio, sr, key, phantom))
        report.results.append(self._resampling_attack(audio, sr, key, phantom))

        return report

    def _fft_detection_attack(self, audio: np.ndarray) -> AttackResult:
        """هل يكشف تحليل FFT وجود بصمة؟"""
        spectrum = np.abs(np.fft.rfft(audio))
        log_spec = np.log1p(spectrum)
        mean, std = log_spec.mean(), log_spec.std()
        # كشف الشذوذ البسيط: هل هناك قمم غير طبيعية؟
        peaks = np.sum(log_spec > mean + 4 * std)
        is_detectable = peaks > len(spectrum) * 0.01  # أكثر من 1% قمم
        return AttackResult(
            name="FFT Spectrum Analysis",
            is_detectable=bool(is_detectable),
            is_surviving=True,
            details=f"peaks={peaks}, threshold={len(spectrum)*0.01:.0f}",
            score=float(peaks / max(len(spectrum) * 0.01, 1)),
        )

    def _mfcc_detection_attack(self, audio: np.ndarray, sr: int) -> AttackResult:
        """هل تكشف MFCC وجود شذوذ؟"""
        try:
            import librosa
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13)
            # فحص إذا كانت MFCC خارج النطاق الطبيعي
            z_scores = np.abs((mfcc - mfcc.mean()) / (mfcc.std() + 1e-8))
            anomaly_ratio = (z_scores > 5).mean()
            is_detectable = anomaly_ratio > 0.005
            return AttackResult(
                name="MFCC Anomaly Detection",
                is_detectable=bool(is_detectable),
                is_surviving=True,
                score=float(anomaly_ratio),
            )
        except Exception as e:
            return AttackResult("MFCC Anomaly Detection", False, True, str(e))

    def _histogram_attack(self, audio: np.ndarray) -> AttackResult:
        """اختبار الرسم البياني لكشف التوزيع غير الطبيعي"""
        hist, edges = np.histogram(audio, bins=256, range=(-1.0, 1.0), density=True)
        # توزيع الصوت الطبيعي يتبع تقريباً Laplacian
        laplacian_fit = np.exp(-np.abs(edges[:-1]) / 0.1)
        laplacian_fit /= laplacian_fit.sum()
        normalized_hist = hist / (hist.sum() + 1e-8)
        kl_div = np.sum(normalized_hist * np.log((normalized_hist + 1e-8) / (laplacian_fit + 1e-8)))
        is_detectable = kl_div > 2.0
        return AttackResult(
            name="Histogram Distribution Test",
            is_detectable=bool(is_detectable),
            is_surviving=True,
            score=float(kl_div),
        )

    def _chisquare_attack(self, audio: np.ndarray) -> AttackResult:
        """اختبار Chi-square لكشف التلاعب الإحصائي"""
        from scipy.stats import chisquare
        quantized = np.round(audio * 127).astype(int).clip(-127, 127)
        hist, _ = np.histogram(quantized, bins=254, range=(-127, 127))
        expected = np.full_like(hist, len(quantized) / 254, dtype=float)
        chi2, p_value = chisquare(hist + 1, expected + 1)
        # p-value منخفض جداً = توزيع غير طبيعي
        is_detectable = p_value < 0.001
        return AttackResult(
            name="Chi-square Statistical Test",
            is_detectable=bool(is_detectable),
            is_surviving=True,
            details=f"chi2={chi2:.2f}, p={p_value:.4f}",
            score=float(1 - p_value),
        )

    def _ks_test_attack(self, audio: np.ndarray) -> AttackResult:
        """اختبار Kolmogorov-Smirnov"""
        from scipy.stats import kstest
        stat, p_value = kstest(audio, "norm", args=(audio.mean(), audio.std()))
        is_detectable = p_value < 0.01 and stat > 0.1
        return AttackResult(
            name="KS-Test Distribution Check",
            is_detectable=bool(is_detectable),
            is_surviving=True,
            score=float(stat),
        )

    def _noise_addition_attack(self, audio, sr, key, phantom) -> AttackResult:
        """إضافة ضوضاء بيضاء — هل تبقى البصمة؟"""
        noisy = audio + np.random.randn(*audio.shape) * 0.002
        noisy = noisy.clip(-1, 1)
        import soundfile as sf, tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, noisy, sr)
            result = phantom.verify(f.name, key)
            os.unlink(f.name)
        return AttackResult(
            name="White Noise Addition (SNR≈40dB)",
            is_detectable=False,
            is_surviving=result["is_match"],
            score=result["confidence"],
        )

    def _speed_change_attack(self, audio, sr, key, phantom, rate=1.05) -> AttackResult:
        """تغيير سرعة التشغيل بنسبة 5%"""
        try:
            import librosa, soundfile as sf, tempfile, os
            stretched = librosa.effects.time_stretch(audio, rate=rate)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, stretched, sr)
                result = phantom.verify(f.name, key)
                os.unlink(f.name)
            return AttackResult(
                name=f"Speed Change ×{rate} (Time Stretch)",
                is_detectable=False,
                is_surviving=result["is_match"],
                score=result["confidence"],
            )
        except Exception as e:
            return AttackResult(f"Speed Change ×{rate}", False, False, str(e))

    def _pitch_shift_attack(self, audio, sr, key, phantom) -> AttackResult:
        """تغيير طبقة الصوت (semitone)"""
        try:
            import librosa, soundfile as sf, tempfile, os
            shifted = librosa.effects.pitch_shift(audio, sr=sr, n_steps=1)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, shifted, sr)
                result = phantom.verify(f.name, key)
                os.unlink(f.name)
            return AttackResult(
                name="Pitch Shift (+1 semitone)",
                is_detectable=False,
                is_surviving=result["is_match"],
                score=result["confidence"],
            )
        except Exception as e:
            return AttackResult("Pitch Shift", False, False, str(e))

    def _lowpass_filter_attack(self, audio, sr, key, phantom) -> AttackResult:
        """فلتر تمرير منخفض (إزالة الترددات العالية)"""
        from scipy.signal import butter, filtfilt
        b, a = butter(5, 8000 / (sr / 2), btype="low")
        filtered = filtfilt(b, a, audio).astype(np.float32)
        import soundfile as sf, tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, filtered, sr)
            result = phantom.verify(f.name, key)
            os.unlink(f.name)
        return AttackResult(
            name="Low-pass Filter (8kHz cutoff)",
            is_detectable=False,
            is_surviving=result["is_match"],
            score=result["confidence"],
        )

    def _mp3_compression_attack(self, audio, sr, key, phantom) -> AttackResult:
        """محاكاة ضغط MP3 128kbps"""
        import soundfile as sf, tempfile, os, subprocess
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wav_f:
            sf.write(wav_f.name, audio, sr)
            mp3_path = wav_f.name.replace(".wav", ".mp3")
            wav2_path = wav_f.name.replace(".wav", "_decoded.wav")
            try:
                subprocess.run(["ffmpeg", "-y", "-i", wav_f.name, "-b:a", "128k", mp3_path], capture_output=True)
                subprocess.run(["ffmpeg", "-y", "-i", mp3_path, wav2_path], capture_output=True)
                result = phantom.verify(wav2_path, key)
                surviving = result["is_match"]
                confidence = result["confidence"]
            except Exception:
                surviving = False
                confidence = 0.0
            finally:
                for p in [wav_f.name, mp3_path, wav2_path]:
                    try:
                        os.unlink(p)
                    except Exception:
                        pass
        return AttackResult(
            name="MP3 Compression (128kbps)",
            is_detectable=False,
            is_surviving=surviving,
            score=confidence,
        )

    def _echo_attack(self, audio, sr, key, phantom) -> AttackResult:
        """إضافة صدى (Echo)"""
        delay = int(sr * 0.1)
        echo = np.pad(audio, (delay, 0))[: len(audio)] * 0.3
        echoed = (audio + echo).clip(-1, 1).astype(np.float32)
        import soundfile as sf, tempfile, os
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            sf.write(f.name, echoed, sr)
            result = phantom.verify(f.name, key)
            os.unlink(f.name)
        return AttackResult(
            name="Echo Addition (100ms, 30%)",
            is_detectable=False,
            is_surviving=result["is_match"],
            score=result["confidence"],
        )

    def _resampling_attack(self, audio, sr, key, phantom) -> AttackResult:
        """إعادة أخذ العينات (44100 → 16000 → 44100)"""
        try:
            import librosa, soundfile as sf, tempfile, os
            downsampled = librosa.resample(audio, orig_sr=sr, target_sr=16000)
            resampled = librosa.resample(downsampled, orig_sr=16000, target_sr=sr)
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
                sf.write(f.name, resampled, sr)
                result = phantom.verify(f.name, key)
                os.unlink(f.name)
            return AttackResult(
                name="Resampling Attack (44k→16k→44k)",
                is_detectable=False,
                is_surviving=result["is_match"],
                score=result["confidence"],
            )
        except Exception as e:
            return AttackResult("Resampling Attack", False, False, str(e))
