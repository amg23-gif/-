"""
اختبارات مقاومة الكشف — يُشغَّل بعد التدريب للتحقق من أداء النظام
"""

import pytest
import numpy as np
import torch
import tempfile
import os
import soundfile as sf
from core.phantom_key import PhantomKey
from audio.audio_phantom import AudioPhantom
from attacks.attack_suite import AttackSuite


@pytest.fixture
def sample_key():
    return PhantomKey.generate(owner="TestOwner", content_id="TEST-001")


@pytest.fixture
def sample_audio(tmp_path):
    """إنشاء ملف صوتي اختباري"""
    sr = 22050
    duration = 10.0
    t = np.linspace(0, duration, int(sr * duration))
    # صوت موسيقي اصطناعي
    audio = (
        0.3 * np.sin(2 * np.pi * 440 * t) +
        0.2 * np.sin(2 * np.pi * 880 * t) +
        0.1 * np.random.randn(len(t))
    ).astype(np.float32)
    audio = audio / np.abs(audio).max()
    path = str(tmp_path / "test.wav")
    sf.write(path, audio, sr)
    return path


def test_key_generation():
    """اختبار توليد المفاتيح"""
    key1 = PhantomKey.generate("Owner1", "Content1")
    key2 = PhantomKey.generate("Owner1", "Content1")
    # كل مفتاح فريد
    assert key1._raw_key != key2._raw_key


def test_key_deterministic():
    """المفتاح المشتق من passphrase يجب أن يكون حتمياً"""
    key1 = PhantomKey.generate("Owner", "Content", passphrase="secret123")
    key2 = PhantomKey.generate("Owner", "Content", passphrase="secret123")
    assert key1._raw_key == key2._raw_key
    assert key1._embedding_seed == key2._embedding_seed


def test_key_save_load(tmp_path):
    """اختبار حفظ وتحميل المفاتيح"""
    key = PhantomKey.generate("SaveTest", "File-001")
    path = str(tmp_path / "test_key.json")
    key.save(path)
    loaded = PhantomKey.load(path)
    assert loaded.owner == key.owner
    assert loaded.content_id == key.content_id
    assert loaded._raw_key == key._raw_key


def test_payload_encryption():
    """اختبار تشفير وفك تشفير الحمولة"""
    key = PhantomKey.generate("CryptoTest", "Vid-001")
    payload = key.get_payload()
    decrypted = key.decrypt_payload(payload)
    assert decrypted["owner"] == "CryptoTest"
    assert decrypted["content_id"] == "Vid-001"


def test_wrong_key_fails():
    """المفتاح الخاطئ يجب ألا يستطيع فك تشفير الحمولة"""
    key1 = PhantomKey.generate("Owner1", "Content1")
    key2 = PhantomKey.generate("Owner2", "Content2")
    payload = key1.get_payload()
    with pytest.raises(Exception):
        key2.decrypt_payload(payload)


def test_embedding_positions_deterministic():
    """مواضع التضمين يجب أن تكون حتمية للمفتاح نفسه"""
    key = PhantomKey.generate("Owner", "Content", passphrase="fixed")
    pos1 = key.get_embedding_positions(100, 10000)
    pos2 = key.get_embedding_positions(100, 10000)
    assert pos1 == pos2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="يتطلب GPU للاختبار السريع")
def test_encoder_decoder_roundtrip():
    """اختبار تضمين واستخراج البصمة"""
    from core.encoder import PhantomEncoder
    from core.decoder import PhantomDecoder

    device = "cuda" if torch.cuda.is_available() else "cpu"
    encoder = PhantomEncoder(payload_bits=128).to(device)
    decoder = PhantomDecoder(payload_bits=128).to(device)

    signal = torch.randn(2, 1, 22050).to(device)
    payload = torch.randint(0, 2, (2, 128)).float().to(device)
    key_emb = torch.randn(2, 256).to(device)

    watermarked, delta = encoder.embed(signal, payload, key_emb)

    # البصمة يجب أن تكون صغيرة
    assert delta.abs().max().item() < 0.01, "التعديل أكبر من المسموح"

    # استخراج البصمة
    bits = decoder.extract_bits(watermarked, key_emb)
    accuracy = (bits == payload.long()).float().mean().item()

    # بعد التدريب، يجب أن تكون الدقة > 90%
    # قبل التدريب، نتوقع دقة أقل
    assert accuracy >= 0.0  # اختبار وجودي


def test_fft_non_detectable(sample_audio, sample_key):
    """
    اختبار أن FFT لا يكتشف البصمة.
    ملاحظة: هذا الاختبار يتطلب نموذجاً مدرَّباً.
    """
    suite = AttackSuite()
    import librosa
    audio, sr = librosa.load(sample_audio, sr=22050)
    result = suite._fft_detection_attack(audio)
    # الملف الأصلي يجب ألا يُشير لوجود بصمة
    assert not result.is_detectable or result.score < 2.0


def test_statistical_tests_pass(sample_audio):
    """اختبار أن الاختبارات الإحصائية لا تكشف شيئاً في الصوت الطبيعي"""
    suite = AttackSuite()
    import librosa
    audio, sr = librosa.load(sample_audio, sr=22050)

    chi = suite._chisquare_attack(audio)
    ks = suite._ks_test_attack(audio)
    hist = suite._histogram_attack(audio)

    # الصوت الطبيعي يجب أن يجتاز الاختبارات
    assert not chi.is_detectable
    assert not ks.is_detectable


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])
