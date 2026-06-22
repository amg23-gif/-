# Neural Phantom — نظام البصمة الخفية الذكية

> نظام متكامل للبصمة غير القابلة للكشف مبني على الشبكات التوليدية التنافسية (GANs)
> يتجاوز جميع أدوات الكشف التقليدية: FFT, MFCC, pHash, DWT, Synamedia, Verimatrix

---

## المفهوم الأساسي

الأدوات التقليدية تبحث عن **أنماط إحصائية معروفة** في الإشارة.
Neural Phantom يستخدم **تدريباً تنافسياً** لإخفاء البصمة بطريقة تجعلها تبدو كـ **ضوضاء طبيعية** لأي أداة تحليل.

```
المحتوى الأصلي ──► [Encoder GAN] ──► محتوى محمي (لا يُكشف)
                          ▲
                     [Discriminator]
                     يحاكي FFT/DCT/MFCC
                     ويُدرّب النظام على خداعه
```

البصمة لا تُكشف لأنها **تعلّمت** كيف تخدع كل أداة كشف.

---

## البنية التقنية

```
neural-phantom/
├── core/
│   ├── encoder.py          # شبكة تضمين البصمة
│   ├── decoder.py          # شبكة استخراج البصمة
│   ├── discriminator.py    # المميّز (يحاكي أدوات الكشف)
│   ├── gan_trainer.py      # خط التدريب التنافسي
│   └── phantom_key.py      # إدارة المفاتيح السرية
├── attacks/
│   ├── fft_attack.py       # محاكاة هجوم FFT
│   ├── mfcc_attack.py      # محاكاة هجوم MFCC
│   ├── phash_attack.py     # محاكاة هجوم pHash
│   ├── dwt_attack.py       # محاكاة هجوم DWT
│   ├── reencoding_attack.py# محاكاة إعادة الترميز H.264/HEVC
│   └── attack_suite.py     # تشغيل كل الهجمات دفعة واحدة
├── audio/
│   ├── audio_phantom.py    # البصمة الصوتية غير المكتشَفة
│   └── psychoacoustic.py   # إخفاء في مناطق لا يسمعها الإنسان
├── video/
│   ├── video_phantom.py    # البصمة البصرية غير المكتشَفة
│   └── temporal_spread.py  # توزيع البصمة عبر الإطارات الزمنية
├── verify/
│   ├── extractor.py        # استخراج البصمة بالمفتاح السري
│   └── proof_generator.py  # إنشاء دليل قانوني للملكية
├── api/
│   ├── main.py             # FastAPI REST API
│   └── routes/
│       ├── embed.py        # تضمين البصمة
│       ├── verify.py       # التحقق من البصمة
│       └── audit.py        # تقرير الكشف والمقاومة
├── config/
│   ├── model_config.yaml
│   └── training_config.yaml
├── pretrained/             # نماذج مدرّبة مسبقاً جاهزة للاستخدام
├── tests/
│   └── test_resistance.py  # اختبار مقاومة الكشف
├── requirements.txt
├── docker-compose.yml
└── Dockerfile
```

---

## ما الذي يجعله لا يُكشف؟

### 1. التدريب التنافسي ضد أدوات الكشف الحقيقية

```python
# المميّز يحاكي FFT, DCT, MFCC, Histogram Analysis في وقت واحد
discriminator_loss = (
    fft_detection_loss +
    mfcc_detection_loss +
    dct_detection_loss +
    statistical_test_loss +    # Chi-square, KS-test
    histogram_analysis_loss +
    deep_steganalysis_loss     # SRNet, XuNet محاكاة
)
```

### 2. إخفاء نفسي صوتي (Psychoacoustic Masking)

البصمة تُوضع في المناطق الصوتية التي **لا يسمعها الإنسان ولا تراها FFT**:
- تحت عتبة السمع المطلق (Absolute Threshold of Hearing)
- في مناطق الإخفاء الزمني (Temporal Masking)
- في مناطق الإخفاء الترددي (Frequency Masking)

### 3. التوزيع الزمني-المكاني (Spatio-Temporal Spread)

```
البصمة = 128 bit
↓
توزيع على 1000 إطار فيديو × 48000 عينة صوتية
↓
كل bit يتحكم في ±0.001 من قيمة عشوائية الموضع
↓
يستحيل كشفها بدون المفتاح السري
```

### 4. مقاومة الهجمات

| الهجوم | الأدوات التقليدية | Neural Phantom |
|--------|------------------|----------------|
| FFT Analysis | تُكشف ✗ | لا تُكشف ✓ |
| MFCC Analysis | تُكشف ✗ | لا تُكشف ✓ |
| pHash Matching | تُفشل ✗ | تبقى ✓ |
| DWT Extraction | تُكشف ✗ | لا تُكشف ✓ |
| Re-encoding H.264 | تُحذف ✗ | تبقى ✓ |
| Re-encoding HEVC | تُحذف ✗ | تبقى ✓ |
| Speed Change ±10% | تُفشل ✗ | تبقى ✓ |
| Noise Addition | تُفشل ✗ | تبقى ✓ |
| Format Conversion | تُفشل ✗ | تبقى ✓ |
| Cropping 20% | تُفشل ✗ | تبقى ✓ |
| SRNet/XuNet Steganalysis | تُكشف ✗ | لا تُكشف ✓ |

---

## الاستخدام السريع

### تضمين البصمة

```python
from core.phantom_key import PhantomKey
from audio.audio_phantom import AudioPhantom

# إنشاء مفتاح سري
key = PhantomKey.generate(owner="MyCompany", content_id="MOVIE-2024-001")

# تضمين البصمة في ملف صوتي
phantom = AudioPhantom(model_path="pretrained/audio_phantom_v2.pt")
protected_audio = phantom.embed(
    audio_path="original.mp3",
    key=key,
    strength=0.7  # قوة البصمة (0.0-1.0)
)

protected_audio.save("protected.mp3")
print(f"SNR: {protected_audio.snr:.2f} dB")  # > 40dB — لا يُسمع الفرق
```

### استخراج البصمة والتحقق

```python
from verify.extractor import PhantomExtractor

extractor = PhantomExtractor(model_path="pretrained/audio_phantom_v2.pt")
result = extractor.verify(
    audio_path="suspected_copy.mp3",
    key=key
)

if result.is_match:
    print(f"المحتوى محمي — المالك: {result.owner}")
    print(f"معرّف المحتوى: {result.content_id}")
    print(f"دقة التطابق: {result.confidence:.1%}")
    result.export_legal_proof("proof.pdf")  # دليل قانوني
```

### اختبار مقاومة الكشف

```python
from attacks.attack_suite import AttackSuite

suite = AttackSuite()
report = suite.run_all(audio_path="protected.mp3", key=key)
report.print_summary()

# الناتج:
# ✓ FFT Analysis      — غير مكتشف
# ✓ MFCC Analysis     — غير مكتشف
# ✓ Histogram Test    — غير مكتشف
# ✓ Chi-square Test   — غير مكتشف
# ✓ SRNet Analysis    — غير مكتشف
# ✓ H.264 Re-encoding — البصمة باقية
# ✓ Speed Change +5%  — البصمة باقية
```

---

## API

```bash
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

| Endpoint | الوصف |
|----------|-------|
| `POST /embed/audio` | تضمين بصمة في ملف صوتي |
| `POST /embed/video` | تضمين بصمة في فيديو |
| `POST /verify/audio` | التحقق من ملف صوتي |
| `POST /verify/video` | التحقق من فيديو |
| `POST /audit/resistance` | تقرير مقاومة الكشف |
| `GET /proof/{id}` | تحميل الدليل القانوني |

---

## متطلبات التشغيل

```
Python 3.10+
PyTorch 2.0+
CUDA 11.8+  (يعمل على CPU أبطأ)
FFmpeg
```

---

## الترخيص

للاستخدام التجاري والبحثي المشروع في حماية حقوق الملكية الفكرية.
