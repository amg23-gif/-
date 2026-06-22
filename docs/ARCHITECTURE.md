# النظرة التقنية العميقة — Neural Phantom Architecture

## لماذا تفشل الأدوات التقليدية؟

| الأداة | كيف تعمل | لماذا تفشل مع Phantom |
|--------|-----------|----------------------|
| FFT | تبحث عن قمم ترددية غير طبيعية | Phantom يتعلم تجنب القمم في التدريب |
| MFCC | يقيس معاملات cepstral | Phantom يُبقيها في نطاق الصوت الطبيعي |
| pHash | يضغط الصورة لـ 64-bit hash | Phantom يُعدّل في مناطق لا تؤثر على الـ hash |
| DWT | يحلل الطرنة المويجية | Phantom يُشغّل تدريباً ضد DWT discriminator |
| SRNet/XuNet | شبكات عميقة لـ steganalysis | Phantom يُدرَّب تنافسياً ضدها |
| Synamedia | يعتمد FFT + ML تقليدي | نفس أسباب فشل FFT |

## المعادلة الرياضية الأساسية

```
Loss_total = λ₁·L_imperceptible + λ₂·L_payload + λ₃·L_adversarial + λ₄·L_robustness

حيث:
L_imperceptible = MSE(x, x̃) + α·MSE(|FFT(x)|, |FFT(x̃)|)
L_payload = BCE(Decoder(x̃, k), m)
L_adversarial = BCE(Discriminator(x̃), "clean")
L_robustness = BCE(Decoder(Augment(x̃), k), m)
```

## خريطة التعتيم النفسي الصوتي

```
تردد (Hz)  │ قناع السمع │ مساحة Phantom
───────────┼────────────┼──────────────
< 100      │ لا يسمع   │ ✓ آمن تماماً
100-500    │ حساس جداً  │ ✗ لا تُضمَّن
500-4000   │ أكثر حساسية│ ✗ لا تُضمَّن
4000-8000  │ حساس       │ محدود
> 8000     │ أقل حساسية │ ✓ آمن نسبياً
مناطق masking│ مخفية تماماً│ ✓ الأفضل
```

## ضمان الصمود الرياضي

إذا كانت البصمة موزعة على R نسخة متكررة:
- P(بقاء البصمة بعد حذف F%) = 1 - (F/100)^R
- مثال: R=10, F=50% → P = 1 - 0.5^10 = 99.9%

لإزالة البصمة دون إتلاف المحتوى، يحتاج المهاجم إلى:
1. معرفة مواضع التضمين (محمية بمفتاح 256-bit)
2. أو تعديل 100% من الإطارات بما يُتلف الجودة

## أمان المفتاح

```
PhantomKey = AES-256-GCM(payload) + PBKDF2(480,000 iterations)
Embedding positions = HMAC-SHA256(seed, index)
Key space = 2^256 ≈ 10^77 (مستحيل brute-force)
```
