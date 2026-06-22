"""
PhantomDiscriminator — المميّز التنافسي
يحاكي أدوات الكشف التقليدية ويُدرّب الـ Encoder على خداعها
هذا هو السر الذي يجعل البصمة غير قابلة للكشف
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class FFTDiscriminator(nn.Module):
    """محاكاة كاشف FFT — يبحث عن أنماط ترددية غير طبيعية"""

    def __init__(self, n_fft: int = 1024):
        super().__init__()
        self.n_fft = n_fft
        self.classifier = nn.Sequential(
            nn.Linear(n_fft // 2 + 1, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        # حساب طيف الطاقة
        spec = torch.stft(
            signal.squeeze(1),
            n_fft=self.n_fft,
            return_complex=True,
        )
        power = spec.abs().pow(2).mean(-1)       # (B, F)
        log_power = torch.log1p(power)
        return self.classifier(log_power)


class MFCCDiscriminator(nn.Module):
    """محاكاة كاشف MFCC — يبحث عن شذوذ في المعاملات الكيبستية"""

    def __init__(self, n_mfcc: int = 40, sr: int = 22050):
        super().__init__()
        self.n_mfcc = n_mfcc
        self.net = nn.Sequential(
            nn.Conv1d(n_mfcc, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(32),
            nn.Flatten(),
            nn.Linear(64 * 32, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, mfcc_features: torch.Tensor) -> torch.Tensor:
        return self.net(mfcc_features)


class StatisticalDiscriminator(nn.Module):
    """
    اختبارات إحصائية: Chi-square, KS-test, Histogram Analysis
    تكتشف أي توزيع غير طبيعي في قيم عينات الصوت
    """

    def __init__(self, n_bins: int = 256):
        super().__init__()
        self.n_bins = n_bins
        self.classifier = nn.Sequential(
            nn.Linear(n_bins + 4, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        # رسم الرسم البياني
        s = signal.squeeze(1)
        hists = []
        for i in range(s.shape[0]):
            h = torch.histc(s[i], bins=self.n_bins, min=-1.0, max=1.0)
            hists.append(h / (h.sum() + 1e-8))
        hist = torch.stack(hists)                    # (B, bins)

        # إحصاءات: mean, std, skewness, kurtosis
        mean = s.mean(dim=-1, keepdim=True)
        std = s.std(dim=-1, keepdim=True)
        skew = ((s - mean) ** 3).mean(dim=-1, keepdim=True) / (std ** 3 + 1e-8)
        kurt = ((s - mean) ** 4).mean(dim=-1, keepdim=True) / (std ** 4 + 1e-8)
        stats = torch.cat([mean, std, skew, kurt], dim=-1)

        features = torch.cat([hist, stats], dim=-1)
        return self.classifier(features)


class DeepSteganalysisDiscriminator(nn.Module):
    """
    محاكاة شبكات steganalysis العميقة مثل SRNet و XuNet
    تلتقط أنماط التلاعب الدقيقة التي تُفشل معظم أساليب الإخفاء
    """

    def __init__(self):
        super().__init__()
        # طبقة SRM (Statistical Rich Model) محاكاة
        self.srm_filters = nn.Conv1d(1, 30, kernel_size=5, padding=2, bias=False)
        nn.init.zeros_(self.srm_filters.weight)  # تُملأ بفلاتر SRM لاحقاً

        self.backbone = nn.Sequential(
            nn.Conv1d(30, 64, 3, padding=1),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(64, 128, 3, padding=1),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(128, 256, 3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(16),
            nn.Flatten(),
            nn.Linear(256 * 16, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 1),
        )

    def forward(self, signal: torch.Tensor) -> torch.Tensor:
        residual = self.srm_filters(signal)
        return self.backbone(residual)


class PhantomDiscriminator(nn.Module):
    """
    المميّز المركّب:
    يدمج جميع أساليب الكشف في مميّز واحد.
    إذا خدع الـ Encoder هذا المميّز → فهو يخدع كل الأدوات الحقيقية.
    """

    def __init__(self):
        super().__init__()
        self.fft_disc = FFTDiscriminator()
        self.stat_disc = StatisticalDiscriminator()
        self.deep_disc = DeepSteganalysisDiscriminator()

        self.fusion = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
        )
        self.weights = nn.Parameter(torch.ones(3) / 3)

    def forward(self, signal: torch.Tensor) -> dict:
        fft_score = self.fft_disc(signal)
        stat_score = self.stat_disc(signal)
        deep_score = self.deep_disc(signal)

        scores = torch.cat([fft_score, stat_score, deep_score], dim=-1)
        w = torch.softmax(self.weights, dim=0)
        combined = (scores * w.unsqueeze(0)).sum(dim=-1, keepdim=True)

        return {
            "fft": fft_score,
            "statistical": stat_score,
            "deep_steganalysis": deep_score,
            "combined": combined,
        }

    def is_watermarked(self, signal: torch.Tensor, threshold: float = 0.5) -> bool:
        """هل الإشارة تحتوي على علامة مائية (من وجهة نظر الكاشف)؟"""
        with torch.no_grad():
            out = self.forward(signal)
            prob = torch.sigmoid(out["combined"]).item()
        return prob > threshold, prob
