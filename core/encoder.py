"""
PhantomEncoder — شبكة التضمين العصبية
تضمّن البصمة في الإشارة بطريقة لا تُكشف بأي أداة تحليل تقليدية
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.InstanceNorm1d(channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, 3, padding=1),
            nn.InstanceNorm1d(channels),
        )

    def forward(self, x):
        return x + self.net(x)


class KeyConditionedFiLM(nn.Module):
    """
    Feature-wise Linear Modulation مشروطة بالمفتاح السري.
    المفتاح يتحكم في طريقة التضمين — بدونه يستحيل الاستخراج.
    """
    def __init__(self, channels: int, key_dim: int = 256):
        super().__init__()
        self.gamma = nn.Linear(key_dim, channels)
        self.beta = nn.Linear(key_dim, channels)

    def forward(self, x: torch.Tensor, key_emb: torch.Tensor) -> torch.Tensor:
        gamma = self.gamma(key_emb).unsqueeze(-1)
        beta = self.beta(key_emb).unsqueeze(-1)
        return gamma * x + beta


class PhantomEncoder(nn.Module):
    """
    شبكة التضمين الرئيسية.

    المدخلات:
        signal:  (B, 1, T) — إشارة الصوت الأصلية
        payload: (B, P)    — الحمولة (البصمة) كمتجه ثنائي
        key_emb: (B, K)    — تمثيل المفتاح السري

    المخرجات:
        delta:   (B, 1, T) — التعديل المُضاف للإشارة (يجب أن يكون صغيراً جداً)
    """

    def __init__(
        self,
        payload_bits: int = 128,
        key_dim: int = 256,
        base_channels: int = 64,
        n_residual: int = 8,
        max_delta: float = 1e-3,
    ):
        super().__init__()
        self.max_delta = max_delta

        # ترميز الحمولة
        self.payload_encoder = nn.Sequential(
            nn.Linear(payload_bits, 256),
            nn.GELU(),
            nn.Linear(256, 512),
            nn.GELU(),
        )

        # ترميز المفتاح
        self.key_encoder = nn.Sequential(
            nn.Linear(key_dim, 256),
            nn.GELU(),
            nn.Linear(256, 256),
            nn.GELU(),
        )

        # شبكة التضمين
        self.signal_encoder = nn.Sequential(
            nn.Conv1d(1, base_channels, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(base_channels, base_channels * 2, 5, padding=2),
            nn.GELU(),
        )

        self.film = KeyConditionedFiLM(base_channels * 2, 256)

        self.residual_blocks = nn.ModuleList([
            ResidualBlock(base_channels * 2) for _ in range(n_residual)
        ])

        self.context_mixer = nn.MultiheadAttention(
            embed_dim=base_channels * 2,
            num_heads=4,
            batch_first=True,
            dropout=0.1,
        )

        self.decoder = nn.Sequential(
            nn.Conv1d(base_channels * 2 + 512, base_channels, 5, padding=2),
            nn.GELU(),
            nn.Conv1d(base_channels, 1, 7, padding=3),
            nn.Tanh(),
        )

    def forward(
        self,
        signal: torch.Tensor,
        payload: torch.Tensor,
        key_emb: torch.Tensor,
    ) -> torch.Tensor:
        B, _, T = signal.shape

        # ترميز الحمولة والمفتاح
        payload_feat = self.payload_encoder(payload.float())          # (B, 512)
        key_feat = self.key_encoder(key_emb)                         # (B, 256)

        # ترميز الإشارة
        x = self.signal_encoder(signal)                               # (B, C, T)

        # تطبيق الشرط بالمفتاح
        x = self.film(x, key_feat)

        # كتل الترحيل
        for block in self.residual_blocks:
            x = block(x)

        # انتباه سياقي
        x_t = rearrange(x, "b c t -> b t c")
        x_t, _ = self.context_mixer(x_t, x_t, x_t)
        x = rearrange(x_t, "b t c -> b c t")

        # دمج ميزة الحمولة مع الإشارة
        payload_expanded = payload_feat.unsqueeze(-1).expand(-1, -1, T)
        x = torch.cat([x, payload_expanded], dim=1)

        # توليد التعديل
        delta = self.decoder(x)  # (B, 1, T) في نطاق [-1, 1]

        # تقييد حجم التعديل — يجب أن يكون أصغر من عتبة الإدراك
        delta = delta * self.max_delta

        return delta

    def embed(self, signal: torch.Tensor, payload: torch.Tensor, key_emb: torch.Tensor) -> torch.Tensor:
        """تضمين البصمة وإضافتها للإشارة الأصلية"""
        delta = self.forward(signal, payload, key_emb)
        watermarked = signal + delta
        # الإبقاء في نطاق الصوت القانوني [-1, 1]
        return torch.clamp(watermarked, -1.0, 1.0), delta
