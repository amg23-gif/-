"""
PhantomDecoder — شبكة الاستخراج العصبية
تستخرج البصمة من المحتوى بالمفتاح السري فقط
بدون المفتاح: الاستخراج مستحيل رياضياً
"""

import torch
import torch.nn as nn
from einops import rearrange


class PhantomDecoder(nn.Module):
    """
    المدخلات:
        signal:  (B, 1, T) — إشارة الصوت (قد تكون مضغوطة أو معدّلة)
        key_emb: (B, K)    — تمثيل المفتاح السري (شرط ضروري)

    المخرجات:
        payload_logits: (B, P) — احتمالات كل bit في البصمة
    """

    def __init__(
        self,
        payload_bits: int = 128,
        key_dim: int = 256,
        base_channels: int = 64,
    ):
        super().__init__()
        self.payload_bits = payload_bits

        self.key_encoder = nn.Sequential(
            nn.Linear(key_dim, 256),
            nn.GELU(),
            nn.Linear(256, 256),
        )

        # استخراج الميزات من الإشارة
        self.feature_extractor = nn.Sequential(
            nn.Conv1d(1, base_channels, 7, padding=3),
            nn.GELU(),
            nn.Conv1d(base_channels, base_channels * 2, 5, padding=2, stride=2),
            nn.GELU(),
            nn.Conv1d(base_channels * 2, base_channels * 4, 5, padding=2, stride=2),
            nn.GELU(),
            nn.Conv1d(base_channels * 4, base_channels * 8, 3, padding=1, stride=2),
            nn.GELU(),
        )

        # انتباه عالمي لدمج المعلومات من الإشارة كاملها
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=base_channels * 8,
            nhead=8,
            dim_feedforward=1024,
            batch_first=True,
            dropout=0.1,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=4)

        # استخراج البصمة مع الشرط بالمفتاح
        self.payload_head = nn.Sequential(
            nn.Linear(base_channels * 8 + 256, 512),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(512, payload_bits),
        )

    def forward(self, signal: torch.Tensor, key_emb: torch.Tensor) -> torch.Tensor:
        key_feat = self.key_encoder(key_emb)          # (B, 256)

        x = self.feature_extractor(signal)             # (B, C, T')
        x = rearrange(x, "b c t -> b t c")
        x = self.transformer(x)                        # (B, T', C)
        x = x.mean(dim=1)                              # (B, C) — تجميع عالمي

        combined = torch.cat([x, key_feat], dim=-1)   # (B, C + 256)
        logits = self.payload_head(combined)           # (B, P)
        return logits

    def extract_bits(self, signal: torch.Tensor, key_emb: torch.Tensor) -> torch.Tensor:
        """استخراج البصمة كمتجه ثنائي (0 و 1)"""
        logits = self.forward(signal, key_emb)
        return (logits > 0).long()
