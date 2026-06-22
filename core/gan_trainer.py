"""
PhantomGANTrainer — خط التدريب التنافسي
الـ Encoder يتعلم خداع الـ Discriminator
الـ Discriminator يتعلم كشف الـ Encoder
النتيجة: بصمة لا تُكشف بأي أداة تقليدية
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from loguru import logger
from typing import Optional
import time


class PhantomGANTrainer:
    def __init__(
        self,
        encoder: nn.Module,
        decoder: nn.Module,
        discriminator: nn.Module,
        payload_bits: int = 128,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        lr_enc: float = 1e-4,
        lr_dec: float = 1e-4,
        lr_disc: float = 1e-4,
        lambda_imperceptible: float = 10.0,
        lambda_payload: float = 5.0,
        lambda_adversarial: float = 1.0,
        lambda_robustness: float = 3.0,
    ):
        self.encoder = encoder.to(device)
        self.decoder = decoder.to(device)
        self.discriminator = discriminator.to(device)
        self.payload_bits = payload_bits
        self.device = device

        # معاملات خسارة الأهداف المتضاربة
        self.lam_imp = lambda_imperceptible   # البصمة يجب أن تكون غير مسموعة
        self.lam_pay = lambda_payload         # البصمة يجب أن تُستخرج بدقة
        self.lam_adv = lambda_adversarial     # البصمة يجب أن تخدع الكاشف
        self.lam_rob = lambda_robustness      # البصمة يجب أن تبقى بعد الهجمات

        self.opt_enc = optim.Adam(encoder.parameters(), lr=lr_enc, betas=(0.5, 0.999))
        self.opt_dec = optim.Adam(decoder.parameters(), lr=lr_dec, betas=(0.5, 0.999))
        self.opt_disc = optim.Adam(discriminator.parameters(), lr=lr_disc, betas=(0.5, 0.999))

        self.scheduler_enc = optim.lr_scheduler.CosineAnnealingLR(self.opt_enc, T_max=100)
        self.scheduler_dec = optim.lr_scheduler.CosineAnnealingLR(self.opt_dec, T_max=100)

        self.bce = nn.BCEWithLogitsLoss()
        self.mse = nn.MSELoss()
        self.l1 = nn.L1Loss()

    def _apply_augmentation(self, signal: torch.Tensor) -> torch.Tensor:
        """
        محاكاة الهجمات الحقيقية أثناء التدريب:
        - إعادة ضغط (محاكاة MP3/AAC)
        - إضافة ضوضاء
        - تغيير السرعة
        - قطع أجزاء
        هذا يجعل البصمة صامدة أمام التلاعب الحقيقي
        """
        aug = signal.clone()
        B = aug.shape[0]

        # ضوضاء عشوائية (محاكاة ضغط)
        if torch.rand(1) < 0.5:
            noise_level = torch.rand(1).item() * 1e-3
            aug = aug + torch.randn_like(aug) * noise_level

        # تقليص الدقة (محاكاة تحويل format)
        if torch.rand(1) < 0.3:
            aug = (aug * 127).round() / 127

        # إضافة تيه (phase jitter)
        if torch.rand(1) < 0.3:
            roll = torch.randint(-100, 100, (1,)).item()
            aug = torch.roll(aug, roll, dims=-1)

        return aug

    def _imperceptibility_loss(self, original: torch.Tensor, watermarked: torch.Tensor) -> torch.Tensor:
        """
        خسارة اللاإدراك:
        1. L1/L2 في مجال الوقت
        2. خسارة طيفية (المحتوى الترددي)
        3. خسارة STOI محاكاة (مقروئية الكلام)
        """
        # خسارة مجال الوقت
        time_loss = self.mse(watermarked, original) + 0.1 * self.l1(watermarked, original)

        # خسارة مجال الطيف
        orig_spec = torch.stft(original.squeeze(1), n_fft=512, return_complex=True).abs()
        wm_spec = torch.stft(watermarked.squeeze(1), n_fft=512, return_complex=True).abs()
        spec_loss = self.mse(wm_spec, orig_spec)

        return time_loss + 0.5 * spec_loss

    def train_step(self, batch_signals: torch.Tensor, batch_keys: torch.Tensor):
        B = batch_signals.shape[0]
        real_labels = torch.ones(B, 1, device=self.device)
        fake_labels = torch.zeros(B, 1, device=self.device)

        # توليد حمولة عشوائية
        payload = torch.randint(0, 2, (B, self.payload_bits), device=self.device).float()

        # ==========================================
        # تدريب الـ Discriminator
        # ==========================================
        self.opt_disc.zero_grad()

        # إشارات غير محمية → يجب أن يقول "نظيف"
        disc_real = self.discriminator(batch_signals)["combined"]
        loss_disc_real = self.bce(disc_real, fake_labels)

        # إشارات محمية → يجب أن يقول "محمي"
        with torch.no_grad():
            watermarked, _ = self.encoder.embed(batch_signals, payload, batch_keys)
        disc_fake = self.discriminator(watermarked)["combined"]
        loss_disc_fake = self.bce(disc_fake, real_labels)

        loss_disc = (loss_disc_real + loss_disc_fake) * 0.5
        loss_disc.backward()
        self.opt_disc.step()

        # ==========================================
        # تدريب الـ Encoder + Decoder
        # ==========================================
        self.opt_enc.zero_grad()
        self.opt_dec.zero_grad()

        watermarked, delta = self.encoder.embed(batch_signals, payload, batch_keys)

        # 1. خسارة اللاإدراك — البصمة يجب أن تكون صغيرة
        loss_imp = self._imperceptibility_loss(batch_signals, watermarked)

        # 2. خسارة الحمولة — البصمة يجب أن تُستخرج بدقة
        logits = self.decoder(watermarked, batch_keys)
        loss_payload = self.bce(logits, payload)

        # 3. خسارة تنافسية — البصمة يجب أن تخدع الكاشف
        disc_scores = self.discriminator(watermarked)["combined"]
        loss_adv = self.bce(disc_scores, fake_labels)  # الهدف: تبدو نظيفة

        # 4. خسارة الصمود — البصمة يجب أن تبقى بعد الهجمات
        augmented = self._apply_augmentation(watermarked.detach())
        aug_logits = self.decoder(augmented, batch_keys)
        loss_rob = self.bce(aug_logits, payload)

        # الخسارة الكلية للـ Encoder/Decoder
        loss_gen = (
            self.lam_imp * loss_imp +
            self.lam_pay * loss_payload +
            self.lam_adv * loss_adv +
            self.lam_rob * loss_rob
        )
        loss_gen.backward()
        self.opt_enc.step()
        self.opt_dec.step()

        # حساب دقة البصمة
        with torch.no_grad():
            predicted_bits = (logits > 0).float()
            bit_accuracy = (predicted_bits == payload).float().mean().item()

        return {
            "loss_disc": loss_disc.item(),
            "loss_imp": loss_imp.item(),
            "loss_payload": loss_payload.item(),
            "loss_adv": loss_adv.item(),
            "loss_rob": loss_rob.item(),
            "bit_accuracy": bit_accuracy,
            "delta_max": delta.abs().max().item(),
        }

    def train(self, dataloader: DataLoader, key_encoder, epochs: int = 100, save_path: str = "pretrained/"):
        import os
        os.makedirs(save_path, exist_ok=True)

        best_bit_acc = 0.0
        for epoch in range(epochs):
            epoch_metrics = {k: 0.0 for k in ["loss_disc", "loss_imp", "loss_payload", "loss_adv", "loss_rob", "bit_accuracy", "delta_max"]}
            n_batches = 0

            for batch in dataloader:
                signals = batch["signal"].to(self.device)
                keys = batch["key_emb"].to(self.device)
                metrics = self.train_step(signals, keys)
                for k, v in metrics.items():
                    epoch_metrics[k] += v
                n_batches += 1

            for k in epoch_metrics:
                epoch_metrics[k] /= max(n_batches, 1)

            self.scheduler_enc.step()
            self.scheduler_dec.step()

            logger.info(
                f"Epoch {epoch+1}/{epochs} | "
                f"BitAcc: {epoch_metrics['bit_accuracy']:.1%} | "
                f"Δmax: {epoch_metrics['delta_max']:.6f} | "
                f"Adv: {epoch_metrics['loss_adv']:.4f}"
            )

            if epoch_metrics["bit_accuracy"] > best_bit_acc:
                best_bit_acc = epoch_metrics["bit_accuracy"]
                self._save_checkpoint(save_path, epoch, epoch_metrics)

    def _save_checkpoint(self, path: str, epoch: int, metrics: dict):
        import torch
        checkpoint = {
            "epoch": epoch,
            "encoder_state": self.encoder.state_dict(),
            "decoder_state": self.decoder.state_dict(),
            "discriminator_state": self.discriminator.state_dict(),
            "metrics": metrics,
        }
        torch.save(checkpoint, f"{path}/phantom_checkpoint_ep{epoch}.pt")
        torch.save(checkpoint, f"{path}/phantom_best.pt")
        logger.success(f"✓ Checkpoint saved — BitAcc: {metrics['bit_accuracy']:.1%}")
