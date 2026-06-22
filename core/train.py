"""
نقطة التشغيل الرئيسية للتدريب
تشغيل: python -m core.train --config config/model_config.yaml
"""

import argparse
import yaml
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
from loguru import logger

from core.encoder import PhantomEncoder
from core.decoder import PhantomDecoder
from core.discriminator import PhantomDiscriminator
from core.gan_trainer import PhantomGANTrainer
from core.phantom_key import PhantomKey


class AudioDataset(Dataset):
    """
    Dataset يحمّل ملفات صوتية ويحوّلها لـ tensors.
    يُولّد مفتاحاً عشوائياً لكل عينة.
    """

    def __init__(self, audio_dir: str, sr: int = 22050, chunk_len: int = 22050 * 5):
        self.sr = sr
        self.chunk_len = chunk_len
        self.files = list(Path(audio_dir).rglob("*.wav")) + \
                     list(Path(audio_dir).rglob("*.mp3")) + \
                     list(Path(audio_dir).rglob("*.flac"))
        if not self.files:
            raise ValueError(f"لا توجد ملفات صوتية في: {audio_dir}")
        logger.info(f"تم تحميل {len(self.files)} ملف صوتي")

    def __len__(self):
        return len(self.files) * 10  # تنويع العينات من كل ملف

    def __getitem__(self, idx):
        file_idx = idx % len(self.files)
        audio, _ = librosa.load(str(self.files[file_idx]), sr=self.sr, mono=True)

        # قطع عشوائية
        if len(audio) > self.chunk_len:
            start = np.random.randint(0, len(audio) - self.chunk_len)
            audio = audio[start: start + self.chunk_len]
        else:
            audio = np.pad(audio, (0, self.chunk_len - len(audio)))

        audio = torch.tensor(audio, dtype=torch.float32).unsqueeze(0)

        # مفتاح عشوائي لكل عينة
        key = PhantomKey.generate(f"owner_{idx}", f"content_{idx}")
        key_bytes = key._embedding_seed
        key_emb = torch.tensor(
            np.frombuffer(key_bytes, dtype=np.uint8).astype(np.float32) / 255.0
        ).repeat(8)[:256]

        return {"signal": audio, "key_emb": key_emb}


def main():
    parser = argparse.ArgumentParser(description="تدريب Neural Phantom GAN")
    parser.add_argument("--config", default="config/model_config.yaml")
    parser.add_argument("--data", required=True, help="مسار مجلد الصوت")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--resume", default=None, help="مسار checkpoint للاستئناف")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    mcfg = cfg["model"]
    tcfg = cfg["training"]
    epochs = args.epochs or tcfg["epochs"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"الجهاز: {device}")

    encoder = PhantomEncoder(
        payload_bits=mcfg["payload_bits"],
        key_dim=mcfg["key_dim"],
        base_channels=mcfg["base_channels"],
        n_residual=mcfg["n_residual"],
        max_delta=mcfg["max_delta"],
    )
    decoder = PhantomDecoder(
        payload_bits=mcfg["payload_bits"],
        key_dim=mcfg["key_dim"],
        base_channels=mcfg["base_channels"],
    )
    discriminator = PhantomDiscriminator()

    trainer = PhantomGANTrainer(
        encoder=encoder,
        decoder=decoder,
        discriminator=discriminator,
        payload_bits=mcfg["payload_bits"],
        device=device,
        lr_enc=tcfg["lr_encoder"],
        lr_dec=tcfg["lr_decoder"],
        lr_disc=tcfg["lr_discriminator"],
        lambda_imperceptible=tcfg["lambda_imperceptible"],
        lambda_payload=tcfg["lambda_payload"],
        lambda_adversarial=tcfg["lambda_adversarial"],
        lambda_robustness=tcfg["lambda_robustness"],
    )

    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device)
        trainer.encoder.load_state_dict(checkpoint["encoder_state"])
        trainer.decoder.load_state_dict(checkpoint["decoder_state"])
        trainer.discriminator.load_state_dict(checkpoint["discriminator_state"])
        logger.info(f"✓ تم استئناف التدريب من: {args.resume}")

    dataset = AudioDataset(args.data, sr=mcfg["sample_rate"])
    dataloader = DataLoader(
        dataset,
        batch_size=tcfg["batch_size"],
        shuffle=True,
        num_workers=4,
        pin_memory=(device == "cuda"),
    )

    logger.info(f"بدء التدريب — {epochs} epoch, {len(dataset)} عينة")
    trainer.train(dataloader, key_encoder=None, epochs=epochs, save_path=tcfg["save_path"])
    logger.success("✓ اكتمل التدريب!")


if __name__ == "__main__":
    main()
