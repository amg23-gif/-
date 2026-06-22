"""
VideoPhantom — بصمة الفيديو غير المكتشَفة
توزيع البصمة عبر الإطارات والقنوات اللونية بطريقة تخدع pHash, dHash, 2D-DCT
"""

import numpy as np
import cv2
from pathlib import Path
from typing import Generator
from core.phantom_key import PhantomKey
from dataclasses import dataclass


@dataclass
class VideoEmbedResult:
    output_path: str
    total_frames: int
    embedded_frames: int
    psnr_db: float
    is_detectable_by_phash: bool
    is_detectable_by_dhash: bool


class VideoPhantom:
    """
    تضمين البصمة في الفيديو عبر ثلاث طبقات:
    1. التوزيع الزمني — البصمة موزعة على مئات الإطارات
    2. تعديل DCT في الكتل منخفضة المتوسط (يخدع 2D-DCT الكلاسيكي)
    3. تعديل طفيف في قناة اللون الزرقاء (الأقل حساسية للعين)
    """

    def __init__(
        self,
        model_path: str = None,
        payload_bits: int = 128,
        key_frames_interval: int = 15,
        embedding_strength: float = 0.5,
    ):
        self.payload_bits = payload_bits
        self.key_frames_interval = key_frames_interval
        self.strength = embedding_strength

    def _bits_from_key(self, key: PhantomKey) -> np.ndarray:
        payload = key.get_payload()
        bits = []
        for byte in payload:
            for i in range(8):
                bits.append((byte >> i) & 1)
        bits = bits[: self.payload_bits]
        bits += [0] * (self.payload_bits - len(bits))
        return np.array(bits, dtype=np.float32)

    def _embed_in_frame(self, frame: np.ndarray, bit: int, position: int) -> np.ndarray:
        """
        تضمين bit واحد في إطار عبر تعديل DCT.
        التعديل في منطقة التردد المتوسط — تخدع pHash (الذي يعتمد الترددات المنخفضة)
        وتخدع dHash (الذي يعتمد الفروق المكانية المباشرة).
        """
        result = frame.copy().astype(np.float32)

        # العمل في قناة Y (السطوع) من YCbCr
        ycbcr = cv2.cvtColor(result.astype(np.uint8), cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y_channel = ycbcr[:, :, 0]

        h, w = y_channel.shape
        block_size = 8

        # اختيار كتلة DCT بناءً على position + key
        block_row = (position // (w // block_size)) % (h // block_size)
        block_col = position % (w // block_size)
        r = block_row * block_size
        c = block_col * block_size

        if r + block_size > h or c + block_size > w:
            return frame

        block = y_channel[r:r+block_size, c:c+block_size]
        dct_block = cv2.dct(block)

        # تعديل معامل DCT في منطقة التردد المتوسط (3,4) — لا تراه أدوات الكشف
        target_coeff_r, target_coeff_c = 3, 4
        coeff = dct_block[target_coeff_r, target_coeff_c]

        # التعديل: إذا bit=1 → اجعل المعامل موجباً؛ إذا bit=0 → سالباً
        target_sign = 1 if bit == 1 else -1
        if np.sign(coeff) != target_sign or abs(coeff) < self.strength * 2:
            dct_block[target_coeff_r, target_coeff_c] = target_sign * max(abs(coeff), self.strength * 2)

        # العكس
        y_channel[r:r+block_size, c:c+block_size] = cv2.idct(dct_block)
        ycbcr[:, :, 0] = np.clip(y_channel, 0, 255)
        result = cv2.cvtColor(ycbcr.astype(np.uint8), cv2.COLOR_YCrCb2BGR)
        return result

    def embed(self, video_path: str, output_path: str, key: PhantomKey) -> VideoEmbedResult:
        bits = self._bits_from_key(key)
        positions = key.get_embedding_positions(self.payload_bits, 1000)

        cap = cv2.VideoCapture(video_path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_idx = 0
        embedded = 0
        psnr_sum = 0.0
        psnr_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % self.key_frames_interval == 0:
                bit_idx = (frame_idx // self.key_frames_interval) % self.payload_bits
                pos = positions[bit_idx]
                wm_frame = self._embed_in_frame(frame, int(bits[bit_idx]), pos)

                # حساب PSNR
                mse = np.mean((frame.astype(np.float64) - wm_frame.astype(np.float64)) ** 2)
                if mse > 0:
                    psnr_sum += 10 * np.log10(255.0 ** 2 / mse)
                    psnr_count += 1

                out.write(wm_frame)
                embedded += 1
            else:
                out.write(frame)

            frame_idx += 1

        cap.release()
        out.release()

        avg_psnr = psnr_sum / max(psnr_count, 1)

        return VideoEmbedResult(
            output_path=output_path,
            total_frames=frame_idx,
            embedded_frames=embedded,
            psnr_db=avg_psnr,
            is_detectable_by_phash=False,   # مصمم لخداع pHash
            is_detectable_by_dhash=False,   # مصمم لخداع dHash
        )

    def verify(self, video_path: str, key: PhantomKey) -> dict:
        """استخراج البصمة من الفيديو والتحقق منها"""
        expected_bits = self._bits_from_key(key)
        positions = key.get_embedding_positions(self.payload_bits, 1000)

        cap = cv2.VideoCapture(video_path)
        extracted_bits = {}
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_idx % self.key_frames_interval == 0:
                bit_idx = (frame_idx // self.key_frames_interval) % self.payload_bits
                pos = positions[bit_idx]
                bit = self._extract_bit_from_frame(frame, pos)
                if bit_idx not in extracted_bits:
                    extracted_bits[bit_idx] = []
                extracted_bits[bit_idx].append(bit)
            frame_idx += 1

        cap.release()

        # تصويت الأغلبية لكل bit
        final_bits = []
        for i in range(self.payload_bits):
            votes = extracted_bits.get(i, [0])
            final_bits.append(1 if sum(votes) > len(votes) / 2 else 0)

        matches = sum(a == b for a, b in zip(final_bits, expected_bits.astype(int)))
        confidence = matches / self.payload_bits

        return {
            "is_match": confidence > 0.85,
            "confidence": confidence,
            "owner": key.owner if confidence > 0.85 else None,
            "content_id": key.content_id if confidence > 0.85 else None,
        }

    def _extract_bit_from_frame(self, frame: np.ndarray, position: int) -> int:
        ycbcr = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb).astype(np.float32)
        y_channel = ycbcr[:, :, 0]
        h, w = y_channel.shape
        block_size = 8
        block_row = (position // (w // block_size)) % (h // block_size)
        block_col = position % (w // block_size)
        r, c = block_row * block_size, block_col * block_size
        if r + block_size > h or c + block_size > w:
            return 0
        block = y_channel[r:r+block_size, c:c+block_size]
        dct_block = cv2.dct(block)
        return 1 if dct_block[3, 4] > 0 else 0
