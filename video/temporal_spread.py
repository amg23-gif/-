"""
TemporalSpread — التوزيع الزمني-المكاني للبصمة
يوزع البصمة عبر آلاف الإطارات بدلاً من تضمينها في مكان واحد
هذا يجعل إزالتها مستحيلة بدون إتلاف الفيديو كاملاً
"""

import numpy as np
from core.phantom_key import PhantomKey


class TemporalSpread:
    """
    استراتيجية التوزيع الزمني:
    - كل bit من البصمة موزع على N إطار
    - المواضع محددة بالمفتاح السري (تبدو عشوائية)
    - التصويت بالأغلبية عند الاستخراج يضمن الصمود

    لإزالة البصمة، يجب على المهاجم:
    1. معرفة المواضع (مستحيل بدون المفتاح)
    2. أو تعديل كل إطار بشكل يُتلف الصورة
    """

    def __init__(
        self,
        payload_bits: int = 128,
        redundancy: int = 10,     # كل bit يتكرر في N إطار
        frame_stride: int = 3,    # تخطي كل N إطار
    ):
        self.payload_bits = payload_bits
        self.redundancy = redundancy
        self.frame_stride = frame_stride

    def get_frame_assignments(self, key: PhantomKey, total_frames: int) -> dict:
        """
        إرجاع خريطة: frame_index → (bit_index, instance_index)
        يُحدد في أي إطار يُضمَّن أي bit (حتمي بالمفتاح)
        """
        total_assignments = self.payload_bits * self.redundancy
        positions = key.get_embedding_positions(total_assignments, total_frames // self.frame_stride)
        positions = [p * self.frame_stride for p in positions]

        assignments = {}
        for assignment_idx, frame_idx in enumerate(positions):
            bit_idx = assignment_idx % self.payload_bits
            instance = assignment_idx // self.payload_bits
            assignments[frame_idx] = (bit_idx, instance)
        return assignments

    def majority_vote(self, extracted_votes: dict) -> np.ndarray:
        """
        تصويت الأغلبية لكل bit بناءً على قراءات متعددة.
        يضمن الصمود حتى لو تلف جزء من الإطارات.
        """
        bits = np.zeros(self.payload_bits, dtype=int)
        vote_counts = np.zeros((self.payload_bits, 2), dtype=int)

        for bit_idx, votes in extracted_votes.items():
            for vote in votes:
                vote_counts[bit_idx][vote] += 1

        for i in range(self.payload_bits):
            bits[i] = 1 if vote_counts[i][1] >= vote_counts[i][0] else 0

        return bits

    def survival_probability(self, n_frames_attacked: int, total_frames: int) -> float:
        """
        حساب احتمال بقاء البصمة بعد هجوم يحذف N إطار.
        """
        p_frame_survives = 1.0 - (n_frames_attacked / total_frames)
        p_redundancy_survives = 1.0 - (1.0 - p_frame_survives) ** self.redundancy
        return p_redundancy_survives
