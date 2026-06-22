"""
PhantomKey — إدارة المفاتيح السرية للبصمة الخفية
يُولّد مفتاحاً فريداً لكل مالك/محتوى، ويُشفّر معرّف الملكية داخل البصمة
"""

import os
import json
import hashlib
import hmac
import base64
import time
from dataclasses import dataclass, field
from typing import Optional
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.kdf.pbkdf2 import PBKDF2HMAC


@dataclass
class PhantomKey:
    owner: str
    content_id: str
    created_at: float = field(default_factory=time.time)
    _raw_key: bytes = field(default=None, repr=False)
    _embedding_seed: bytes = field(default=None, repr=False)

    @classmethod
    def generate(cls, owner: str, content_id: str, passphrase: Optional[str] = None) -> "PhantomKey":
        """
        توليد مفتاح جديد لبصمة خفية.
        إذا أُعطيت passphrase، تُستخدم لاشتقاق المفتاح (قابل للتكرار).
        بدونها، يُولَّد مفتاح عشوائي تاماً.
        """
        key = cls(owner=owner, content_id=content_id)

        if passphrase:
            salt = hashlib.sha256(f"{owner}:{content_id}".encode()).digest()
            kdf = PBKDF2HMAC(algorithm=hashes.SHA256(), length=64, salt=salt, iterations=480000)
            derived = kdf.derive(passphrase.encode())
            key._raw_key = derived[:32]
            key._embedding_seed = derived[32:]
        else:
            key._raw_key = os.urandom(32)
            key._embedding_seed = os.urandom(32)

        return key

    @classmethod
    def load(cls, path: str) -> "PhantomKey":
        """تحميل مفتاح محفوظ من ملف"""
        with open(path, "rb") as f:
            data = json.loads(f.read())
        key = cls(
            owner=data["owner"],
            content_id=data["content_id"],
            created_at=data["created_at"]
        )
        key._raw_key = base64.b64decode(data["raw_key"])
        key._embedding_seed = base64.b64decode(data["embedding_seed"])
        return key

    def save(self, path: str) -> None:
        """حفظ المفتاح في ملف (يجب حمايته!)"""
        data = {
            "owner": self.owner,
            "content_id": self.content_id,
            "created_at": self.created_at,
            "raw_key": base64.b64encode(self._raw_key).decode(),
            "embedding_seed": base64.b64encode(self._embedding_seed).decode(),
        }
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "wb") as f:
            f.write(json.dumps(data, indent=2).encode())

    def get_payload(self) -> bytes:
        """
        الحمولة المُشفّرة المُضمَّنة في المحتوى:
        تحتوي على معرّف المالك + معرّف المحتوى + الوقت
        لا يمكن فكّها بدون المفتاح السري
        """
        plaintext = json.dumps({
            "owner": self.owner,
            "content_id": self.content_id,
            "ts": int(self.created_at)
        }).encode()
        aesgcm = AESGCM(self._raw_key)
        nonce = hashlib.sha256(self._embedding_seed).digest()[:12]
        return aesgcm.encrypt(nonce, plaintext, None)

    def decrypt_payload(self, ciphertext: bytes) -> dict:
        """فك تشفير الحمولة المستخرجة من المحتوى"""
        aesgcm = AESGCM(self._raw_key)
        nonce = hashlib.sha256(self._embedding_seed).digest()[:12]
        plaintext = aesgcm.decrypt(nonce, ciphertext, None)
        return json.loads(plaintext)

    def get_embedding_positions(self, n_positions: int, space_size: int) -> list:
        """
        توليد مواضع التضمين العشوائية الحتمية.
        نفس المفتاح → نفس المواضع دائماً.
        يستحيل تخمينها بدون المفتاح.
        """
        import struct
        positions = []
        seed = self._embedding_seed
        for i in range(n_positions):
            h = hmac.new(seed, struct.pack(">I", i), "sha256").digest()
            pos = int.from_bytes(h[:4], "big") % space_size
            positions.append(pos)
        return positions

    def __repr__(self):
        return f"PhantomKey(owner='{self.owner}', content_id='{self.content_id}')"
