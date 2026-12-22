"""Encryption and fingerprinting for secrets."""

import base64
import hashlib
import hmac

from cryptography.fernet import Fernet, InvalidToken


class SecretBox:
    """Encrypts stored secrets and fingerprints them, both keyed by the app secret."""

    def __init__(self, app_secret: str) -> None:
        key = base64.urlsafe_b64encode(hashlib.sha256(app_secret.encode()).digest())
        self._fernet = Fernet(key)
        self._hmac_secret = app_secret.encode()

    def encrypt(self, text: str) -> str:
        return self._fernet.encrypt(text.encode()).decode()

    def decrypt(self, token: str) -> str:
        try:
            return self._fernet.decrypt(token.encode()).decode()
        except InvalidToken:
            raise ValueError("cannot decrypt token") from None

    def fingerprint(self, text: str) -> str:
        return hmac.new(self._hmac_secret, text.encode(), hashlib.sha256).hexdigest()
