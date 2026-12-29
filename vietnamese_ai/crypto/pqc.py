"""Lớp Mật Mã Hậu Lượng Tử Lai (Post-Quantum Hybrid Cryptography — NIST FIPS 203 & FIPS 204).

Cung cấp bộ nguyên thủy mật mã học hậu lượng tử chuẩn hóa (Defense-in-Depth Hybrid) dùng chung
và tương thích bit-for-bit giữa:
- `vietnamese-ai` & `EvoNet-Studio Enterprise` (Python `cryptography>=46` / OpenSSL 3.5+)
- `evonet-studio-portal` (Cloudflare Workers TypeScript `@noble/post-quantum` + WebCrypto)
- `evonet-desktop` (Rust `fips203` + `fips204` + `ed25519-dalek` + `x25519-dalek` + `aes-gcm`)

Hai trụ cột cốt lõi:
1. **Chữ ký số Lai (`pqc-hybrid-v4`: `Ed25519 + ML-DSA-65`, NIST FIPS 204):**
   - Ký & xác thực License v4, CRL, Artifact/Model Manifest (GGUF/ONNX) và Proof-of-Inference (PoI).
   - Tách miền nghiêm ngặt (`license`, `crl`, `artifact`, `poi`) ngăn chặn tấn công phát lại chéo miền.
   - Bắt buộc CẢ HAI chữ ký `Ed25519` và `ML-DSA-65` đều hợp lệ mới chấp nhận.
2. **Trao đổi khóa & Mã hóa Đầu-Cuối Lai (`X25519 + ML-KEM-768 + HKDF-SHA256 + AES-256-GCM`, NIST FIPS 203):**
   - Bảo vệ kênh Desktop <-> Studio chống tấn công "Harvest Now, Decrypt Later" (HNDL).
   - Bộ kết hợp khóa lai (Hybrid KEM Combiner) ràng buộc cả hai ciphertext & khóa công khai vào salt HKDF.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

PQC_HYBRID_SCHEME = "pqc-hybrid-v4"
PQC_HYBRID_ALGORITHMS = ["Ed25519", "ML-DSA-65"]
PQC_E2EE_ALG = "X25519-MLKEM768-HKDF-SHA256-AES256GCM"

ED25519_KEY_DOMAIN = b"evonet-ed25519-key-v3:"
MLDSA65_KEY_DOMAIN = b"evonet-mldsa65-key-v4:"
X25519_KEM_KEY_DOMAIN = b"evonet-x25519-kem-v1:"
MLKEM768_KEM_KEY_DOMAIN = b"evonet-mlkem768-kem-v1:"

HYBRID_KEM_SALT_DOMAIN = b"evonet-hybrid-kem-v1:"
HYBRID_KEM_HKDF_INFO = b"evonet-pqc-e2ee-aes256gcm-v1"

PQC_DOMAIN_MAP: Dict[str, bytes] = {
    "license": b"evonet-license-pqc-hybrid-v4:",
    "crl": b"evonet-crl-pqc-hybrid-v4:",
    "artifact": b"evonet-artifact-pqc-hybrid-v4:",
    "poi": b"evonet-poi-pqc-hybrid-v4:",
}

THONG_SO_PQC_HYBRID: Dict[str, Any] = {
    "scheme": PQC_HYBRID_SCHEME,
    "signature_standard": "Hybrid Ed25519 (RFC 8032) + ML-DSA-65 (NIST FIPS 204)",
    "kem_standard": "Hybrid X25519 (RFC 7748) + ML-KEM-768 (NIST FIPS 203) + HKDF-SHA256 + AES-256-GCM",
    "mldsa65_pk_bytes": 1952,
    "mldsa65_sig_bytes": 3309,
    "mlkem768_pk_bytes": 1184,
    "mlkem768_ct_bytes": 1088,
    "aead_key_bits": 256,
    "nist_security_level": 3,
}


def _load_pqc_primitives():
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PrivateKey,
            Ed25519PublicKey,
        )
        from cryptography.hazmat.primitives.asymmetric.mldsa import (
            MLDSA65PrivateKey,
            MLDSA65PublicKey,
        )
        from cryptography.hazmat.primitives.asymmetric.mlkem import (
            MLKEM768PrivateKey,
            MLKEM768PublicKey,
        )
        from cryptography.hazmat.primitives.asymmetric.x25519 import (
            X25519PrivateKey,
            X25519PublicKey,
        )
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        from cryptography.hazmat.primitives.kdf.hkdf import HKDF

        return {
            "InvalidSignature": InvalidSignature,
            "hashes": hashes,
            "serialization": serialization,
            "Ed25519PrivateKey": Ed25519PrivateKey,
            "Ed25519PublicKey": Ed25519PublicKey,
            "MLDSA65PrivateKey": MLDSA65PrivateKey,
            "MLDSA65PublicKey": MLDSA65PublicKey,
            "MLKEM768PrivateKey": MLKEM768PrivateKey,
            "MLKEM768PublicKey": MLKEM768PublicKey,
            "X25519PrivateKey": X25519PrivateKey,
            "X25519PublicKey": X25519PublicKey,
            "AESGCM": AESGCM,
            "HKDF": HKDF,
        }
    except Exception as exc:  # pragma: no cover - environment dependent
        raise RuntimeError(
            "PQC Hybrid (NIST FIPS 203 ML-KEM-768 & FIPS 204 ML-DSA-65) requires "
            "`cryptography>=46.0.0` built against OpenSSL 3.5+. "
            "Install via: pip install 'vietnamese-ai[pqc]' or pip install 'cryptography>=46.0.0'."
        ) from exc


def is_pqc_available() -> bool:
    """Kiểm tra môi trường Python hiện tại có hỗ trợ NIST FIPS 203/204 PQC hay không."""
    try:
        _load_pqc_primitives()
        return True
    except RuntimeError:
        return False


def canonical_json_bytes(payload: Any) -> bytes:
    """Tuần tự hóa JSON chuẩn hóa (khóa sắp xếp tăng dần, không khoảng trắng thừa, từ chối NaN/Infinity)."""
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def _b64e(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.b64decode(str(text or "").strip().encode("ascii"), validate=True)


def _signing_message(payload: Any, envelope_type: str) -> bytes:
    if envelope_type not in PQC_DOMAIN_MAP:
        raise ValueError(f"Unsupported PQC envelope_type '{envelope_type}'. Expected one of {sorted(PQC_DOMAIN_MAP)}.")
    return PQC_DOMAIN_MAP[envelope_type] + canonical_json_bytes(payload)


def derive_pqc_hybrid_signing_keypair(secret: str) -> Tuple[Any, Any, str, str]:
    """Suy dẫn cặp khóa ký lai tất định (`Ed25519` + `ML-DSA-65`) từ khóa bí mật gốc.

    Tương thích bit-for-bit với `src/crypto/pqc.ts` (Cloudflare Workers) và `evonet-core/src/pqc.rs` (Rust).
    """
    c = _load_pqc_primitives()
    if not isinstance(secret, str) or not secret.strip():
        raise ValueError("PQC secret must be a non-empty string (refusing deterministic derivation from empty secret).")
    secret_bytes = secret.encode("utf-8")
    if len(secret_bytes) < 8:
        raise ValueError("PQC secret must be at least 8 bytes long.")
    ed_seed = hashlib.sha256(ED25519_KEY_DOMAIN + secret_bytes).digest()
    ml_seed = hashlib.sha256(MLDSA65_KEY_DOMAIN + secret_bytes).digest()

    ed_priv = c["Ed25519PrivateKey"].from_private_bytes(ed_seed)
    ed_pub_hex = ed_priv.public_key().public_bytes(
        encoding=c["serialization"].Encoding.Raw,
        format=c["serialization"].PublicFormat.Raw,
    ).hex()

    ml_priv = c["MLDSA65PrivateKey"].from_seed_bytes(ml_seed)
    ml_pub_b64 = _b64e(ml_priv.public_key().public_bytes_raw())
    return ed_priv, ml_priv, ed_pub_hex, ml_pub_b64


def compute_pqc_hybrid_public_keys(secret: str) -> Dict[str, str]:
    """Trả về khóa công khai lai (`ed25519_pub` hex 64 ký tự + `mldsa65_pub` base64 1952 bytes)."""
    _, _, ed_pub_hex, ml_pub_b64 = derive_pqc_hybrid_signing_keypair(secret)
    return {
        "scheme": PQC_HYBRID_SCHEME,
        "ed25519_pub": ed_pub_hex,
        "mldsa65_pub": ml_pub_b64,
        "mldsa65_fingerprint_sha256": hashlib.sha256(_b64d(ml_pub_b64)).hexdigest()[:16],
    }


def sign_pqc_hybrid_envelope(
    secret: str,
    payload: Dict[str, Any],
    envelope_type: str = "license",
) -> Dict[str, Any]:
    """Ký phong bì JSON bằng chữ ký lai `pqc-hybrid-v4` (`Ed25519` + `ML-DSA-65`)."""
    ed_priv, ml_priv, ed_pub_hex, ml_pub_b64 = derive_pqc_hybrid_signing_keypair(secret)
    msg = _signing_message(payload, envelope_type)
    ed_sig_hex = ed_priv.sign(msg).hex()
    ml_sig_b64 = _b64e(ml_priv.sign(msg))
    return {
        "version": 4,
        "scheme": PQC_HYBRID_SCHEME,
        "algorithms": list(PQC_HYBRID_ALGORITHMS),
        "envelope_type": envelope_type,
        "payload": payload,
        "signature": {
            "ed25519_sig": ed_sig_hex,
            "ed25519_pub": ed_pub_hex,
            "mldsa65_sig": ml_sig_b64,
            "mldsa65_pub": ml_pub_b64,
        },
    }


PQC_E2EE_ALLOWED_KEYS = frozenset(
    {
        "version",
        "alg",
        "key_id",
        "ephemeral_x25519_pk",
        "mlkem768_ct",
        "nonce",
        "ciphertext",
        "aad",
    }
)


def verify_pqc_hybrid_envelope(
    envelope: Dict[str, Any],
    expected_ed25519_pub_hex: str,
    expected_mldsa65_pub_b64: str,
    expected_envelope_type: str = "license",
) -> Tuple[bool, Any]:
    """Xác thực nghiêm ngặt phong bì `pqc-hybrid-v4`: CẢ HAI chữ ký `Ed25519` và `ML-DSA-65` phải hợp lệ."""
    # Re-raise RuntimeError if cryptography>=46 / OpenSSL 3.5+ is missing (never swallow as signature mismatch)
    c = _load_pqc_primitives()
    try:
        if not isinstance(envelope, dict):
            return False, "Invalid pqc-hybrid-v4 envelope: expected JSON object."
        ver = envelope.get("version")
        if type(ver) is not int or ver != 4:
            return False, f"Unexpected pqc-hybrid-v4 envelope version: {ver!r}"
        if envelope.get("scheme") != PQC_HYBRID_SCHEME:
            return False, f"Unexpected scheme: {envelope.get('scheme')!r}"
        env_type = str(envelope.get("envelope_type") or "")
        if env_type != expected_envelope_type:
            return (
                False,
                f"Domain separation violation: expected envelope_type={expected_envelope_type!r}, got {env_type!r}.",
            )
        payload = envelope.get("payload")
        sig_block = envelope.get("signature")
        if not isinstance(payload, dict) or not isinstance(sig_block, dict):
            return False, "Malformed pqc-hybrid-v4 envelope: missing payload or signature block."

        got_ed_pub = str(sig_block.get("ed25519_pub") or "").strip().lower()
        exp_ed_pub = str(expected_ed25519_pub_hex or "").strip().lower()
        if not exp_ed_pub or not hmac.compare_digest(got_ed_pub, exp_ed_pub):
            return False, "Ed25519 public key mismatch in pqc-hybrid-v4 envelope."

        got_ml_pub_b64 = str(sig_block.get("mldsa65_pub") or "").strip()
        exp_ml_pub_b64 = str(expected_mldsa65_pub_b64 or "").strip()
        got_ml_pub = _b64d(got_ml_pub_b64)
        exp_ml_pub = _b64d(exp_ml_pub_b64)
        if len(got_ml_pub) != 1952 or not hmac.compare_digest(got_ml_pub, exp_ml_pub):
            return False, "ML-DSA-65 public key mismatch in pqc-hybrid-v4 envelope."

        ed_sig = bytes.fromhex(str(sig_block.get("ed25519_sig") or "").strip())
        ml_sig = _b64d(str(sig_block.get("mldsa65_sig") or "").strip())
        if len(ed_sig) != 64:
            return False, "Invalid Ed25519 signature length."
        if len(ml_sig) != 3309:
            return False, "Invalid ML-DSA-65 signature length."

        msg = _signing_message(payload, expected_envelope_type)

        ed_pk = c["Ed25519PublicKey"].from_public_bytes(bytes.fromhex(got_ed_pub))
        ed_pk.verify(ed_sig, msg)

        ml_pk = c["MLDSA65PublicKey"].from_public_bytes(got_ml_pub)
        ml_pk.verify(ml_sig, msg)

        return True, payload
    except Exception as exc:
        return False, f"pqc-hybrid-v4 signature verification failed: {exc}"


# =============================================================================
# Hybrid Post-Quantum KEM + AES-256-GCM E2EE (NIST FIPS 203: X25519 + ML-KEM-768)
# =============================================================================


@dataclass
class HybridKemKeypair:
    """Cặp khóa trao đổi khóa hậu lượng tử lai (`X25519` + `ML-KEM-768`)."""

    key_id: str
    x25519_priv: Any
    mlkem768_priv: Any
    x25519_pub_raw: bytes
    mlkem768_pub_raw: bytes

    @classmethod
    def generate(cls, key_id: Optional[str] = None) -> "HybridKemKeypair":
        c = _load_pqc_primitives()
        x_priv = c["X25519PrivateKey"].generate()
        ml_priv = c["MLKEM768PrivateKey"].generate()
        x_pub = x_priv.public_key().public_bytes(
            encoding=c["serialization"].Encoding.Raw,
            format=c["serialization"].PublicFormat.Raw,
        )
        ml_pub = ml_priv.public_key().public_bytes_raw()
        kid = key_id or ("pqc-kem-" + hashlib.sha256(x_pub + ml_pub).hexdigest()[:12])
        return cls(
            key_id=kid,
            x25519_priv=x_priv,
            mlkem768_priv=ml_priv,
            x25519_pub_raw=x_pub,
            mlkem768_pub_raw=ml_pub,
        )

    @classmethod
    def from_seed(cls, seed_secret: str, key_id: Optional[str] = None) -> "HybridKemKeypair":
        """Tạo cặp khóa KEM lai tất định từ khóa gốc (ổn định qua các lần khởi động server)."""
        c = _load_pqc_primitives()
        if not isinstance(seed_secret, str) or not seed_secret.strip():
            raise ValueError("PQC KEM seed_secret must be a non-empty string.")
        sb = seed_secret.encode("utf-8")
        if len(sb) < 8:
            raise ValueError("PQC KEM seed_secret must be at least 8 bytes long.")
        x_seed = hashlib.sha256(X25519_KEM_KEY_DOMAIN + sb).digest()
        ml_seed = hashlib.sha512(MLKEM768_KEM_KEY_DOMAIN + sb).digest()  # 64 bytes (d || z)
        x_priv = c["X25519PrivateKey"].from_private_bytes(x_seed)
        ml_priv = c["MLKEM768PrivateKey"].from_seed_bytes(ml_seed)
        x_pub = x_priv.public_key().public_bytes(
            encoding=c["serialization"].Encoding.Raw,
            format=c["serialization"].PublicFormat.Raw,
        )
        ml_pub = ml_priv.public_key().public_bytes_raw()
        kid = key_id or ("pqc-kem-" + hashlib.sha256(x_pub + ml_pub).hexdigest()[:12])
        return cls(
            key_id=kid,
            x25519_priv=x_priv,
            mlkem768_priv=ml_priv,
            x25519_pub_raw=x_pub,
            mlkem768_pub_raw=ml_pub,
        )

    def public_bundle(self) -> Dict[str, Any]:
        return {
            "key_id": self.key_id,
            "alg": PQC_E2EE_ALG,
            "x25519_pub_b64": _b64e(self.x25519_pub_raw),
            "mlkem768_pub_b64": _b64e(self.mlkem768_pub_raw),
            "fingerprint_sha256": hashlib.sha256(self.x25519_pub_raw + self.mlkem768_pub_raw).hexdigest()[:16],
        }

    def open_bytes(self, envelope: Dict[str, Any], expected_aad: Optional[str] = None) -> bytes:
        return pqc_open_bytes(
            envelope=envelope,
            x25519_priv=self.x25519_priv,
            mlkem768_priv=self.mlkem768_priv,
            recipient_x25519_pub_raw=self.x25519_pub_raw,
            expected_aad=expected_aad,
        )

    def open_json(self, envelope: Dict[str, Any], expected_aad: Optional[str] = None) -> Any:
        raw = self.open_bytes(envelope, expected_aad=expected_aad)
        return json.loads(raw.decode("utf-8"))


def _derive_hybrid_aead_key(
    ss_mlkem: bytes,
    ss_x25519: bytes,
    kem_ct: bytes,
    eph_x25519_pub: bytes,
    recipient_x25519_pub: bytes,
) -> bytes:
    """Bộ kết hợp khóa lai (Hybrid KEM Combiner): HKDF-SHA256 ràng buộc toàn bộ ciphertext & public key."""
    c = _load_pqc_primitives()
    ikm = ss_mlkem + ss_x25519
    salt = hashlib.sha256(
        HYBRID_KEM_SALT_DOMAIN + kem_ct + eph_x25519_pub + recipient_x25519_pub
    ).digest()
    return c["HKDF"](
        algorithm=c["hashes"].SHA256(),
        length=32,
        salt=salt,
        info=HYBRID_KEM_HKDF_INFO,
    ).derive(ikm)


def pqc_seal_bytes(
    plaintext: bytes,
    recipient_x25519_pub_b64: str,
    recipient_mlkem768_pub_b64: str,
    key_id: str = "",
    aad: str = "",
) -> Dict[str, Any]:
    """Mã hóa đầu-cuối dữ liệu bằng `X25519 + ML-KEM-768 + HKDF-SHA256 + AES-256-GCM`."""
    c = _load_pqc_primitives()
    rec_x_raw = _b64d(recipient_x25519_pub_b64)
    rec_ml_raw = _b64d(recipient_mlkem768_pub_b64)
    if len(rec_x_raw) != 32:
        raise ValueError("Invalid recipient X25519 public key length (expected 32 bytes).")
    if len(rec_ml_raw) != 1184:
        raise ValueError("Invalid recipient ML-KEM-768 public key length (expected 1184 bytes).")

    rec_x_pk = c["X25519PublicKey"].from_public_bytes(rec_x_raw)
    eph_x_sk = c["X25519PrivateKey"].generate()
    eph_x_raw = eph_x_sk.public_key().public_bytes(
        encoding=c["serialization"].Encoding.Raw,
        format=c["serialization"].PublicFormat.Raw,
    )
    ss_x25519 = eph_x_sk.exchange(rec_x_pk)

    rec_ml_pk = c["MLKEM768PublicKey"].from_public_bytes(rec_ml_raw)
    ss_mlkem, kem_ct = rec_ml_pk.encapsulate()

    aead_key = _derive_hybrid_aead_key(ss_mlkem, ss_x25519, kem_ct, eph_x_raw, rec_x_raw)
    nonce = secrets.token_bytes(12)
    aad_str = str(aad or "")
    ct_and_tag = c["AESGCM"](aead_key).encrypt(nonce, plaintext, aad_str.encode("utf-8"))

    return {
        "version": 1,
        "alg": PQC_E2EE_ALG,
        "key_id": key_id,
        "ephemeral_x25519_pk": _b64e(eph_x_raw),
        "mlkem768_ct": _b64e(kem_ct),
        "nonce": _b64e(nonce),
        "aad": aad_str,
        "ciphertext": _b64e(ct_and_tag),
    }


def pqc_open_bytes(
    envelope: Dict[str, Any],
    x25519_priv: Any,
    mlkem768_priv: Any,
    recipient_x25519_pub_raw: Optional[bytes] = None,
    expected_aad: Optional[str] = None,
) -> bytes:
    """Giải mã phong bì hậu lượng tử `X25519 + ML-KEM-768 + HKDF-SHA256 + AES-256-GCM`."""
    c = _load_pqc_primitives()
    if not isinstance(envelope, dict):
        raise ValueError("Invalid PQC E2EE envelope: expected JSON object.")
    unexpected_keys = sorted(set(envelope.keys()) - PQC_E2EE_ALLOWED_KEYS)
    if unexpected_keys:
        raise ValueError(f"Unexpected top-level keys in PQC E2EE envelope: {unexpected_keys}")
    ver = envelope.get("version")
    if type(ver) is not int or ver != 1:
        raise ValueError(f"Unsupported PQC E2EE envelope version: {ver!r}")
    if envelope.get("alg") != PQC_E2EE_ALG:
        raise ValueError(f"Unsupported PQC E2EE envelope alg: {envelope.get('alg')!r}")

    eph_x_raw = _b64d(envelope.get("ephemeral_x25519_pk", ""))
    kem_ct = _b64d(envelope.get("mlkem768_ct", ""))
    nonce = _b64d(envelope.get("nonce", ""))
    ct_and_tag = _b64d(envelope.get("ciphertext", ""))
    aad_str = str(envelope.get("aad") or "")

    if expected_aad is not None and aad_str != expected_aad:
        raise ValueError("PQC envelope AAD mismatch.")
    if len(eph_x_raw) != 32 or len(kem_ct) != 1088 or len(nonce) != 12:
        raise ValueError("Invalid PQC E2EE envelope component lengths.")

    rec_x_raw = recipient_x25519_pub_raw or x25519_priv.public_key().public_bytes(
        encoding=c["serialization"].Encoding.Raw,
        format=c["serialization"].PublicFormat.Raw,
    )
    eph_x_pk = c["X25519PublicKey"].from_public_bytes(eph_x_raw)
    ss_x25519 = x25519_priv.exchange(eph_x_pk)
    ss_mlkem = mlkem768_priv.decapsulate(kem_ct)

    aead_key = _derive_hybrid_aead_key(ss_mlkem, ss_x25519, kem_ct, eph_x_raw, rec_x_raw)
    return c["AESGCM"](aead_key).decrypt(nonce, ct_and_tag, aad_str.encode("utf-8"))


def pqc_seal_json(
    data: Any,
    recipient_x25519_pub_b64: str,
    recipient_mlkem768_pub_b64: str,
    key_id: str = "",
    aad: str = "",
) -> Dict[str, Any]:
    raw = json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return pqc_seal_bytes(raw, recipient_x25519_pub_b64, recipient_mlkem768_pub_b64, key_id=key_id, aad=aad)


# =============================================================================
# High-Level Artifact & Proof-of-Inference (PoI) PQC Hybrid Helpers
# =============================================================================


def sha256_file_hex(file_path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(file_path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ky_artifact_pqc_hybrid(
    secret: str,
    artifact_id: str,
    sha256_hex: str,
    size_bytes: int,
    kind: str = "gguf",
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Ký bản kê toàn vẹn tệp mô hình/artifact (GGUF/ONNX/Wheel) bằng `pqc-hybrid-v4`."""
    payload: Dict[str, Any] = {
        "artifact_id": str(artifact_id),
        "kind": str(kind),
        "sha256": str(sha256_hex).strip().lower(),
        "size_bytes": int(size_bytes),
    }
    if extra:
        payload.update(extra)
    return sign_pqc_hybrid_envelope(secret, payload, envelope_type="artifact")


def xac_thuc_artifact_pqc_hybrid(
    envelope: Dict[str, Any],
    expected_ed25519_pub_hex: str,
    expected_mldsa65_pub_b64: str,
    expected_sha256_hex: Optional[str] = None,
) -> Tuple[bool, Any]:
    """Xác thực chữ ký hậu lượng tử của artifact và đối chiếu SHA-256 (nếu cung cấp)."""
    ok, payload = verify_pqc_hybrid_envelope(
        envelope,
        expected_ed25519_pub_hex=expected_ed25519_pub_hex,
        expected_mldsa65_pub_b64=expected_mldsa65_pub_b64,
        expected_envelope_type="artifact",
    )
    if not ok:
        return False, payload
    if expected_sha256_hex is not None:
        got_sha = str(payload.get("sha256") or "").strip().lower()
        exp_sha = str(expected_sha256_hex).strip().lower()
        if not hmac.compare_digest(got_sha, exp_sha):
            return False, f"Artifact SHA-256 mismatch: signed={got_sha}, actual={exp_sha}"
    return True, payload


def ky_poi_pqc_hybrid(
    secret: str,
    merkle_root: str,
    model_id: str,
    node_id: str,
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Ký chứng thực suy luận AI (Proof-of-Inference) hậu lượng tử `Ed25519 + ML-DSA-65`."""
    payload: Dict[str, Any] = {
        "merkle_root": str(merkle_root).strip().lower(),
        "model_id": str(model_id),
        "node_id": str(node_id),
    }
    if extra:
        payload.update(extra)
    return sign_pqc_hybrid_envelope(secret, payload, envelope_type="poi")


def xac_thuc_poi_pqc_hybrid(
    envelope: Dict[str, Any],
    expected_ed25519_pub_hex: str,
    expected_mldsa65_pub_b64: str,
) -> Tuple[bool, Any]:
    return verify_pqc_hybrid_envelope(
        envelope,
        expected_ed25519_pub_hex=expected_ed25519_pub_hex,
        expected_mldsa65_pub_b64=expected_mldsa65_pub_b64,
        expected_envelope_type="poi",
    )
