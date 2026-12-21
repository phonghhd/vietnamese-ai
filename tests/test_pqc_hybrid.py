"""Tests for NIST FIPS 203 (ML-KEM-768) & FIPS 204 (ML-DSA-65) Hybrid PQC layer in `vietnamese_ai.crypto.pqc`."""

from __future__ import annotations

import base64
import copy

import pytest

from vietnamese_ai.crypto import (
    HybridKemKeypair,
    KiemToanMatMa,
    compute_pqc_hybrid_public_keys,
    is_pqc_available,
    ky_artifact_pqc_hybrid,
    ky_poi_pqc_hybrid,
    pqc_seal_json,
    sign_pqc_hybrid_envelope,
    verify_pqc_hybrid_envelope,
    xac_thuc_artifact_pqc_hybrid,
    xac_thuc_poi_pqc_hybrid,
)

pytestmark = pytest.mark.skipif(not is_pqc_available(), reason="cryptography>=46 with OpenSSL 3.5+ not installed")


def test_pqc_hybrid_v4_sign_verify_and_strict_domain_separation():
    secret = "EVONET_PQC_TEST_SECRET_2026"
    pubs = compute_pqc_hybrid_public_keys(secret)
    assert len(pubs["ed25519_pub"]) == 64
    assert len(base64.b64decode(pubs["mldsa65_pub"])) == 1952

    payload = {
        "company_name": "Ngân hàng Thương mại Cổ phần Việt Nam",
        "license_id": "LIC-PQC-001",
        "tier": "Enterprise On-Premise",
        "max_users": 500,
    }
    env = sign_pqc_hybrid_envelope(secret, payload, envelope_type="license")
    assert env["version"] == 4
    assert env["scheme"] == "pqc-hybrid-v4"
    assert len(base64.b64decode(env["signature"]["mldsa65_sig"])) == 3309

    ok, parsed = verify_pqc_hybrid_envelope(env, pubs["ed25519_pub"], pubs["mldsa65_pub"], "license")
    assert ok is True
    assert parsed["license_id"] == "LIC-PQC-001"

    # Cross-domain replay (license -> crl / artifact / poi) must fail
    for wrong_domain in ("crl", "artifact", "poi"):
        ok_bad, _ = verify_pqc_hybrid_envelope(env, pubs["ed25519_pub"], pubs["mldsa65_pub"], wrong_domain)
        assert ok_bad is False

    # Tampering Ed25519 sig alone MUST fail (strict AND)
    tampered_ed = copy.deepcopy(env)
    sig_hex = tampered_ed["signature"]["ed25519_sig"]
    tampered_ed["signature"]["ed25519_sig"] = ("0" if sig_hex[0] != "0" else "1") + sig_hex[1:]
    assert verify_pqc_hybrid_envelope(tampered_ed, pubs["ed25519_pub"], pubs["mldsa65_pub"], "license")[0] is False

    # Tampering ML-DSA-65 sig alone MUST fail (strict AND)
    tampered_ml = copy.deepcopy(env)
    ml_raw = bytearray(base64.b64decode(tampered_ml["signature"]["mldsa65_sig"]))
    ml_raw[0] ^= 0xFF
    tampered_ml["signature"]["mldsa65_sig"] = base64.b64encode(bytes(ml_raw)).decode("ascii")
    assert verify_pqc_hybrid_envelope(tampered_ml, pubs["ed25519_pub"], pubs["mldsa65_pub"], "license")[0] is False


def test_pqc_hybrid_kem_x25519_mlkem768_e2ee_roundtrip_and_aad():
    server_kem = HybridKemKeypair.from_seed("evonet-studio-server-kem-seed")
    pub = server_kem.public_bundle()
    assert len(base64.b64decode(pub["x25519_pub_b64"])) == 32
    assert len(base64.b64decode(pub["mlkem768_pub_b64"])) == 1184

    secret_msg = {"prompt": "Tóm tắt hợp đồng bảo mật", "pii_masked": True}
    sealed = pqc_seal_json(
        secret_msg,
        pub["x25519_pub_b64"],
        pub["mlkem768_pub_b64"],
        key_id=pub["key_id"],
        aad="device:dev-001|/api/enterprise/feedback",
    )
    assert len(base64.b64decode(sealed["mlkem768_ct"])) == 1088
    assert server_kem.open_json(sealed, expected_aad="device:dev-001|/api/enterprise/feedback") == secret_msg

    # Wrong AAD fails authentication
    with pytest.raises(ValueError):
        server_kem.open_json(sealed, expected_aad="device:attacker")

    # Tampered ML-KEM ciphertext fails AEAD decryption
    tampered_ct = copy.deepcopy(sealed)
    ct_raw = bytearray(base64.b64decode(tampered_ct["mlkem768_ct"]))
    ct_raw[5] ^= 0x01
    tampered_ct["mlkem768_ct"] = base64.b64encode(bytes(ct_raw)).decode("ascii")
    with pytest.raises(Exception):
        server_kem.open_json(tampered_ct)


def test_pqc_artifact_poi_and_crypto_self_audit():
    secret = "EVONET_ARTIFACT_SECRET"
    pubs = compute_pqc_hybrid_public_keys(secret)

    art = ky_artifact_pqc_hybrid(secret, "qwen2.5-7b-vi-q4.gguf", "a" * 64, 4_200_000_000, kind="gguf")
    assert xac_thuc_artifact_pqc_hybrid(art, pubs["ed25519_pub"], pubs["mldsa65_pub"], expected_sha256_hex="a" * 64)[0]
    assert not xac_thuc_artifact_pqc_hybrid(art, pubs["ed25519_pub"], pubs["mldsa65_pub"], expected_sha256_hex="b" * 64)[0]

    poi = ky_poi_pqc_hybrid(secret, "c" * 64, "vietnamese-ai-31.3", "node-vn-01")
    assert xac_thuc_poi_pqc_hybrid(poi, pubs["ed25519_pub"], pubs["mldsa65_pub"])[0]

    report = KiemToanMatMa.chay_kiem_toan_tu_dong()
    assert report["tong_quan_dat"] is True
    assert any(item["hang_muc"] == "pqc_hybrid_fips203_fips204" and item["dat"] for item in report["ket_qua_chi_tiet"])
