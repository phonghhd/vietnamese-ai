"""Gói Xác Thực Suy Luận Phi Tương Tác (`vietnamese_ai.zkml`).

LƯU Ý MINH BẠCH KỸ THUẬT:
Gói này cung cấp cơ chế cam kết và xác thực tính toàn vẹn suy luận (Proof of Inference — PoI)
dựa trên chữ ký/chứng minh nhận biết khóa Schnorr RFC 5114 và cây Merkle RFC 6962 tái xuất từ
`vietnamese_ai.crypto` & `vietnamese_ai.security.verifiable_inference`.
Đây KHÔNG phải là hệ thống chứng minh không tiết lộ thông tin dạng mạch số học (ZK-SNARK/ZK-STARK
như Groth16, Plonk hay Halo2) để chứng minh toàn bộ phép nhân ma trận mạng nơ-ron.
"""

from __future__ import annotations

import importlib
from typing import Any, Dict, List, Tuple

THONG_TIN_MINH_BACH: Dict[str, Any] = {
    "ten_goi": "vietnamese_ai.zkml",
    "co_che_mat_ma": "Schnorr RFC 5114 Non-Interactive Proof-of-Knowledge + Merkle Tree RFC 6962 (Proof-of-Inference Commitment)",
    "la_zk_snark_stark": False,
    "trang_thai": "experimental",
    "pham_vi_bao_ve": (
        "Xác thực nguồn gốc và tính toàn vẹn đầu vào/đầu ra/checkpoint suy luận qua cam kết mật mã; "
        "không chứng minh phép tính ma trận bên trong mạng nơ-ron theo chuẩn ZK-SNARK/STARK."
    ),
}

_EXPORTS: Dict[str, Tuple[str, str]] = {
    "CayMerkleSuyLuan": ("vietnamese_ai.security.verifiable_inference", "CayMerkleSuyLuan"),
    "InferenceMerkleTree": ("vietnamese_ai.security.verifiable_inference", "InferenceMerkleTree"),
    "XacThucSuyLuanMaoHiem": ("vietnamese_ai.security.verifiable_inference", "XacThucSuyLuanMaoHiem"),
    "VerifiableInference": ("vietnamese_ai.security.verifiable_inference", "VerifiableInference"),
    "THONG_SO_NHOM_SCHNORR": ("vietnamese_ai.security.verifiable_inference", "THONG_SO_NHOM_SCHNORR"),
    "KiemToanMatMa": ("vietnamese_ai.crypto.audit", "KiemToanMatMa"),
    "CryptoAudit": ("vietnamese_ai.crypto.audit", "CryptoAudit"),
}

__all__: List[str] = ["THONG_TIN_MINH_BACH", *list(_EXPORTS.keys())]


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_path, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_path)
        return getattr(module, attr_name)
    raise AttributeError(f"Module 'vietnamese_ai.zkml' không có thuộc tính '{name}'")


def __dir__() -> List[str]:
    return sorted(list(globals().keys()) + __all__)
