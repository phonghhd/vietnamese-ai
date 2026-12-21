"""Hệ thống gắn nhãn trạng thái tính năng, ranh giới Core/Extensions và phụ thuộc công cụ ngoài."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, TypeVar

T = TypeVar("T")


class TrangThaiTinhNang:
    """Các mức trưởng thành và phân loại tính năng chuẩn hóa trong Vietnamese AI Framework."""

    CORE = "core"
    EXTENSION = "extension"
    STABLE = "stable"
    EXPERIMENTAL = "experimental"
    SIMULATED = "simulated"
    EXTERNAL_DEPENDENCY = "external_dependency"


BAN_DO_MODULAR: Dict[str, Dict[str, Any]] = {
    "core": {
        "mo_ta": "Lõi tối thiểu chỉ phụ thuộc NumPy và thư viện chuẩn Python",
        "extra": "core",
        "modules": [
            "vietnamese_ai.core",
            "vietnamese_ai.core.edge",
            "vietnamese_ai.core.preprocessing",
            "vietnamese_ai.utils",
            "vietnamese_ai.preprocessing.numerical",
            "vietnamese_ai.preprocessing.feature_engineering",
            "vietnamese_ai.edge.native_inference",
            "vietnamese_ai.edge.native_build",
            "vietnamese_ai.edge.c_bridge",
        ],
    },
    "extensions": {
        "vision_onnx": {
            "module_goc": "vietnamese_ai.vision.detectors",
            "namespace": "vietnamese_ai.vision.detectors",
            "extra": "vision-onnx",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "mo_ta": "Phát hiện khuôn mặt (YuNet/SCRFD ONNX + MTCNN kế thừa), vật thể/bố cục YOLO11/DocLayout-YOLO ONNX & Che PII Hình Ảnh (NĐ 13).",
            "cong_cu_ngoai": ["onnxruntime>=1.16.0 (cho suy luận YuNet/SCRFD/YOLO ONNX sản xuất; có dự phòng Skin-BFS / Layout-BFS thuần NumPy)"],
        },
        "vision": {
            "module_goc": "vietnamese_ai.vision",
            "namespace": "vietnamese_ai.extensions.vision",
            "extra": "vision",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "cong_cu_ngoai": ["tesseract-ocr (tùy chọn cho OCR thực tế)"],
        },
        "timeseries": {
            "module_goc": "vietnamese_ai.timeseries",
            "namespace": "vietnamese_ai.extensions.timeseries",
            "extra": "ml",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "cong_cu_ngoai": [],
        },
        "federated": {
            "module_goc": "vietnamese_ai.federated",
            "namespace": "vietnamese_ai.extensions.federated",
            "extra": "ml",
            "trang_thai": TrangThaiTinhNang.EXPERIMENTAL,
            "cong_cu_ngoai": [],
        },
        "fine_tuning": {
            "module_goc": "vietnamese_ai.fine_tuning",
            "namespace": "vietnamese_ai.extensions.fine_tuning",
            "extra": "dl",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "cong_cu_ngoai": ["CUDA GPU (khuyến nghị cho PyTorch/Unsloth)"],
        },
        "transformer": {
            "module_goc": "vietnamese_ai.transformer",
            "namespace": "vietnamese_ai.extensions.transformer",
            "extra": "dl",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "cong_cu_ngoai": [],
        },
        "llm": {
            "module_goc": "vietnamese_ai.llm",
            "namespace": "vietnamese_ai.extensions.llm",
            "extra": "llm",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "cong_cu_ngoai": ["Ollama / vLLM / llama.cpp (tùy chọn khi chạy local LLM)"],
        },
        "nlp": {
            "module_goc": "vietnamese_ai.nlp",
            "namespace": "vietnamese_ai.extensions.nlp",
            "extra": "vietnamese-nlp",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "cong_cu_ngoai": ["underthesea (tùy chọn), Rust toolchain (tùy chọn build rust_core)"],
        },
        "mobile": {
            "module_goc": "vietnamese_ai.mobile",
            "namespace": "vietnamese_ai.extensions.mobile",
            "extra": "mobile",
            "trang_thai": TrangThaiTinhNang.EXPERIMENTAL,
            "cong_cu_ngoai": [
                "Android SDK/NDK + TensorFlow/LiteRT (cho .tflite native)",
                "Xcode + coremltools trên macOS (cho .mlmodel native)",
                "PyTorch ExecuTorch toolchain (cho .pte native)",
                "Flutter SDK / React Native CLI (cho ứng dụng di động)",
            ],
        },
        "web3": {
            "module_goc": "vietnamese_ai.edge",
            "namespace": "vietnamese_ai.extensions.web3",
            "extra": "web3",
            "trang_thai": TrangThaiTinhNang.SIMULATED,
            "cong_cu_ngoai": [],
        },
        "robotics": {
            "module_goc": "vietnamese_ai.agents.spatial_tools",
            "namespace": "vietnamese_ai.extensions.robotics",
            "extra": "robotics",
            "trang_thai": TrangThaiTinhNang.EXPERIMENTAL,
            "cong_cu_ngoai": ["ROS2 / Driver phần cứng LiDAR & Robot (khi kết nối phần cứng thật)"],
        },
        "extreme": {
            "module_goc": "vietnamese_ai.extreme",
            "namespace": "vietnamese_ai.extensions.extreme",
            "extra": "core",
            "trang_thai": TrangThaiTinhNang.EXTERNAL_DEPENDENCY,
            "cong_cu_ngoai": ["g++ (GCC/Clang C++ compiler có hỗ trợ OpenMP)"],
        },
        "classic_ml": {
            "module_goc": "vietnamese_ai.models",
            "namespace": "vietnamese_ai.classic_ml",
            "extra": "classic-ml",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "cong_cu_ngoai": ["scikit-learn (khuyến nghị cho sản xuất; có fallback NumPy nhẹ)"],
        },
        "legal_rag": {
            "module_goc": "vietnamese_ai.rag.legal",
            "namespace": "vietnamese_ai.legal.rag",
            "extra": "legal-rag",
            "trang_thai": TrangThaiTinhNang.STABLE,
            "cong_cu_ngoai": ["pypdf (đọc PDF), tesseract-ocr (tùy chọn cho OCR ảnh scan)"],
        },
        "crypto_zkml": {
            "module_goc": "vietnamese_ai.crypto",
            "namespace": "vietnamese_ai.zkml",
            "extra": "core",
            "trang_thai": TrangThaiTinhNang.EXPERIMENTAL,
            "mo_ta": (
                "Cam kết Proof-of-Inference dựa trên Schnorr RFC 5114 + Merkle Tree RFC 6962 "
                "(KHÔNG phải hệ chứng minh mạch số học ZK-SNARK/STARK như Groth16/Plonk)."
            ),
            "cong_cu_ngoai": ["Khuyến nghị kiểm toán mật mã độc lập trước khi triển khai trọng yếu"],
        },
        "distributed": {
            "module_goc": "vietnamese_ai.distributed",
            "namespace": "vietnamese_ai.distributed",
            "extra": "dl",
            "trang_thai": TrangThaiTinhNang.EXPERIMENTAL,
            "mo_ta": "Nguyên mẫu nghiên cứu Ring Attention / FSDP / Zero-Offload bằng Python/NumPy; production dùng PyTorch Distributed/NCCL.",
            "cong_cu_ngoai": ["PyTorch Distributed + NCCL / InfiniBand (cho huấn luyện phân tán thực tế)"],
        },
        "salm": {
            "module_goc": "vietnamese_ai.salm",
            "namespace": "vietnamese_ai.salm",
            "extra": "dl",
            "trang_thai": TrangThaiTinhNang.EXPERIMENTAL,
            "mo_ta": "Nguyên mẫu nghiên cứu State-Augmented / Self-Adapting LM; chưa sẵn sàng production.",
            "cong_cu_ngoai": [],
        },
        "paged_attention": {
            "module_goc": "vietnamese_ai.serving.paged_attention",
            "namespace": "vietnamese_ai.serving.paged_attention",
            "extra": "llm",
            "trang_thai": TrangThaiTinhNang.SIMULATED,
            "mo_ta": "Mô phỏng phân trang KV-cache phục vụ học thuật/benchmark; production dùng vLLM hoặc llama.cpp server.",
            "cong_cu_ngoai": ["vLLM / llama.cpp (cho phục vụ LLM sản xuất)"],
        },
        "ssm": {
            "module_goc": "vietnamese_ai.ssm",
            "namespace": "vietnamese_ai.ssm",
            "extra": "dl",
            "trang_thai": TrangThaiTinhNang.EXPERIMENTAL,
            "mo_ta": "Nguyên mẫu State Space Model (Mamba-style) trên NumPy cho thử nghiệm thuật toán.",
            "cong_cu_ngoai": [],
        },
        "deep_research": {
            "module_goc": "vietnamese_ai.agents.deep_research",
            "namespace": "vietnamese_ai.agents.deep_research",
            "extra": "llm",
            "trang_thai": TrangThaiTinhNang.EXPERIMENTAL,
            "mo_ta": "Tác nhân nghiên cứu đa bước thử nghiệm; chất lượng phụ thuộc mô hình nền và nguồn web ngoài.",
            "cong_cu_ngoai": ["Kết nối mạng/API tìm kiếm hoặc kho tài liệu nội bộ"],
        },
        "cskh": {
            "module_goc": "vietnamese_ai.solutions.cskh",
            "namespace": "vietnamese_ai.solutions.cskh",
            "extra": "llm",
            "trang_thai": TrangThaiTinhNang.EXPERIMENTAL,
            "mo_ta": "Mẫu giải pháp CSKH tham khảo (starter template); cần tích hợp CRM/ticketing thật cho production.",
            "cong_cu_ngoai": ["CRM / Webhook hệ thống doanh nghiệp"],
        },
        "sdks": {
            "module_goc": "vietnamese_ai.sdks",
            "namespace": "vietnamese_ai.sdks",
            "extra": "core",
            "trang_thai": TrangThaiTinhNang.EXPERIMENTAL,
            "mo_ta": "Bộ sinh mã client SDK đa ngôn ngữ dạng mẫu; cần kiểm thử hợp đồng API riêng theo phiên bản.",
            "cong_cu_ngoai": [],
        },
        "evonet_os": {
            "module_goc": "vietnamese_ai.evonet_os",
            "namespace": "vietnamese_ai.evonet_os",
            "extra": "core",
            "trang_thai": TrangThaiTinhNang.SIMULATED,
            "mo_ta": "Nguyên mẫu lớp điều phối tác nhân AI ở không gian người dùng Python (KHÔNG phải nhân hệ điều hành/OS kernel).",
            "cong_cu_ngoai": [],
        },
    },
}

_SO_DANG_KY_TINH_NANG: Dict[str, Dict[str, Any]] = {}


def gan_nhan_tinh_nang(
    trang_thai: str,
    mo_ta: str = "",
    phu_thuoc_ngoai: Optional[List[str]] = None,
    nhom_extra: Optional[str] = None,
    la_mo_phong: bool = False,
) -> Callable[[T], T]:
    """Gắn metadata minh bạch về trạng thái trưởng thành, chế độ mô phỏng và công cụ ngoài."""

    def _decorator(doi_tuong: T) -> T:
        ten_day_du = (
            f"{getattr(doi_tuong, '__module__', '')}.{getattr(doi_tuong, '__qualname__', str(doi_tuong))}"
        ).lstrip(".")
        thong_tin: Dict[str, Any] = {
            "ten": ten_day_du,
            "trang_thai": trang_thai,
            "mo_ta": mo_ta,
            "phu_thuoc_ngoai": list(phu_thuoc_ngoai or []),
            "nhom_extra": nhom_extra,
            "la_mo_phong": bool(la_mo_phong or trang_thai == TrangThaiTinhNang.SIMULATED),
        }
        setattr(doi_tuong, "__trang_thai_tinh_nang__", thong_tin)
        _SO_DANG_KY_TINH_NANG[ten_day_du] = thong_tin
        return doi_tuong

    return _decorator


def lay_thong_tin_tinh_nang(doi_tuong: Any) -> Optional[Dict[str, Any]]:
    """Trả về thông tin nhãn trạng thái của một class, phương thức hoặc instance."""
    thong_tin = getattr(doi_tuong, "__trang_thai_tinh_nang__", None)
    if thong_tin is None and not isinstance(doi_tuong, type):
        thong_tin = getattr(type(doi_tuong), "__trang_thai_tinh_nang__", None)
    return dict(thong_tin) if isinstance(thong_tin, dict) else None


def liet_ke_tinh_nang(trang_thai: Optional[str] = None) -> List[Dict[str, Any]]:
    """Liệt kê tất cả tính năng đã gắn nhãn trong phiên runtime hiện tại."""
    ket_qua = list(_SO_DANG_KY_TINH_NANG.values())
    if trang_thai is not None:
        ket_qua = [item for item in ket_qua if item.get("trang_thai") == trang_thai]
    return [dict(item) for item in ket_qua]


def bao_cao_ranh_gioi_he_thong() -> Dict[str, Any]:
    """
    Xuất bản đồ minh bạch phân tách rõ 3 tầng trưởng thành của Vietnamese AI Framework
    (phục vụ doanh nghiệp triển khai thực tế và thẩm định khoa học JOSS/SoftwareX):
    1. `core_production`: Lõi sản xuất 100% thực thi thật, zero-dependency (NumPy + stdlib).
    2. `optional_extensions`: Phần mở rộng sản xuất kích hoạt khi cài đúng nhóm extra `pip install 'vietnamese-ai[...]'`.
    3. `experimental_or_simulated`: Phân hệ thử nghiệm, cần công cụ ngoài chuyên sâu hoặc đang ở chế độ mô phỏng.
    """
    core_production = [
        {"ten": "Micro-Core & Lazy Loader PEP 562", "module": "vietnamese_ai.core / vietnamese_ai.utils"},
        {
            "ten": "Kho Tri Thức Bền Vững `.vaidb` (SQLite WAL + FTS5 + Vector + AES-256-GCM + Row-Level Tenant Isolation)",
            "module": "vietnamese_ai.rag.vaidb_store",
        },
        {"ten": "RAG Pháp Lý 100 Điều Khoản, Hiệu Lực, Đồ Thị Luật & Rà Soát Hợp Đồng `.docx`", "module": "vietnamese_ai.rag.legal"},
        {"ten": "Ngữ Nghĩa Đồng Nghĩa Tiếng Việt & ONNX CPU Embedder/Reranker", "module": "vietnamese_ai.rag.onnx_semantic"},
        {"ten": "Zero-GPU Edge GGUF Hub (`vai pull`) & 3-Tầng Runtime", "module": "vietnamese_ai.edge.model_hub / native_inference"},
        {"ten": "Remote GPU Burst Flywheel (Modal / SSH / Local) + Eval Gate", "module": "vietnamese_ai.fine_tuning.remote_gpu / eval_gate"},
        {"ten": "Tường Lửa AI, Ẩn PII, Phòng Thủ Dữ Liệu & Khử Độc Ảnh CDR", "module": "vietnamese_ai.security"},
        {
            "ten": "Thị Giác Máy Tính Cạnh Thuần NumPy (BFS/DFS, Bố Cục Tài Liệu, CNN Giải Tích & Multimodal .vaidb)",
            "module": "vietnamese_ai.vision.image_ops / cnn / vietnamese_ai.rag.multimodal.vaidb_multimodal",
        },
        {"ten": "Mật Mã Hậu Lượng Tử Lai FIPS 203/204 (`ML-KEM-768` + `ML-DSA-65`)", "module": "vietnamese_ai.crypto.pqc"},
        {"ten": "MCP Server Chuẩn `stdio` & `HTTP/SSE` Cho IDE", "module": "vietnamese_ai.agents.mcp_transport"},
        {"ten": "Bộ Kết Nối Kênh Zalo OA & Telegram Bot", "module": "vietnamese_ai.connectors"},
        {"ten": "Web Studio Dashboard & Chat Đa Phiên Workspace SQLite + RBAC", "module": "vietnamese_ai.ui"},
    ]

    optional_extensions: List[Dict[str, Any]] = []
    experimental_or_simulated: List[Dict[str, Any]] = []
    for ten_nhom, info in BAN_DO_MODULAR["extensions"].items():
        tt = str(info["trang_thai"])
        muc = {
            "nhom": ten_nhom,
            "module": info["module_goc"],
            "namespace": info.get("namespace", info["module_goc"]),
            "extra": info["extra"],
            "trang_thai": tt,
            "mo_ta": str(info.get("mo_ta") or ""),
            "cong_cu_ngoai": list(info.get("cong_cu_ngoai") or []),
        }
        if tt in (TrangThaiTinhNang.EXPERIMENTAL, TrangThaiTinhNang.SIMULATED, TrangThaiTinhNang.EXTERNAL_DEPENDENCY):
            experimental_or_simulated.append(muc)
        else:
            optional_extensions.append(muc)

    return {
        "tong_quan": {
            "so_phan_he_core_production": len(core_production),
            "so_phan_he_optional_extensions": len(optional_extensions),
            "so_phan_he_experimental_simulated": len(experimental_or_simulated),
        },
        "core_production": core_production,
        "optional_extensions": optional_extensions,
        "experimental_or_simulated": experimental_or_simulated,
    }


def _match_module_prefix(target: str, candidate: str) -> bool:
    t = target.strip()
    c = candidate.strip()
    return t == c or t.startswith(f"{c}.")


def kiem_tra_san_sang_production(module_name: str) -> Dict[str, Any]:
    """Kiểm tra minh bạch xem một module `vietnamese_ai.*` thuộc tầng Production Core, Extension hay Experimental/Simulated."""
    clean = str(module_name or "").strip()
    if not clean:
        return {
            "module": "",
            "san_sang_production": False,
            "tang": "unknown",
            "trang_thai": "unknown",
            "mo_ta": "",
            "canh_bao": "Tên module rỗng.",
            "cong_cu_ngoai": [],
        }

    # Check explicit experimental/simulated/external-dependency classifications FIRST so specific
    # submodules (e.g. vietnamese_ai.serving.paged_attention, vietnamese_ai.zkml, vietnamese_ai.distributed)
    # are never misreported as production-ready.
    # Exception: vietnamese_ai.crypto.pqc is production-ready even though vietnamese_ai.zkml is experimental.
    if _match_module_prefix(clean, "vietnamese_ai.crypto.pqc"):
        return {
            "module": clean,
            "san_sang_production": True,
            "tang": "core_production",
            "trang_thai": TrangThaiTinhNang.STABLE,
            "mo_ta": "Mật mã hậu lượng tử lai NIST FIPS 203 (ML-KEM-768) + FIPS 204 (ML-DSA-65) + Ed25519/X25519.",
            "canh_bao": "",
            "cong_cu_ngoai": ["cryptography>=46 / OpenSSL 3.5+"],
        }

    report = bao_cao_ranh_gioi_he_thong()
    for item in report["experimental_or_simulated"]:
        prefixes = [str(item.get("module") or ""), str(item.get("namespace") or "")]
        if any(p and _match_module_prefix(clean, p) for p in prefixes):
            tt = str(item["trang_thai"])
            return {
                "module": clean,
                "nhom": item["nhom"],
                "san_sang_production": False,
                "tang": "experimental_or_simulated",
                "trang_thai": tt,
                "mo_ta": str(item.get("mo_ta") or ""),
                "canh_bao": (
                    f"Module '{clean}' thuộc nhóm '{item['nhom']}' đang ở trạng thái '{tt}' — "
                    "KHÔNG khuyến nghị dùng trực tiếp làm lõi production."
                ),
                "cong_cu_ngoai": list(item.get("cong_cu_ngoai") or []),
            }

    for item in report["core_production"]:
        raw_mod = str(item.get("module") or "")
        parts = [p.strip() for p in raw_mod.split("/") if p.strip()]
        # Resolve shorthand second parts like "vietnamese_ai.edge.model_hub / native_inference"
        expanded: List[str] = []
        base_pkg = ""
        for p in parts:
            if "." in p:
                expanded.append(p)
                base_pkg = p.rsplit(".", 1)[0]
            elif base_pkg:
                expanded.append(f"{base_pkg}.{p}")
        if any(_match_module_prefix(clean, p) for p in expanded):
            return {
                "module": clean,
                "san_sang_production": True,
                "tang": "core_production",
                "trang_thai": TrangThaiTinhNang.STABLE,
                "mo_ta": str(item.get("ten") or ""),
                "canh_bao": "",
                "cong_cu_ngoai": [],
            }

    for core_mod in BAN_DO_MODULAR["core"]["modules"]:
        if _match_module_prefix(clean, str(core_mod)):
            return {
                "module": clean,
                "san_sang_production": True,
                "tang": "core_production",
                "trang_thai": TrangThaiTinhNang.CORE,
                "mo_ta": str(BAN_DO_MODULAR["core"]["mo_ta"]),
                "canh_bao": "",
                "cong_cu_ngoai": [],
            }

    for item in report["optional_extensions"]:
        prefixes = [str(item.get("module") or ""), str(item.get("namespace") or "")]
        if any(p and _match_module_prefix(clean, p) for p in prefixes):
            return {
                "module": clean,
                "nhom": item["nhom"],
                "san_sang_production": True,
                "tang": "optional_extension",
                "trang_thai": str(item["trang_thai"]),
                "mo_ta": str(item.get("mo_ta") or ""),
                "canh_bao": "",
                "cong_cu_ngoai": list(item.get("cong_cu_ngoai") or []),
            }

    return {
        "module": clean,
        "san_sang_production": False,
        "tang": "unknown",
        "trang_thai": "unknown",
        "mo_ta": "",
        "canh_bao": f"Module '{clean}' chưa được phân loại trong bản đồ trưởng thành; cần thẩm định trước khi đưa lên production.",
        "cong_cu_ngoai": [],
    }


__all__ = [
    "TrangThaiTinhNang",
    "BAN_DO_MODULAR",
    "gan_nhan_tinh_nang",
    "lay_thong_tin_tinh_nang",
    "liet_ke_tinh_nang",
    "bao_cao_ranh_gioi_he_thong",
    "kiem_tra_san_sang_production",
]
