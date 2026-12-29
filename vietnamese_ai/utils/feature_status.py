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
            "module_goc": "vietnamese_ai.edge.p2p_network",
            "namespace": "vietnamese_ai.extensions.web3",
            "extra": "web3",
            "trang_thai": TrangThaiTinhNang.SIMULATED,
            "mo_ta": "Mạng P2P/Tokenomics & namespace Web3 mô phỏng; tách sang vietnamese-ai-labs ở v32.0.",
            "cong_cu_ngoai": [],
        },
        "edge_simulated_nodes": {
            "module_goc": "vietnamese_ai.edge.wasm_node / vietnamese_ai.edge.webxr_node / vietnamese_ai.edge.tee_zkp_node",
            "namespace": "vietnamese_ai.extensions.web3",
            "extra": "web3",
            "trang_thai": TrangThaiTinhNang.SIMULATED,
            "mo_ta": "Các nguyên mẫu nút Edge mô phỏng (WASM/WebXR/TEE-ZKP); lên lịch lưu trữ/tách sang vietnamese-ai-labs ở v32.0.",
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
        "audio": {
            "module_goc": "vietnamese_ai.audio",
            "namespace": "vietnamese_ai.audio",
            "extra": "audio",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "mo_ta": "Xử lý tiếng nói tiếng Việt (ASR Faster-Whisper, TTS 6 thanh điệu, VAD & WebRTC Voice Bridge).",
            "cong_cu_ngoai": ["faster-whisper / edge-tts (tùy chọn cho ASR/TTS thần kinh)"],
        },
        "automl": {
            "module_goc": "vietnamese_ai.automl",
            "namespace": "vietnamese_ai.automl",
            "extra": "ml",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "mo_ta": "Tự động chọn mô hình, tối ưu siêu tham số và tìm kiếm kiến trúc nhẹ (AutoML/NAS).",
            "cong_cu_ngoai": ["scikit-learn (khuyến nghị)"],
        },
        "export": {
            "module_goc": "vietnamese_ai.export",
            "namespace": "vietnamese_ai.export",
            "extra": "export",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "mo_ta": "Xuất mô hình sang định dạng ONNX và GGUF cho triển khai Edge/CPU.",
            "cong_cu_ngoai": ["onnxruntime / skl2onnx / gguf (tùy chọn)"],
        },
        "embeddings": {
            "module_goc": "vietnamese_ai.embeddings",
            "namespace": "vietnamese_ai.embeddings",
            "extra": "nlp",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "mo_ta": "Nhúng từ vựng tiếng Việt cổ điển (Word2Vec, FastText).",
            "cong_cu_ngoai": [],
        },
        "interpretability": {
            "module_goc": "vietnamese_ai.interpretability",
            "namespace": "vietnamese_ai.interpretability",
            "extra": "ml",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "mo_ta": "Giải thích tầm quan trọng đặc trưng và quyết định mô hình học máy.",
            "cong_cu_ngoai": [],
        },
        "visualization": {
            "module_goc": "vietnamese_ai.visualization",
            "namespace": "vietnamese_ai.visualization",
            "extra": "viz",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "mo_ta": "Trực quan hóa dữ liệu, ma trận nhầm lẫn và đường cong huấn luyện.",
            "cong_cu_ngoai": ["matplotlib>=3.4.0"],
        },
        "experiment_tracking": {
            "module_goc": "vietnamese_ai.experiment_tracking",
            "namespace": "vietnamese_ai.experiment_tracking",
            "extra": "tracking",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "mo_ta": "Theo dõi thí nghiệm, chỉ số huấn luyện và tích hợp MLflow tùy chọn.",
            "cong_cu_ngoai": ["mlflow>=2.8.0 (tùy chọn)"],
        },
        "compression": {
            "module_goc": "vietnamese_ai.compression",
            "namespace": "vietnamese_ai.compression",
            "extra": "ml",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "mo_ta": "Cắt tỉa (pruning), chưng cất (distillation) và tối ưu nén mô hình trên CPU.",
            "cong_cu_ngoai": [],
        },
        "extensions_router": {
            "module_goc": "vietnamese_ai.extensions",
            "namespace": "vietnamese_ai.extensions",
            "extra": "core",
            "trang_thai": TrangThaiTinhNang.EXTENSION,
            "mo_ta": "Bộ định tuyến không gian tên lazy-load cho các nhóm mở rộng tùy chọn.",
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
        {"ten": "Kho Tri Thức & Hệ Thống Truy Hồi RAG (`.vaidb`, Vector Store, Hybrid Search)", "module": "vietnamese_ai.rag / vietnamese_ai.legal"},
        {"ten": "RAG Pháp Lý 100 Điều Khoản, Hiệu Lực, Đồ Thị Luật & Rà Soát Hợp Đồng `.docx`", "module": "vietnamese_ai.rag.legal"},
        {"ten": "Ngữ Nghĩa Đồng Nghĩa Tiếng Việt & ONNX CPU Embedder/Reranker", "module": "vietnamese_ai.rag.onnx_semantic"},
        {"ten": "Zero-GPU Edge GGUF Hub (`vai pull`) & 3-Tầng Runtime", "module": "vietnamese_ai.edge / vietnamese_ai.edge.model_hub / vietnamese_ai.edge.native_inference"},
        {"ten": "Remote GPU Burst Flywheel (Modal / SSH / Local) + Eval Gate", "module": "vietnamese_ai.fine_tuning.remote_gpu / vietnamese_ai.fine_tuning.eval_gate"},
        {"ten": "Tường Lửa AI, Ẩn PII, Phòng Thủ Anti-Agent (Indirect Injection & MCP Guard) & Khử Độc Ảnh CDR", "module": "vietnamese_ai.security"},
        {
            "ten": "Thị Giác Máy Tính Cạnh Thuần NumPy (BFS/DFS, Bố Cục Tài Liệu, CNN Giải Tích & Multimodal .vaidb)",
            "module": "vietnamese_ai.vision.image_ops / vietnamese_ai.vision.cnn / vietnamese_ai.rag.multimodal.vaidb_multimodal",
        },
        {"ten": "Mật Mã Hậu Lượng Tử Lai FIPS 203/204 (`ML-KEM-768` + `ML-DSA-65`)", "module": "vietnamese_ai.crypto.pqc"},
        {"ten": "MCP Server Chuẩn `stdio` & `HTTP/SSE` & Tác Nhân Công Cụ Sản Xuất", "module": "vietnamese_ai.agents"},
        {"ten": "Giao Diện Dòng Lệnh CLI (`vai`), REST/FastAPI Server, Serving & Sandbox An Toàn", "module": "vietnamese_ai.cli / vietnamese_ai.api / vietnamese_ai.sandbox / vietnamese_ai.serving"},
        {"ten": "Bộ Kết Nối Kênh Zalo OA & Telegram Bot", "module": "vietnamese_ai.connectors"},
        {"ten": "Web Studio Dashboard & Chat Đa Phiên Workspace SQLite + RBAC", "module": "vietnamese_ai.ui"},
        {"ten": "Tiền Xử Lý Dữ Liệu, Prompt Guardrails & Gia Cố Vận Hành (Circuit Breaker / Health / Metrics)", "module": "vietnamese_ai.preprocessing / vietnamese_ai.prompts / vietnamese_ai.production"},
        {"ten": "Hệ Sinh Thái V-Plugin 2.0 (AST Sandbox), Domain Plugins & Giải Pháp 1-Click Pháp Lý/Trích Xuất", "module": "vietnamese_ai.plugin / vietnamese_ai.plugins / vietnamese_ai.solutions"},
        {"ten": "Đo Kiểm Khoa Học Tái Lập, DAG Workflow, Giám Sát Phần Cứng & Model Registry", "module": "vietnamese_ai.benchmark / vietnamese_ai.workflow / vietnamese_ai.monitor / vietnamese_ai.registry"},
        {"ten": "Nền Tảng Doanh Nghiệp (RBAC/Audit), DataLake/DVC, Realtime, Cluster Orchestrator, Desktop Portable & Studio Builder", "module": "vietnamese_ai.enterprise / vietnamese_ai.datalake / vietnamese_ai.realtime / vietnamese_ai.orchestrator / vietnamese_ai.portable / vietnamese_ai.studio"},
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


def _expand_module_list(raw_spec: str) -> List[str]:
    """Tách chuỗi module phân cách bằng '/' và tự mở rộng tên ngắn theo prefix trước đó."""
    parts = [p.strip() for p in str(raw_spec or "").split("/") if p.strip()]
    expanded: List[str] = []
    base_pkg = ""
    for p in parts:
        if "." in p:
            expanded.append(p)
            base_pkg = p.rsplit(".", 1)[0]
        elif base_pkg:
            expanded.append(f"{base_pkg}.{p}")
    return expanded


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
        prefixes = _expand_module_list(str(item.get("module") or "")) + _expand_module_list(
            str(item.get("namespace") or "")
        )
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
        expanded = _expand_module_list(str(item.get("module") or ""))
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
        prefixes = _expand_module_list(str(item.get("module") or "")) + _expand_module_list(
            str(item.get("namespace") or "")
        )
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


DANH_MUC_LOI_THOI_V32: List[Dict[str, str]] = [
    {
        "module": "vietnamese_ai.federated",
        "path_rel": "federated",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "extract_to_vietnamese_ai_labs",
        "thay_the": "vietnamese-ai-labs (hoặc PyTorch Distributed / Flower / Ray Train cho học liên kết thực tế)",
        "ly_do": "Nguyên mẫu mô phỏng vòng đồng bộ trên 1 tiến trình Python, không thuộc lõi sản xuất.",
    },
    {
        "module": "vietnamese_ai.salm",
        "path_rel": "salm",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "extract_to_vietnamese_ai_labs",
        "thay_the": "vietnamese_ai.agents.refinement & vietnamese_ai.fine_tuning (DPO/GRPO/ViAlign-SafeLoop)",
        "ly_do": "Nguyên mẫu nghiên cứu State-Augmented LM; tách sang vietnamese-ai-labs (SelfRefine/SelfConsistency đã chuyển vào vietnamese_ai.agents.refinement).",
    },
    {
        "module": "vietnamese_ai.distributed",
        "path_rel": "distributed",
        "deprecated_since": "31.3.0",
        "removal_target": "32.0.0",
        "hanh_dong": "extract_to_vietnamese_ai_labs",
        "thay_the": "vietnamese_ai.fine_tuning.remote_gpu (hoặc PyTorch Distributed / NCCL)",
        "ly_do": "Nguyên mẫu Ring Attention / FSDP / Zero-Offload thuần NumPy phục vụ nghiên cứu, tách sang vietnamese-ai-labs.",
    },
    {
        "module": "vietnamese_ai.ssm",
        "path_rel": "ssm",
        "deprecated_since": "31.3.0",
        "removal_target": "32.0.0",
        "hanh_dong": "extract_to_vietnamese_ai_labs",
        "thay_the": "vietnamese_ai.transformer.gpt_model & vietnamese_ai.edge.native_inference",
        "ly_do": "Nguyên mẫu State Space Model (Mamba/Jamba) thuần NumPy cho thử nghiệm thuật toán, tách sang vietnamese-ai-labs.",
    },
    {
        "module": "vietnamese_ai.edge.wasm_node",
        "path_rel": "edge/wasm_node.py",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "archive_in_v32",
        "thay_the": "vietnamese_ai.edge.native_inference (GGUF/ONNX Runtime)",
        "ly_do": "Trình sinh khung WASM thử nghiệm; lõi suy luận thật dùng Rust/ONNX/llama.cpp.",
    },
    {
        "module": "vietnamese_ai.edge.webxr_node",
        "path_rel": "edge/webxr_node.py",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "archive_in_v32",
        "thay_the": "vietnamese_ai.vision (Edge Vision BFS/DFS + ONNX Hub)",
        "ly_do": "Mô phỏng spatial WebXR không thuộc trọng tâm doanh nghiệp AI tiếng Việt.",
    },
    {
        "module": "vietnamese_ai.edge.tee_zkp_node",
        "path_rel": "edge/tee_zkp_node.py",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "archive_in_v32",
        "thay_the": "vietnamese_ai.crypto.pqc (NIST FIPS 203 ML-KEM-768 + FIPS 204 ML-DSA-65)",
        "ly_do": "Mô phỏng enclave TEE/ZKP mức Python; thay bằng mật mã hậu lượng tử thật.",
    },
    {
        "module": "vietnamese_ai.mobile.deployment",
        "path_rel": "mobile/deployment.py",
        "deprecated_since": "31.3.0",
        "removal_target": "32.0.0",
        "hanh_dong": "extract_to_vietnamese_ai_labs",
        "thay_the": "vietnamese_ai.export.onnx_export & vietnamese_ai.export.gguf",
        "ly_do": "Khung đóng gói triển khai di động (TFLite/CoreML/ExecuTorch) phụ thuộc SDK ngoài, tách sang vietnamese-ai-labs.",
    },
    {
        "module": "vietnamese_ai.mobile.mobile_tools",
        "path_rel": "mobile/mobile_tools.py",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "extract_to_vietnamese_ai_labs",
        "thay_the": "vietnamese_ai.portable.desktop_packager & vietnamese_ai.export.onnx_export",
        "ly_do": "Trình xuất khung di động phụ thuộc SDK ngoài (Xcode/NDK), tách sang vietnamese-ai-labs.",
    },
    {
        "module": "vietnamese_ai.mobile.sdk_generator",
        "path_rel": "mobile/sdk_generator.py",
        "deprecated_since": "31.3.0",
        "removal_target": "32.0.0",
        "hanh_dong": "extract_to_vietnamese_ai_labs",
        "thay_the": "vietnamese_ai.portable.desktop_packager",
        "ly_do": "Trình sinh khung dự án Flutter/React Native thử nghiệm, tách sang vietnamese-ai-labs.",
    },
    {
        "module": "vietnamese_ai.mobile.bridge",
        "path_rel": "mobile/bridge.py",
        "deprecated_since": "31.3.0",
        "removal_target": "32.0.0",
        "hanh_dong": "extract_to_vietnamese_ai_labs",
        "thay_the": "vietnamese_ai.api.fastapi_server",
        "ly_do": "Cầu nối WebSocket di động thử nghiệm, tách sang vietnamese-ai-labs.",
    },
    {
        "module": "vietnamese_ai.mobile.browser_copilot",
        "path_rel": "mobile/browser_copilot.py",
        "deprecated_since": "31.3.0",
        "removal_target": "32.0.0",
        "hanh_dong": "extract_to_vietnamese_ai_labs",
        "thay_the": "vietnamese_ai.ui.studio_dashboard",
        "ly_do": "Nguyên mẫu tiện ích trình duyệt thử nghiệm, tách sang vietnamese-ai-labs.",
    },
    {
        "module": "vietnamese_ai.plugin.market_predictor",
        "path_rel": "plugin/market_predictor.py",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "remove_legacy_shims",
        "thay_the": "vietnamese_ai.plugins.finance.market_predictor",
        "ly_do": "Lớp shim tương thích ngược cũ (giữ nguyên plugin_base & plugin_manager trong lõi).",
    },
    {
        "module": "vietnamese_ai.plugin.market_feed",
        "path_rel": "plugin/market_feed.py",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "remove_legacy_shims",
        "thay_the": "vietnamese_ai.plugins.finance.market_feed",
        "ly_do": "Lớp shim tương thích ngược cũ (chuyển sang vietnamese_ai.plugins.finance.market_feed).",
    },
    {
        "module": "vietnamese_ai.plugin.micro_features",
        "path_rel": "plugin/micro_features.py",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "remove_legacy_shims",
        "thay_the": "vietnamese_ai.plugins.finance.micro_features",
        "ly_do": "Lớp shim tương thích ngược cũ (chuyển sang vietnamese_ai.plugins.finance.micro_features).",
    },
    {
        "module": "vietnamese_ai.plugin.quant_indicators",
        "path_rel": "plugin/quant_indicators.py",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "remove_legacy_shims",
        "thay_the": "vietnamese_ai.plugins.finance.quant_indicators",
        "ly_do": "Lớp shim tương thích ngược cũ (chuyển sang vietnamese_ai.plugins.finance.quant_indicators).",
    },
    {
        "module": "vietnamese_ai.serving.paged_attention",
        "path_rel": "serving/paged_attention.py",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "extract_to_vietnamese_ai_labs",
        "thay_the": "vietnamese_ai.serving.continuous_batching & vietnamese_ai.api.gateway (hoặc vLLM / llama-server)",
        "ly_do": "Mô phỏng phân trang KV-cache giáo dục; production dùng vLLM/llama.cpp.",
    },
    {
        "module": "vietnamese_ai.extensions.web3",
        "path_rel": "extensions/web3",
        "deprecated_since": "31.2.0",
        "removal_target": "32.0.0",
        "hanh_dong": "archive_in_v32",
        "thay_the": "vietnamese_ai.crypto.pqc + vietnamese_ai.security.verifiable_inference",
        "ly_do": "Namespace mô phỏng Web3 cũ không nằm trong lõi sản xuất.",
    },
]

V32_DEPRECATION_REGISTRY = DANH_MUC_LOI_THOI_V32


def _audit_lazy_exports_file(
    init_file: Any,
    pkg_root: Any,
    deprecated_prefixes: tuple[str, ...],
) -> List[Dict[str, str]]:
    """Quét AST các bảng `_LAZY_IMPORTS` / `_LAZY` trong tệp `__init__.py` để liệt kê biểu tượng cần dọn ở v32."""
    import ast

    ket_qua: List[Dict[str, str]] = []
    if not init_file.is_file():
        return ket_qua
    try:
        tree = ast.parse(init_file.read_text(encoding="utf-8", errors="ignore"))
    except SyntaxError:
        return ket_qua

    rel_path = str(init_file.relative_to(pkg_root))
    for node in tree.body:
        val_node = None
        if isinstance(node, ast.Assign):
            if any(
                isinstance(t, ast.Name) and t.id in ("_LAZY_IMPORTS", "_LAZY")
                for t in node.targets
            ):
                val_node = node.value
        elif isinstance(node, ast.AnnAssign):
            if isinstance(node.target, ast.Name) and node.target.id in ("_LAZY_IMPORTS", "_LAZY"):
                val_node = node.value
        if isinstance(val_node, ast.Dict):
            for k_node, v_node in zip(val_node.keys, val_node.values):
                if not isinstance(k_node, ast.Constant) or not isinstance(k_node.value, str):
                    continue
                if (
                    isinstance(v_node, (ast.Tuple, ast.List))
                    and len(v_node.elts) >= 2
                    and isinstance(v_node.elts[0], ast.Constant)
                    and isinstance(v_node.elts[0].value, str)
                    and isinstance(v_node.elts[1], ast.Constant)
                    and isinstance(v_node.elts[1].value, str)
                ):
                    target_mod = v_node.elts[0].value
                    target_attr = v_node.elts[1].value
                    if any(_match_module_prefix(target_mod, pref) for pref in deprecated_prefixes):
                        ket_qua.append(
                            {
                                "tep": rel_path,
                                "bieu_tuong": k_node.value,
                                "module": target_mod,
                                "thuoc_tinh": target_attr,
                            }
                        )
    return ket_qua


def bao_cao_don_dep_v32() -> Dict[str, Any]:
    """Kiểm toán thực tế toàn bộ module lỗi thời cho kế hoạch tinh gọn lõi v32.0.0.

    Đếm số tệp thật, số dòng mã nguồn (LOC) sẽ được tinh gọn khỏi lõi, quét AST toàn bộ
    16 phân hệ Production (`agents`, `api`, `cli`, `connectors`, `core`, `crypto`, `edge`,
    `legal`, `nlp`, `rag`, `sandbox`, `security`, `serving`, `ui`, `utils`, `vision`) để đảm bảo
    KHÔNG có bất kỳ import nào phụ thuộc vào module `deprecated` v32, đồng thời kiểm toán riêng
    các lazy-export trong `__init__.py` dưới trường `lazy_exports_can_don_dep`.
    """
    import ast
    from pathlib import Path

    pkg_root = Path(__file__).resolve().parents[1]
    muc_chi_tiet: List[Dict[str, Any]] = []
    tong_tep = 0
    tong_loc = 0
    seen_files: set[Path] = set()
    deprecated_prefixes = tuple(item["module"] for item in DANH_MUC_LOI_THOI_V32)

    for item in DANH_MUC_LOI_THOI_V32:
        target = pkg_root / item["path_rel"]
        files: List[Path] = []
        if target.is_file():
            files = [target]
        elif target.is_dir():
            files = sorted(p for p in target.rglob("*.py") if "__pycache__" not in p.parts)
        loc = 0
        for fpath in files:
            try:
                file_loc = len(fpath.read_text(encoding="utf-8", errors="ignore").splitlines())
            except OSError:
                file_loc = 0
            loc += file_loc
            if fpath not in seen_files:
                seen_files.add(fpath)
                tong_tep += 1
                tong_loc += file_loc
        muc_chi_tiet.append(
            {
                **item,
                "ton_tai": bool(files),
                "so_tep": len(files),
                "so_dong_ma": loc,
            }
        )

    # Quét AST kiểm tra sạch import trên TOÀN BỘ 16 phân hệ Production Core
    production_dirs = (
        "agents",
        "api",
        "cli",
        "connectors",
        "core",
        "crypto",
        "edge",
        "legal",
        "nlp",
        "rag",
        "sandbox",
        "security",
        "serving",
        "ui",
        "utils",
        "vision",
    )
    vi_pham_import: List[Dict[str, Any]] = []
    so_tep_core_da_quet = 0
    for sub in production_dirs:
        sub_dir = pkg_root / sub
        if not sub_dir.is_dir():
            continue
        for py_file in sorted(sub_dir.rglob("*.py")):
            if "__pycache__" in py_file.parts:
                continue
            rel_str = str(py_file.relative_to(pkg_root))
            mod_self = "vietnamese_ai." + rel_str[:-3].replace("/", ".")
            if mod_self.endswith(".__init__"):
                mod_self = mod_self[:-9]
            # Bỏ qua chính các tệp đã nằm trong danh mục deprecated v32
            if any(_match_module_prefix(mod_self, pref) for pref in deprecated_prefixes):
                continue
            so_tep_core_da_quet += 1
            try:
                tree = ast.parse(py_file.read_text(encoding="utf-8", errors="ignore"))
            except SyntaxError:
                continue
            pkg_parts = mod_self.split(".")
            if py_file.name != "__init__.py":
                pkg_parts = pkg_parts[:-1]
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    resolved_mods: List[str] = []
                    if node.level and node.level > 0:
                        up = node.level - 1
                        base = pkg_parts[: len(pkg_parts) - up] if up <= len(pkg_parts) else []
                        if node.module:
                            resolved_mods.append(".".join(base + [str(node.module)]))
                        else:
                            for alias in node.names:
                                resolved_mods.append(".".join(base + [str(alias.name)]))
                    elif node.module:
                        resolved_mods.append(str(node.module))
                    for mod_name in resolved_mods:
                        if mod_name and any(_match_module_prefix(mod_name, pref) for pref in deprecated_prefixes):
                            vi_pham_import.append(
                                {
                                    "tep": rel_str,
                                    "dong": int(getattr(node, "lineno", 0)),
                                    "import_loi_thoi": mod_name,
                                }
                            )
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        if any(_match_module_prefix(alias.name, pref) for pref in deprecated_prefixes):
                            vi_pham_import.append(
                                {
                                    "tep": rel_str,
                                    "dong": int(getattr(node, "lineno", 0)),
                                    "import_loi_thoi": alias.name,
                                }
                            )

    # Kiểm toán riêng bảng lazy-export của __init__.py gốc và các __init__.py trong production_dirs
    lazy_exports_can_don_dep: List[Dict[str, str]] = _audit_lazy_exports_file(
        pkg_root / "__init__.py",
        pkg_root,
        deprecated_prefixes,
    )
    for sub in production_dirs:
        lazy_exports_can_don_dep.extend(
            _audit_lazy_exports_file(pkg_root / sub / "__init__.py", pkg_root, deprecated_prefixes)
        )

    return {
        "phien_ban_muc_tieu": "32.0.0",
        "tong_so_nhom_don_dep": len(muc_chi_tiet),
        "tong_so_tep_tinh_gon": tong_tep,
        "tong_so_dong_ma_tinh_gon": tong_loc,
        "thu_muc_core_da_quet": list(production_dirs),
        "so_tep_core_da_quet_ast": so_tep_core_da_quet,
        "core_sach_khong_phu_thuoc_deprecated": len(vi_pham_import) == 0,
        "vi_pham_import_trong_core": vi_pham_import,
        "so_lazy_exports_can_don_dep": len(lazy_exports_can_don_dep),
        "lazy_exports_can_don_dep": lazy_exports_can_don_dep,
        "danh_sach_don_dep": muc_chi_tiet,
    }


def kiem_tra_tuong_thich_v32(module_name: str) -> Dict[str, Any]:
    """Kiểm tra xem một tên module có nằm trong danh sách loại bỏ/tách ở v32.0.0 hay không."""
    clean = str(module_name or "").strip()
    for item in DANH_MUC_LOI_THOI_V32:
        if _match_module_prefix(clean, item["module"]):
            return {
                "module": clean,
                "tuong_thich_v32": False,
                "deprecated_since": item["deprecated_since"],
                "removal_target": item["removal_target"],
                "thay_the": item["thay_the"],
                "hanh_dong": item["hanh_dong"],
            }
    return {
        "module": clean,
        "tuong_thich_v32": True,
        "deprecated_since": None,
        "removal_target": None,
        "thay_the": None,
        "hanh_dong": "keep_in_core",
    }


__all__ = [
    "TrangThaiTinhNang",
    "BAN_DO_MODULAR",
    "DANH_MUC_LOI_THOI_V32",
    "V32_DEPRECATION_REGISTRY",
    "gan_nhan_tinh_nang",
    "lay_thong_tin_tinh_nang",
    "liet_ke_tinh_nang",
    "bao_cao_ranh_gioi_he_thong",
    "kiem_tra_san_sang_production",
    "bao_cao_don_dep_v32",
    "kiem_tra_tuong_thich_v32",
]
