"""Nhóm lệnh lõi CLI (`info`, `doctor`, `install`, `setup`, `train`, `predict`, `evaluate`, `chat`, `demo`, `release-check`, `status-map`, `audit-v32`)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional


def register_core_parsers(subparsers: Any) -> None:
    """Đăng ký các subparser thuộc nhóm Core CLI."""
    subparsers.add_parser("info", help="Thông tin framework")
    subparsers.add_parser(
        "doctor",
        help="Chẩn đoán sức khỏe hệ thống, phần cứng, tốc độ nạp & gói phụ thuộc",
    )

    inst_parser = subparsers.add_parser(
        "install",
        help="Cài đặt nhóm gói mở rộng tùy chọn (ml, viz, dl, fast, rag, llm, api, full)",
    )
    inst_parser.add_argument(
        "group",
        help="Tên nhóm mở rộng (ml, tabular, viz, nlp, dl, fast, rag, legal-rag, audio, ocr-vn, llm, api, full)",
    )
    inst_parser.add_argument(
        "--dry-run", action="store_true", help="Chỉ hiển thị câu lệnh pip mà không chạy thật"
    )

    setup_parser = subparsers.add_parser(
        "setup",
        help="Tự động quét phần cứng và thiết lập môi trường thông minh 3 tầng (gói mở rộng + Rust Core tầng thấp)",
    )
    setup_parser.add_argument(
        "--profile",
        default="core",
        choices=[
            "core",
            "edge",
            "legal-rag",
            "nlp",
            "audio",
            "vision",
            "ocr-vn",
            "ml",
            "dl",
            "api",
            "cloud-gpu",
            "full",
        ],
        help="Hồ sơ cài đặt phù hợp nhu cầu (mặc định: core)",
    )
    setup_parser.add_argument(
        "--apply",
        action="store_true",
        help="Thực thi cài đặt thực tế (mặc định chỉ chạy xem trước an toàn dry-run)",
    )
    setup_parser.add_argument(
        "--no-rust", action="store_true", help="Bỏ qua bước kiểm tra/biên dịch tầng thấp Rust Core"
    )

    train_parser = subparsers.add_parser(
        "train", help="Huấn luyện mô hình (tự động ký số HMAC-SHA256)"
    )
    train_parser.add_argument("--data", required=True, help="Đường dẫn file dữ liệu (CSV)")
    train_parser.add_argument(
        "--model",
        default="logistic",
        help="Thuật toán (logistic, knn, svm, rung_ngau_nhien, gradient_boosting, xgboost, lightgbm)",
    )
    train_parser.add_argument("--output", default="model.pkl", help="Đường dẫn lưu mô hình")
    train_parser.add_argument("--test-size", type=float, default=0.2, help="Tỷ lệ dữ liệu test")
    train_parser.add_argument("--target", default=None, help="Tên cột nhãn (mặc định: cột cuối)")

    predict_parser = subparsers.add_parser(
        "predict", help="Dự đoán với mô hình đã huấn luyện (kiểm tra chữ ký HMAC)"
    )
    predict_parser.add_argument("--model", required=True, help="Đường dẫn file mô hình (.pkl)")
    predict_parser.add_argument(
        "--input", required=True, help="Đường dẫn file dữ liệu đầu vào (CSV)"
    )
    predict_parser.add_argument("--output", default="results.csv", help="Đường dẫn lưu kết quả")

    eval_parser = subparsers.add_parser("evaluate", help="Đánh giá mô hình")
    eval_parser.add_argument("--model", required=True, help="Đường dẫn file mô hình (.pkl)")
    eval_parser.add_argument("--data", required=True, help="Đường dẫn file dữ liệu test (CSV)")
    eval_parser.add_argument("--target", default=None, help="Tên cột nhãn")

    demo_parser = subparsers.add_parser(
        "demo",
        help="Chạy trình diễn 1-Click thực chiến trong 5 phút (Legal RAG 100 điều khoản, Edge CPU, Bảo mật, GPU Flywheel)",
    )
    demo_parser.add_argument(
        "mode",
        nargs="?",
        default="all",
        choices=["all", "legal-rag", "edge-chat", "security", "flywheel"],
        help="Kịch bản demo cần chạy (mặc định: all)",
    )

    rel_parser = subparsers.add_parser(
        "release-check",
        help="Kiểm định toàn diện trước khi phát hành TestPyPI/PyPI (SemVer, phụ thuộc, type stubs, Rust abi3)",
    )
    rel_parser.add_argument(
        "--json",
        action="store_true",
        help="Xuất báo cáo kiểm định dưới dạng JSON thuần để tích hợp CI/CD",
    )

    sm_parser = subparsers.add_parser(
        "status-map",
        help="Hiển thị bản đồ minh bạch 3 tầng Core Production vs Optional Extensions vs Experimental/Simulated",
    )
    sm_parser.add_argument("--json", action="store_true", help="Xuất bản đồ trạng thái dưới dạng JSON")

    v32_parser = subparsers.add_parser(
        "audit-v32",
        help="Kiểm toán lộ trình tinh gọn lõi v32.0.0 (đếm LOC module deprecated & quét AST đảm bảo Core sạch 0 phụ thuộc lỗi thời)",
    )
    v32_parser.add_argument(
        "--json", action="store_true", help="Xuất báo cáo kiểm toán v32.0 dưới dạng JSON"
    )


def _doc_du_lieu_csv(duong_dan: str, target: Optional[str] = None):
    """Đọc dữ liệu từ file CSV (ưu tiên pandas nếu có, tự động fallback về `csv` chuẩn của Python)."""
    try:
        import pandas as pd

        df = pd.read_csv(duong_dan)
        if target:
            if target not in df.columns:
                print(f"Lỗi: Không tìm thấy cột '{target}' trong dữ liệu")
                print(f"Các cột có sẵn: {list(df.columns)}")
                sys.exit(1)
            y = df[target].values
            X = df.drop(columns=[target]).values
        else:
            y = df.iloc[:, -1].values
            X = df.iloc[:, :-1].values
        return X, y
    except ImportError:
        from vietnamese_ai.utils.lazy_loader import doc_csv_nhe

        try:
            return doc_csv_nhe(duong_dan, cot_nhan=target)
        except ValueError as e:
            print(f"Lỗi: {e}")
            sys.exit(1)


def _doc_ma_tran_csv(duong_dan: str) -> Any:
    """Đọc ma trận đặc trưng đầu vào cho `predict` không bắt buộc `pandas`."""
    import numpy as np

    try:
        import pandas as pd

        return pd.read_csv(duong_dan).values
    except ImportError:
        import csv

        with open(duong_dan, "r", encoding="utf-8") as f:
            rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
        if not rows:
            return np.empty((0, 0))
        try:
            for c in rows[0]:
                float(c)
            start = 0
        except ValueError:
            start = 1
        return np.asarray([[float(x) for x in r] for r in rows[start:]], dtype=float)


def _luu_ket_qua_csv(duong_dan: str, ket_qua: Any):
    """Lưu kết quả dự đoán ra CSV (tự động fallback sang thư viện chuẩn `csv` khi không có `pandas`)."""
    try:
        import pandas as pd

        df = pd.DataFrame({"du_doan": ket_qua})
        df.to_csv(duong_dan, index=False)
    except ImportError:
        from vietnamese_ai.utils.lazy_loader import luu_csv_nhe

        luu_csv_nhe(duong_dan, ket_qua, ten_cot="du_doan")
    print(f"Đã lưu kết quả tại: {duong_dan}")


def _tai_mo_hinh_an_toan(duong_dan_hoac_ten: str) -> Any:
    """Nạp mô hình an toàn cho CLI (HMAC-SHA256 + RestrictedUnpickler)."""
    from vietnamese_ai.utils.io_utils import LuuTai, tai_an_toan

    p = Path(duong_dan_hoac_ten)
    if p.is_file():
        sig_file = p.with_suffix(p.suffix + ".sig")
        if sig_file.exists() and not LuuTai.xac_thuc_file(str(p)):
            raise ValueError(
                f"Bảo mật: Chữ ký HMAC-SHA256 của mô hình '{p}' không hợp lệ! Tệp có thể đã bị chỉnh sửa trái phép."
            )
        return tai_an_toan(str(p), cho_phep_mo_hinh=True)

    if p.is_dir():
        from vietnamese_ai.fine_tuning.auto_finetuner import BoTinhChinhMoHinh

        tuner = BoTinhChinhMoHinh(che_do_offline=True)
        tuner.tai(str(p))
        return tuner

    from vietnamese_ai.fine_tuning.auto_finetuner import BoTinhChinhMoHinh

    return BoTinhChinhMoHinh(mo_hinh=duong_dan_hoac_ten, che_do_offline=True)


def cmd_info():
    """Hiển thị thông tin framework."""
    from vietnamese_ai import __all__ as public_exports
    from vietnamese_ai import __version__

    print(
        f"""
╔════════════════════════════════════════════╗
║       Vietnamese AI Framework              ║
║       Version: {__version__:<26s}║
╚════════════════════════════════════════════╝

Kiến trúc: Micro-Core Siêu Nhẹ (Lazy Import PEP 562, {len(public_exports)} biểu tượng) + Tường lửa AI Đa tầng
Phân hệ chính:
  - RAG & Pháp lý VN:     RAGPipeline (.vaidb + onnx_viet), BoTheoDoiHieuLucPhapLy, DoThiThamChieuPhapLy, BoSoSanhRaSoatHopDong
  - Edge & GPU Flywheel:  QuanLyMoHinhEdge, DongCoSuyLuanEdge, BoDieuPhoiTinhChinhXa (Modal/SSH/Local), CongKiemDinhMoHinh
  - Workbench & Kênh:     StudioDashboard, QuanLyPhienChatWorkspace (DPO), MayChuMCPThucTe, KetNoiZaloOA, KetNoiTelegram

Lệnh tiêu biểu:
  vai demo [all|legal-rag|edge-chat]       Trình diễn 1-Click trọn vẹn trong 5 phút
  vai doctor / vai status-map              Chẩn đoán phần cứng & bản đồ minh bạch 3 tầng
  vai pull qwen2.5-3b-q4 && vai run ...    Tải & chạy LLM GGUF tiếng Việt trên CPU (--rag .vaidb --admin)
  vai rag --db kb.vaidb --docs ./luat --semantic-onnx --admin --query "..."
  vai legal-graph 45/2013/QH13 --mermaid   Truy vấn Đồ thị Tham chiếu Pháp lý Việt Nam
  vai contract-review hd.docx --template mau.docx --output-docx redline.docx
  vai studio --vaidb kb.vaidb --workspace-dir ./ws --port 8080
  vai mcp-server --transport stdio|sse     Cắm trực tiếp vào Cursor, VS Code & Claude Desktop
  vai connector both --solution phap-ly --workspace-dir ./ws
  vai export-dpo --workspace-dir ./ws      Xuất phản hồi người dùng sang DPO JSONL đã ẩn PII
  vai train-cloud --from-workspace ./ws --provider modal --eval-4-axis
  vai eval-gate / vai release-check        Kiểm định hồi quy 4 trục & cổng phát hành PyPI
"""
    )


def cmd_doctor():
    """Chẩn đoán toàn diện sức khỏe môi trường (`vai doctor`)."""
    from vietnamese_ai.utils.lazy_loader import QuanLyPhuThuoc

    bc = QuanLyPhuThuoc.chan_doan_he_thong()
    cpu_info = bc.get("kien_truc_cpu", {})
    simd_str = ", ".join(cpu_info.get("tap_lenh_simd", [])) or "chuẩn cơ bản"
    print(f"=== CHẨN ĐOÁN HỆ THỐNG VIETNAMESE AI v{bc['phien_ban_framework']} ===")
    print(f"  Python:            {bc['python']} ({bc['he_dieu_hanh']})")
    print(
        f"  CPU / GPU:         {bc['so_nhan_cpu']} nhân CPU ({cpu_info.get('kien_truc', 'unknown')}) | "
        f"CUDA GPU: {bc['ten_gpu'] or 'Không (chạy tối ưu CPU/NumPy)'}"
    )
    print(f"  Tập lệnh SIMD:     {simd_str}")
    print(
        f"  Rust Core (abi3):  {'SẴN SÀNG (tăng tốc native)' if bc.get('co_rust_native') else 'Fallback Python/NumPy'}"
    )
    print(
        f"  Trình cài nhanh:   {'uv + pip' if bc.get('co_uv') else 'pip'} | "
        f"VAI_AUTO_INSTALL: {'BẬT' if bc.get('tu_dong_cai_bat') else 'TẮT (Opt-in)'}"
    )
    print(f"  Cache PEP 668:     {bc.get('thu_muc_cache_runtime', '')}")
    print(f"  Tốc độ nạp Core:   {bc['thoi_gian_nap_core_ms']} ms")
    print("  Bảo mật mặc định:  Tường lửa AI Đa tầng + Ký số HMAC-SHA256 [BẬT]")
    print("\nTrạng thái các nhóm gói mở rộng:")
    for nhom, tt in bc["nhom_phu_thuoc"].items():
        icon = "[SẴN SÀNG]" if tt["san_sang"] else "[TÙY CHỌN]"
        print(f"  {icon:<12s} {nhom:<9s} (~{tt['kich_thuoc_uoc_tinh_mb']:>3d} MB) - {tt['mo_ta']}")
    return bc


def cmd_install(args):
    """Cài đặt nhóm phụ thuộc mở rộng (`vai install <group>`)."""
    from vietnamese_ai.utils.lazy_loader import QuanLyPhuThuoc

    kq = QuanLyPhuThuoc.cai_dat_nhom(args.group, chay_that=not getattr(args, "dry_run", False))
    if getattr(args, "dry_run", False):
        print(f"[Dry-Run] Nhóm '{kq['nhom']}': {kq['lenh_goi_y']}")
        print(f"  Các gói sẽ cài: {', '.join(kq['danh_sach_goi'])}")
    elif kq["thanh_cong"]:
        print(f"Đã cài đặt thành công nhóm '{kq['nhom']}'!")
    else:
        print(f"Cài đặt nhóm '{kq['nhom']}' thất bại:\n{kq.get('dau_ra', '')}")
        sys.exit(1)
    return kq


def cmd_setup(args):
    """Thiết lập môi trường thông minh 3 tầng (`vai setup --profile <...> [--apply]`)."""
    from vietnamese_ai.utils.lazy_loader import QuanLyPhuThuoc

    chay_that = bool(getattr(args, "apply", False))
    bien_dich_rust = not bool(getattr(args, "no_rust", False))
    profile = str(getattr(args, "profile", "core"))
    kq = QuanLyPhuThuoc.thiet_lap_tu_dong(
        profile=profile,
        chay_that=chay_that,
        bien_dich_rust=bien_dich_rust,
    )
    hw = kq["phan_cung"]
    print(f"=== THIẾT LẬP THÔNG MINH VIETNAMESE AI (Hồ sơ: {kq['ho_so']}) ===")
    print(
        f"  Phần cứng:  {hw['he_dieu_hanh']} ({hw['kien_truc']}, {hw['so_nhan_cpu']} CPU) | "
        f"CUDA: {'Có' if hw['co_cuda_gpu'] else 'Không'} | "
        f"Rust Core: {'Sẵn sàng' if hw['co_rust_native'] else 'Fallback Python'}"
    )
    for item in kq["cac_nhom_goi"]:
        print(
            f"  Nhóm [{item['nhom']}] ({item['trinh_cai']}): {', '.join(item['danh_sach_goi'])}"
            f"{' [cache runtime]' if item.get('su_dung_cache_runtime') else ''}"
        )
    print(
        f"  Tầng thấp:  {kq['tang_thap_rust'].get('trang_thai')} - {kq['tang_thap_rust'].get('thong_bao', '')}"
    )
    if not chay_that:
        print(
            f"  [Dry-Run] Chạy lại với cờ --apply để thực thi cài đặt: vai setup --profile {profile} --apply"
        )
    return kq


def cmd_train(args):
    """Huấn luyện mô hình từ CLI và tự động tạo chữ ký toàn vẹn HMAC-SHA256."""
    from vietnamese_ai.models.classifier import PhanLoai
    from vietnamese_ai.models.regression import HoiQuy
    from vietnamese_ai.preprocessing.numerical import XuLySo
    from vietnamese_ai.utils.io_utils import LuuTai
    from vietnamese_ai.utils.logger import Logger
    from vietnamese_ai.utils.validators import Validator

    logger = Logger("CLI-Train")
    logger.info(f"Đọc dữ liệu từ: {args.data}")

    X, y = _doc_du_lieu_csv(args.data, args.target)
    logger.info(f"Dữ liệu: {X.shape[0]} mẫu, {X.shape[1]} đặc trưng")

    nhiem_vu = Validator.kiem_tra_nhiem_vu(y)
    logger.info(f"Nhiệm vụ: {nhiem_vu}")

    X_train, X_test, y_train, y_test = XuLySo.chia_du_lieu(X, y, ty_le_test=args.test_size)

    if nhiem_vu == "phan_loai":
        mo_hinh = PhanLoai(thuat_toan=args.model)
    else:
        mo_hinh = HoiQuy(thuat_toan=args.model)

    logger.info(f"Huấn luyện mô hình: {args.model}")
    mo_hinh.huan_luyen(X_train, y_train)

    diem = mo_hinh.danh_gia(X_test, y_test)
    logger.info(f"Điểm đánh giá: {diem:.4f}")

    mo_hinh.luu(args.output)
    LuuTai.ky_file(args.output)
    logger.info(f"Đã lưu và ký số HMAC-SHA256 mô hình tại: {args.output}")


def cmd_predict(args):
    """Dự đoán từ CLI (có kiểm tra chữ ký HMAC-SHA256 và RestrictedUnpickler)."""
    from vietnamese_ai.utils.logger import Logger

    logger = Logger("CLI-Predict")
    logger.info(f"Tải mô hình an toàn từ: {args.model}")

    mo_hinh = _tai_mo_hinh_an_toan(args.model)
    logger.info(f"Loại mô hình: {type(mo_hinh).__name__}")

    X = _doc_ma_tran_csv(args.input)
    logger.info(f"Dự đoán {len(X)} mẫu")
    ket_qua = mo_hinh.du_doan(X)

    _luu_ket_qua_csv(args.output, ket_qua)
    logger.info("Dự đoán hoàn tất")


def cmd_evaluate(args):
    """Đánh giá mô hình từ CLI."""
    from vietnamese_ai.utils.logger import Logger
    from vietnamese_ai.utils.metrics import Metrics
    from vietnamese_ai.utils.validators import Validator

    logger = Logger("CLI-Evaluate")
    logger.info(f"Tải mô hình an toàn từ: {args.model}")

    mo_hinh = _tai_mo_hinh_an_toan(args.model)
    X, y = _doc_du_lieu_csv(args.data, args.target)

    logger.info(f"Đánh giá trên {len(X)} mẫu")
    mo_hinh.danh_gia(X, y)

    nhiem_vu = Validator.kiem_tra_nhiem_vu(y)
    du_doan = mo_hinh.du_doan(X)

    if nhiem_vu == "phan_loai":
        bc = Metrics.bao_cao_phan_loai(y, du_doan)
    else:
        bc = Metrics.bao_cao_hoi_quy(y, du_doan)

    print("\n=== KẾT QUẢ ĐÁNH GIÁ ===")
    for chi_so, gia_tri in bc.items():
        print(f"  {chi_so}: {gia_tri:.4f}")
    print()


def cmd_demo(args: Any) -> Any:
    """Chạy trình diễn 1-Click thực chiến (`vai demo [all|legal-rag|edge-chat|security|flywheel]`)."""
    from vietnamese_ai.cli.demo import chay_demo_nhanh

    che_do = str(getattr(args, "mode", "all") or "all")
    return chay_demo_nhanh(che_do=che_do, in_ra=True)


def cmd_release_check(args: Any) -> Any:
    """Kiểm định toàn diện trước khi phát hành PyPI/TestPyPI (`vai release-check`)."""
    import json

    from vietnamese_ai.utils.versioning import QuanLyPhatHanhGoi

    bc = QuanLyPhatHanhGoi.kiem_tra_san_sang_phat_hanh()
    if getattr(args, "json", False):
        print(json.dumps(bc, ensure_ascii=False, indent=2))
        return bc

    trang_thai = "SẴN SÀNG PHÁT HÀNH" if bc["san_sang_phat_hanh"] else "CẦN BỔ SUNG TRƯỚC KHI PHÁT HÀNH"
    print(f"=== KIỂM ĐỊNH PHÁT HÀNH PYPI VIETNAMESE AI v{bc['phien_ban']} [{trang_thai}] ===")
    print(
        f"  SemVer & Đồng bộ:     {'ĐẠT' if bc['semver']['hop_le_semver'] and bc['semver']['dong_bo_phien_ban'] else 'CHƯA ĐẠT'} "
        f"({len(bc['semver']['cac_nguon'])} tệp phiên bản)"
    )
    print(
        f"  Xung đột phụ thuộc:   {'ĐẠT (0 xung đột)' if bc['phu_thuoc']['hop_le'] else 'CÓ XUNG ĐỘT'}"
    )
    print(
        f"  Type Stubs (.pyi):    {'ĐẠT' if not bc['thieu_type_stub'] else 'THIẾU ' + str(len(bc['thieu_type_stub']))} "
        f"({bc['so_bieu_tuong_cong_khai']} biểu tượng công khai)"
    )
    print(f"  Rust Core (abi3):     {'ĐẠT (abi3-py39)' if bc['rust_abi3_san_sang'] else 'CHƯA ĐẠT'}")
    print(
        f"  Tệp phát hành chuẩn:  {'ĐẠT' if not bc['thieu_tep_bat_buoc'] else 'THIẾU: ' + ', '.join(bc['thieu_tep_bat_buoc'])}"
    )
    print(f"  Lệnh đóng gói gợi ý:  {bc['lenh_dong_goi_goi_y']}")
    return bc


def cmd_status_map(args: Any) -> Any:
    """Hiển thị bản đồ phân tách 3 tầng Core Production / Optional Extensions / Experimental-Simulated (`vai status-map`)."""
    import json

    from vietnamese_ai.utils.feature_status import bao_cao_ranh_gioi_he_thong

    bc = bao_cao_ranh_gioi_he_thong()
    if getattr(args, "json", False):
        print(json.dumps(bc, ensure_ascii=False, indent=2))
        return bc
    tq = bc["tong_quan"]
    print("=== BẢN ĐỒ MINH BẠCH TRẠNG THÁI HỆ THỐNG VIETNAMESE AI ===")
    print(f"  1. Core Production (0 phụ thuộc ngoài): {tq['so_phan_he_core_production']} phân hệ")
    for item in bc["core_production"]:
        print(f"     [CORE] {item['ten']} ({item['module']})")
    print(f"  2. Optional Extensions (cài thêm extra): {tq['so_phan_he_optional_extensions']} phân hệ")
    for item in bc["optional_extensions"]:
        print(f"     [EXT ] {item['nhom']:<12s} extra=[{item['extra']}] ({item['module']})")
    print(f"  3. Experimental / Simulated / External:  {tq['so_phan_he_experimental_simulated']} phân hệ")
    for item in bc["experimental_or_simulated"]:
        print(f"     [EXP ] {item['nhom']:<12s} trạng thái={item['trang_thai']} ({item['module']})")
    return bc


def cmd_audit_v32(args: Any) -> Any:
    """Kiểm toán lộ trình tinh gọn lõi v32.0.0 (`vai audit-v32`)."""
    import json

    from vietnamese_ai.utils.feature_status import bao_cao_don_dep_v32

    bc = bao_cao_don_dep_v32()
    if getattr(args, "json", False):
        print(json.dumps(bc, ensure_ascii=False, indent=2))
        return bc
    print("=== KIỂM TOÁN TINH GỌN LÕI VIETNAMESE-AI v32.0.0 ===")
    print(f"  - Nhóm module dự kiến tách/dọn : {bc['tong_so_nhom_don_dep']} nhóm")
    print(f"  - Tổng tệp & LOC sẽ tinh gọn   : {bc['tong_so_tep_tinh_gon']} tệp ({bc['tong_so_dong_ma_tinh_gon']:,} dòng)")
    print(
        f"  - Quét AST Production Core     : {bc['so_tep_core_da_quet_ast']} tệp ({len(bc.get('thu_muc_core_da_quet', []))} phân hệ) | "
        f"Sạch 0 phụ thuộc lỗi thời = {bc['core_sach_khong_phu_thuoc_deprecated']}"
    )
    print(f"  - Lazy exports cần dọn ở v32   : {bc.get('so_lazy_exports_can_don_dep', 0)} biểu tượng")
    for item in bc["danh_sach_don_dep"]:
        print(
            f"     [{item['hanh_dong']:<30s}] {item['module']:<36s} "
            f"({item['so_tep']} tệp, {item['so_dong_ma']} LOC) -> Thay thế: {item['thay_the']}"
        )
    return bc
