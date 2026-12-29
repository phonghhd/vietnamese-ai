"""Nhóm lệnh Thị giác Máy tính, OCR/Trích xuất & Đa phương thức (`benchmark-vision`, `solution`, `voice`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def register_vision_parsers(subparsers: Any) -> None:
    """Đăng ký các subparser thuộc nhóm Vision Benchmark, Multimodal Voice & 1-Click Solutions."""
    sol_parser = subparsers.add_parser("solution", help="Chạy các giải pháp thực chiến 1-Click đóng gói sẵn")
    sol_parser.add_argument(
        "name",
        choices=["phap-ly", "phap_ly", "trich-xuat", "trich_xuat", "cskh"],
        help="Tên giải pháp (phap-ly, trich-xuat, cskh)",
    )
    sol_parser.add_argument("--query", "-q", default=None, help="Câu hỏi hoặc yêu cầu xử lý")
    sol_parser.add_argument("--input", "-i", default=None, help="Đường dẫn tệp ảnh hoặc nội dung văn bản đầu vào")
    sol_parser.add_argument("--type", default="cccd", choices=["cccd", "hoa_don"], help="Loại giấy tờ cho trich-xuat")
    sol_parser.add_argument("--vaidb", default=None, help="Đường dẫn tệp kho tri thức `.vaidb` cho giải pháp `phap-ly`")
    sol_parser.add_argument("--date", default=None, help="Mốc ngày tra cứu hiệu lực pháp lý dạng YYYY-MM-DD cho `phap-ly`")
    sol_parser.add_argument("--no-open-corpus", action="store_true", help="Không nạp thêm 100 điều khoản pháp lý mở mặc định")
    sol_parser.add_argument("--voice", action="store_true", help="Khởi động máy chủ WebRTC Voicebot thời gian thực cho CSKH")

    voice_parser = subparsers.add_parser(
        "voice",
        help="Khởi động máy chủ Voice AI thời gian thực (WebRTC / WebSocket & VAD thuần Việt)",
    )
    voice_parser.add_argument("--host", default="127.0.0.1", help="Địa chỉ IP lắng nghe (mặc định: 127.0.0.1)")
    voice_parser.add_argument("--port", type=int, default=8765, help="Cổng mạng WebSocket (mặc định: 8765)")
    voice_parser.add_argument("--sample-rate", type=int, default=16000, help="Tần số lấy mẫu âm thanh Hz (mặc định: 16000)")
    voice_parser.add_argument("--llm", action="store_true", help="Kích hoạt mô hình ngôn ngữ VietnameseLLM để phản hồi thoại")
    voice_parser.add_argument("--model", default="vgpt2", help="Tên hoặc đường dẫn mô hình LLM (mặc định: vgpt2)")
    voice_parser.add_argument("--rag", default=None, help="Đường dẫn tệp tài liệu tri thức (văn bản/JSONL) cho RAG Voice")
    voice_parser.add_argument(
        "--cskh",
        action="store_true",
        help="Kích hoạt chế độ Tổng đài CSKH thoại tự động (tra cứu đơn hàng, đổi trả, bảo hành)",
    )
    voice_parser.add_argument(
        "--open-browser", action="store_true", help="Tự động mở giao diện EvoNet OS Voice trong trình duyệt"
    )

    vb_parser = subparsers.add_parser(
        "benchmark-vision",
        help="Chạy bộ chuẩn đo ViDoc-Vision Benchmark v1 (Deskew, Layout BFS, NĐ 13 Visual PII, Multimodal .vaidb, CNN, ONNX Hub)",
    )
    vb_parser.add_argument(
        "--download-onnx",
        action="store_true",
        help="Tải và đo suy luận thật 5 mô hình ONNX Vision ghim SHA-256 (YuNet, SCRFD, DocLayout-YOLO, VietOCR)",
    )
    vb_parser.add_argument("--presets", default="", help="Danh sách preset ONNX cách nhau bằng dấu phẩy (mặc định: tất cả)")
    vb_parser.add_argument(
        "--dataset-dir",
        default="",
        help="Đường dẫn thư mục bộ dữ liệu ảnh thực tế bên ngoài chứa manifest.json (đo IoU & FPR thật)",
    )
    vb_parser.add_argument("--quick", action="store_true", help="Chế độ chạy nhanh (ít mẫu hơn cho kiểm thử CI)")
    vb_parser.add_argument("--output", default="", help="Đường dẫn lưu báo cáo JSON")
    vb_parser.add_argument("--json", action="store_true", help="In kết quả JSON thuần")


def cmd_benchmark_vision(args: Any) -> Any:
    """Chạy ViDoc-Vision Benchmark v1 (`vai benchmark-vision`)."""
    import json

    from vietnamese_ai.vision.benchmark import BoChuanDoThiGiacViDoc

    presets_raw = str(getattr(args, "presets", "") or "").strip()
    presets = [p.strip() for p in presets_raw.split(",") if p.strip()] or None
    dataset_dir = str(getattr(args, "dataset_dir", "") or "").strip() or None
    bench = BoChuanDoThiGiacViDoc()
    quick = bool(getattr(args, "quick", False))
    res = bench.chay_toan_bo(
        bao_gom_onnx_hub=bool(getattr(args, "download_onnx", False)),
        cac_preset_onnx=presets,
        cac_goc_deskew=(-6.0, 4.0) if quick else None,
        so_mau_bo_cuc_moi_lop=1 if quick else 5,
        so_tai_lieu_pii=2 if quick else 12,
        so_epoch_cnn=6 if quick else 12,
        so_mau_suy_giam_duong=3 if quick else 8,
        so_mau_suy_giam_am=2 if quick else 6,
        dataset_dir=dataset_dir,
    )
    out_path = str(getattr(args, "output", "") or "").strip()
    if out_path:
        p = Path(out_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    if getattr(args, "json", False):
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return res
    dk = res["deskew"]
    ly = res["layout_bfs"]
    pii = res["visual_pii_shield_nd13"]
    db = res["multimodal_vaidb_aes256"]
    cnn = res["cnn_convergence"]
    print("=== VIDOC-VISION BENCHMARK v1 (ZERO-MOCK) ===")
    print(f"  1. Deskew Angle Recovery : MAE={dk['mae_do']}° | Max={dk['max_error_do']}° | p50={dk['p50_ms']} ms")
    print(
        f"  2. Document Layout BFS   : Dấu đỏ F1={ly['dau_do']['f1']} | "
        f"Chữ ký F1={ly['chu_ky_xanh']['f1']} | Bảng F1={ly['bang_bieu']['f1']} | {ly['pages_per_sec']} trang/s"
    )
    print(
        f"  3. Visual PII Shield NĐ13: Recall={pii['overall_sensitive_recall']} | "
        f"Che phẫu thuật={pii['avg_surgical_redacted_area_pct']}% | p50={pii['p50_ms']} ms"
    )
    print(
        f"  4. Multimodal .vaidb GCM : R@1={db['recall_at_1']} | R@5={db['recall_at_5']} | "
        f"MRR@5={db['mrr_at_5']} | 0-Leak={db['zero_plaintext_leak_on_disk']} | p50={db['search_p50_ms']} ms"
    )
    print(
        f"  5. Analytical CNN (NumPy): Loss {cnn['initial_loss']} -> {cnn['final_loss']} "
        f"(-{cnn['loss_drop_pct']}%) | Test Acc={cnn['test_accuracy']}"
    )
    onnx_models = res["onnx_vision_hub"].get("mo_hinh", {})
    if onnx_models:
        print("  6. ONNX Vision Hub (SHA-256 Verified):")
        for name, info in onnx_models.items():
            st = info.get("trang_thai")
            if st in ("verified_real_onnx", "throughput_only_zero_detections"):
                if "fps" in info:
                    det_note = f" | det={info.get('last_detections', 0)} ({st})"
                    print(
                        f"     - {name:<16s}: p50={info['p50_ms']} ms ({info['fps']} FPS) | SHA-256={info['sha256_verified']}{det_note}"
                    )
                else:
                    print(
                        f"     - {name:<16s}: p50={info.get('line_p50_ms')} ms/dòng | "
                        f"CER={info.get('mean_cer')} | WER={info.get('mean_wer')}"
                    )
            else:
                print(f"     - {name:<16s}: {st}")
    deg = res.get("realistic_degraded_document")
    if isinstance(deg, dict):
        ly_o = deg["layout_iou"]["overall"]
        pii_o = deg["pii_shield_iou"]["overall"]
        print(
            f"  7. Realistic Degraded Doc: Layout IoU-F1={ly_o['f1']} (mIoU={ly_o['mean_matched_iou']}) | "
            f"PII IoU-F1={pii_o['f1']} | Neg-FPR(Ly={deg['layout_false_positive_rate']}, "
            f"PII={deg['pii_false_positive_rate']}) | Deskew MAE={deg['degraded_deskew_mae_do']}° ({deg['degraded_deskew_p50_ms']} ms)"
        )
    ext = res.get("external_real_dataset")
    if isinstance(ext, dict):
        ex_ly = ext["layout_iou"]["overall"]
        ex_pii = ext["pii_shield_iou"]["overall"]
        neg_ext = ext.get("negative_control", {})
        print(
            f"  8. External Real Dataset : {ext['dataset_name']} ({ext['num_samples']} mẫu) | "
            f"Layout IoU-F1={ex_ly['f1']} | PII IoU-F1={ex_pii['f1']} | Neg-PII-FPR={neg_ext.get('pii_false_positive_rate')}"
        )
    return res


def cmd_solution(args):
    """Chạy giải pháp thực chiến 1-Click từ CLI."""
    name = args.name.replace("-", "_").lower()
    if name == "phap_ly":
        from vietnamese_ai.solutions.phap_ly import TroLyPhapLy

        tro_ly = TroLyPhapLy(
            nap_kho_mo=not bool(getattr(args, "no_open_corpus", False)),
            duong_dan_vaidb=getattr(args, "vaidb", None),
            dung_onnx_semantic=True,
        )
        try:
            q = args.query or args.input or "Thời giờ làm việc bình thường là bao nhiêu?"
            ngay_tc = getattr(args, "date", None)
            print(f"=== TRỢ LÝ PHÁP LÝ & DOANH NGHIỆP ===\nCâu hỏi: {q}\n")
            kq = tro_ly.tra_cuu(q, ngay_tra_cuu=ngay_tc)
            print(f"Trả lời:\n{kq['tra_loi']}\n")
            if kq["can_cu_phap_ly"]:
                print(f"Căn cứ pháp lý: {', '.join(kq['can_cu_phap_ly'])}")
            kc = kq.get("kiem_chung_trich_dan") or {}
            if kc:
                print(
                    f"Kiểm chứng 3 tầng: hợp lệ={kc.get('hop_le')} | "
                    f"trung thực={kc.get('diem_trung_thuc')} | "
                    f"xung đột thời gian={kc.get('co_xung_dot_thoi_gian')} | "
                    f"nhất quán số liệu={kc.get('diem_nhat_quan_so_lieu')}"
                )
            td_pl = kq.get("trich_dan_phap_ly") or {}
            for cb in td_pl.get("canh_bao_hieu_luc") or []:
                print(f"Cảnh báo hiệu lực: {cb}")
            return kq
        finally:
            tro_ly.rag.dong()

    if name == "trich_xuat":
        from vietnamese_ai.solutions.trich_xuat import TrichXuatThongMinh

        extractor = TrichXuatThongMinh()
        inp = args.input or args.query or ""
        loai = getattr(args, "type", "cccd")
        print(f"=== TRÍCH XUẤT THÔNG MINH [{loai.upper()}] ===")
        kq = extractor.trich_xuat_hoa_don(inp) if loai == "hoa_don" else extractor.trich_xuat_cccd(inp)
        for k, v in kq.items():
            if k != "van_ban_goc":
                print(f"  {k}: {v}")
        return kq

    if name == "cskh":
        from vietnamese_ai.solutions.cskh import TongDaiCSKH

        bot = TongDaiCSKH()
        if getattr(args, "voice", False):
            host = "127.0.0.1"
            port = 8765
            print("======================================================================")
            print("🎙️ TỔNG ĐÀI CSKH THOẠI THỜI GIAN THỰC (VOICEBOT WEBRTC) ĐANG CHẠY...")
            print("======================================================================")
            print(f"📍 WebSocket Voice Endpoint: ws://{host}:{port}")
            srv = bot.khoi_dong_may_chu_thoai(host=host, port=port, nen_chay_ngam=True)
            print(f"✅ Voicebot CSKH đang lắng nghe tại ws://{host}:{port}")
            return {"trang_thai": "dang_chay", "endpoint": f"ws://{host}:{port}", "server": srv}

        q = args.query or args.input or "Kiểm tra giúp tôi đơn hàng DH1001"
        print(f"=== TỔNG ĐÀI CSKH TỰ ĐỘNG ===\nKhách hàng: {q}\n")
        kq = bot.xu_ly_yeu_cau(q)
        print(f"Tổng đài: {kq['tra_loi']}")
        print(f"Ý định: {kq['y_dinh']}")
        return kq

    raise ValueError(f"Không hỗ trợ giải pháp: {args.name}")


def cmd_voice(args):
    """Khởi động máy chủ Voice AI thời gian thực (WebRTC / WebSocket RFC 6455)."""
    import time
    import webbrowser

    from vietnamese_ai.audio.webrtc_bridge import MayChuWebRTCVoice

    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 8765)
    sample_rate = getattr(args, "sample_rate", 16000)
    open_browser = getattr(args, "open_browser", False)

    ham_tra_loi = None
    cskh_obj = None
    che_do_str = "Trợ lý Thoại Mặc định (Rule-based Assistant)"

    if getattr(args, "cskh", False):
        from vietnamese_ai.solutions.cskh import TongDaiCSKH

        print("🎧 Khởi tạo Tổng đài CSKH Đa phương thức...")
        cskh_obj = TongDaiCSKH()
        che_do_str = "Tổng đài CSKH Tự động (TongDaiCSKH Voicebot)"
    elif getattr(args, "rag", None):
        from vietnamese_ai.rag.rag_pipeline import RAGPipeline

        print(f"📚 Nạp cơ sở tri thức RAG từ: {args.rag}")
        rag_p = Path(args.rag)
        if rag_p.suffix.lower() == ".vaidb":
            rag = RAGPipeline(
                backend="vaidb",
                duong_dan_vaidb=str(rag_p),
                che_do_nhung="onnx_viet",
                che_do_rerank="onnx_viet",
                che_do_hanh_chinh=True,
            )
        else:
            rag = RAGPipeline(che_do_nhung="onnx_viet", che_do_rerank="onnx_viet")
            if rag_p.is_dir():
                rag.them_thu_muc(rag_p)
            else:
                rag.them_tep(rag_p)

        def _voice_rag_reply(q: str) -> str:
            res = rag.hoi(q)
            return res.get("tra_loi", res.get("cau_tra_loi", "Tôi đã tra cứu nhưng không tìm thấy thông tin phù hợp."))

        ham_tra_loi = _voice_rag_reply
        che_do_str = f"RAG Tri Thức ({Path(args.rag).name})"
    elif getattr(args, "llm", False):
        from vietnamese_ai.llm.vietnamese_llm import VietnameseLLM

        model_name = getattr(args, "model", "vgpt2")
        print(f"🧠 Khởi tạo mô hình ngôn ngữ: {model_name}")
        llm = VietnameseLLM(model_name=model_name)

        def _voice_llm_reply(q: str) -> str:
            return llm.sinh_van_ban(q, do_dai_toi_da=64)

        ham_tra_loi = _voice_llm_reply
        che_do_str = f"Generative AI ({model_name})"

    print("======================================================================")
    print("🎙️ MÁY CHỦ VOICE AI THỜI GIAN THỰC ĐANG KHỞI ĐỘNG...")
    print("======================================================================")
    print(f"📍 WebSocket Endpoint: ws://{host}:{port} | {sample_rate} Hz | {che_do_str}")

    server = MayChuWebRTCVoice(
        host=host,
        port=port,
        tan_so_lay_mau=sample_rate,
        ham_tra_loi=ham_tra_loi,
        cskh=cskh_obj,
    )
    server.khoi_dong_chay_ngam()
    print(f"✅ Máy chủ Voice AI đang lắng nghe tại ws://{host}:{port}")

    if open_browser:
        ui_path = Path(__file__).resolve().parents[3] / "evonet_os" / "index.html"
        if ui_path.is_file():
            print(f"🌐 Đang mở giao diện EvoNet OS: {ui_path.as_uri()}")
            webbrowser.open(ui_path.as_uri())

    print("\nNhấn Ctrl+C để dừng máy chủ Voice AI.")
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        print("\nĐang dừng máy chủ Voice AI...")
        server.dung_lai()
        print("Đã dừng máy chủ Voice AI thành công.")
