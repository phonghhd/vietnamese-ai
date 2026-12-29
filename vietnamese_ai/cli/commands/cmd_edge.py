"""Nhóm lệnh Edge Zero-GPU, Model Hub, Serve, Export, Pack & Swarm (`pull`, `run`, `serve`, `export`, `pack`, `swarm`)."""

from __future__ import annotations

from typing import Any

from vietnamese_ai.cli.commands.cmd_core import _tai_mo_hinh_an_toan


def register_edge_parsers(subparsers: Any) -> None:
    """Đăng ký các subparser thuộc nhóm Edge Runtime, Model Hub, Serve, Export & Swarm."""
    serve_parser = subparsers.add_parser(
        "serve", help="Khởi động API server (tích hợp Tường lửa AI & OpenAI API)"
    )
    serve_parser.add_argument(
        "--model", required=True, help="Đường dẫn file mô hình hoặc tên LLM (VD: vgpt2)"
    )
    serve_parser.add_argument("--host", default="0.0.0.0", help="Host (mặc định: 0.0.0.0)")
    serve_parser.add_argument("--port", type=int, default=8080, help="Port (mặc định: 8080)")
    serve_parser.add_argument(
        "--backend",
        default="simple",
        choices=["simple", "fastapi"],
        help="Backend API server (`simple` zero-dependency hoặc `fastapi` hỗ trợ SSE Streaming, Tool Calling, /metrics)",
    )

    exp_parser = subparsers.add_parser("export", help="Xuất mô hình sang GGUF hoặc ONNX")
    exp_parser.add_argument("--model", default="vgpt2", help="Tên hoặc đường dẫn mô hình")
    exp_parser.add_argument("--format", default="gguf", choices=["gguf", "onnx"], help="Định dạng xuất")
    exp_parser.add_argument(
        "--quantization", default="q8_0", help="Kiểu lượng tử hóa GGUF (q8_0, q4_k_m, f16)"
    )
    exp_parser.add_argument("--output", required=True, help="Đường dẫn file xuất ra")

    pull_parser = subparsers.add_parser(
        "pull",
        help="Tải mô hình LLM GGUF, ONNX Embedding hoặc Vision ONNX (yunet-face, scrfd-2.5g, doclayout-yolo, vietocr-onnx) kèm kiểm tra SHA-256",
    )
    pull_parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="Tên mô hình (VD: qwen2.5-3b-q4, yunet-face, doclayout-yolo, vietocr-onnx, hf://org/repo/file.gguf)",
    )
    pull_parser.add_argument(
        "--list", action="store_true", help="Liệt kê danh mục mô hình tiếng Việt và đề xuất theo RAM máy"
    )
    pull_parser.add_argument(
        "--installed", action="store_true", help="Liệt kê các mô hình GGUF đã tải về máy"
    )
    pull_parser.add_argument("--remove", default=None, help="Xóa một mô hình GGUF đã tải khỏi bộ nhớ đệm")
    pull_parser.add_argument(
        "--quant", default="auto", help="Mức lượng tử hóa (auto, Q3_K_M, Q4_K_M, Q5_K_M, Q8_0)"
    )
    pull_parser.add_argument(
        "--dry-run", action="store_true", help="Xem trước URL, dung lượng và biến thể lượng tử mà không tải"
    )
    pull_parser.add_argument("--force", action="store_true", help="Tải lại kể cả khi mô hình đã tồn tại")
    pull_parser.add_argument(
        "--dir", default=None, help="Thư mục lưu mô hình tùy chỉnh (mặc định: ~/.cache/vietnamese-ai/models)"
    )
    pull_parser.add_argument("--sha256", default=None, help="Mã băm SHA-256 kỳ vọng để xác minh toàn vẹn")
    pull_parser.add_argument(
        "--hf-token", default=None, help="HuggingFace access token (tùy chọn cho repo riêng tư)"
    )

    run_parser = subparsers.add_parser(
        "run", help="Chạy suy luận CPU siêu tốc Zero-GPU (mmap GGUF, llama.cpp native, Tường lửa & RAG pháp lý)"
    )
    run_parser.add_argument(
        "model", help="Đường dẫn file .gguf hoặc bí danh mô hình đã tải (VD: qwen2.5-3b-q4, phogpt-4b, vgpt2)"
    )
    run_parser.add_argument("--prompt", "-p", default=None, help="Câu hỏi đơn lẻ cần suy luận")
    run_parser.add_argument("--chat", action="store_true", help="Vào chế độ đối thoại hội thoại tương tác trực tiếp")
    run_parser.add_argument("--threads", "-t", type=int, default=4, help="Số luồng CPU (mặc định: 4)")
    run_parser.add_argument("--bench", action="store_true", help="Hiển thị bảng thống kê hiệu năng chi tiết (T/s, TTFT, RAM)")
    run_parser.add_argument("--temp", type=float, default=0.7, help="Nhiệt độ ngẫu nhiên (mặc định: 0.7)")
    run_parser.add_argument("--max-tokens", type=int, default=128, help="Số token tối đa sinh ra")
    run_parser.add_argument(
        "--rag",
        default=None,
        help="Đường dẫn tệp (`.vaidb`/`.txt`/`.docx`/`.pdf`/`.json`) hoặc thư mục tri thức gắn kèm RAG",
    )
    run_parser.add_argument(
        "--admin", "--hanh-chinh", action="store_true", help="Bật chế độ RAG pháp lý/hành chính Việt Nam khi dùng --rag"
    )
    run_parser.add_argument("--native", action="store_true", help="Ưu tiên chạy trực tiếp qua llama-cpp-python / llama-cli nếu có")

    pack_parser = subparsers.add_parser(
        "pack", help="Tự động tạo gói Desktop 1-Click Offline (run_desktop.sh / .bat)"
    )
    pack_parser.add_argument("--output", "-o", default="vietnamese_ai_desktop", help="Thư mục xuất gói ứng dụng")
    pack_parser.add_argument("--mode", default="studio", choices=["studio", "chat"], help="Chế độ khởi chạy mặc định")
    pack_parser.add_argument("--port", type=int, default=8080, help="Cổng chạy Web Studio")
    pack_parser.add_argument("--threads", type=int, default=4, help="Số luồng CPU cấu hình")

    swarm_parser = subparsers.add_parser(
        "swarm", help="Suy luận bầy đàn phân tán trên CPU văn phòng (Pipeline Parallelism & Verifiable AI)"
    )
    swarm_parser.add_argument("--nodes", "-n", type=int, default=3, help="Số node CPU văn phòng tham gia (mặc định: 3)")
    swarm_parser.add_argument("--layers", "-l", type=int, default=6, help="Tổng số layer mô hình sharding (mặc định: 6)")
    swarm_parser.add_argument(
        "--prompt", "-p", default="Trí tuệ nhân tạo Việt Nam phát triển bền vững.", help="Câu prompt đầu vào"
    )
    swarm_parser.add_argument("--tokens", type=int, default=16, help="Số token tối đa cần sinh")
    swarm_parser.add_argument("--verify", action="store_true", default=True, help="Bật xác thực mật mã học Merkle Tree & zkML")
    swarm_parser.add_argument("--bench", action="store_true", help="Hiển thị bảng đo lường hiệu năng Swarm")
    swarm_parser.add_argument("--host", action="store_true", help="Khởi chạy máy chủ Master lắng nghe gia nhập cụm Swarm")
    swarm_parser.add_argument("--join", default=None, help="Gia nhập cụm máy chủ qua địa chỉ IP:PORT")
    swarm_parser.add_argument("--port", type=int, default=9999, help="Cổng TCP Socket lắng nghe (mặc định: 9999)")
    swarm_parser.add_argument("--pin", default=None, help="Mã PIN bảo mật xác thực cụm Zero-Trust")
    swarm_parser.add_argument("--tls-cert", default=None, help="Đường dẫn chứng chỉ TLS (.pem/.crt) cho Swarm TCP LAN")
    swarm_parser.add_argument("--tls-key", default=None, help="Đường dẫn khóa riêng TLS (.pem/.key) cho Swarm TCP LAN")
    swarm_parser.add_argument("--tls-ca", default=None, help="Đường dẫn chứng chỉ CA (.pem) cho TLS/mTLS Swarm")
    swarm_parser.add_argument("--mtls", action="store_true", help="Bắt buộc xác thực hai chiều mTLS (cần --tls-ca)")
    swarm_parser.add_argument("--fp16", action="store_true", help="Bật nén tensor Float16 giảm 50%% băng thông mạng LAN")
    swarm_parser.add_argument("--tailscale", action="store_true", help="Tự động phát hiện và liên kết qua mạng Tailscale")
    swarm_parser.add_argument(
        "--model", "--gguf", default=None, dest="gguf",
        help="Đường dẫn file GGUF để tự động phân mảnh trọng số vào các Node CPU",
    )
    swarm_parser.add_argument(
        "--orchestrator-port", type=int, default=None,
        help="Khởi động Cầu nối HTTP Orchestrator Master (NutCauNoiSwarm) trên cổng chỉ định (ví dụ: 8085)",
    )


def cmd_serve(args):
    """Khởi động API server từ CLI (hỗ trợ cả `simple` zero-dependency và `fastapi` SSE/Tools/Metrics)."""
    from vietnamese_ai.utils.logger import Logger

    logger = Logger("CLI-Serve")
    logger.info(f"Tải mô hình an toàn từ: {args.model}")

    mo_hinh = _tai_mo_hinh_an_toan(args.model)
    logger.info(f"Loại mô hình: {type(mo_hinh).__name__}")

    backend = getattr(args, "backend", "simple")
    if backend == "fastapi":
        from vietnamese_ai.api.fastapi_server import FastAPIServer

        server_fa = FastAPIServer(bo_xu_ly=mo_hinh, ten="VAI-FastAPI-Server")
        server_fa.chay(host=args.host, port=args.port)
        return server_fa

    from vietnamese_ai.api.server import ServerDonGian

    server = ServerDonGian(mo_hinh=mo_hinh, ten="VAI-Server", bat_tuong_lua=True)
    server.chay(host=args.host, port=args.port)
    return server


def cmd_export(args):
    """Xuất mô hình sang GGUF hoặc ONNX từ CLI."""
    from vietnamese_ai.fine_tuning.auto_finetuner import BoTinhChinhMoHinh

    tuner = BoTinhChinhMoHinh(mo_hinh=args.model, che_do_offline=True)
    if args.format == "gguf":
        res = tuner.xuat_gguf(args.output, quantization=args.quantization)
    else:
        res = tuner.xuat_onnx(args.output)
    print(f"Đã xuất mô hình ({args.format}) tại: {res.get('duong_dan', args.output)}")


def cmd_pull(args):
    """Xử lý lệnh `vai pull` (Quản lý tải mô hình GGUF/ONNX tiếng Việt tự chọn lượng tử theo RAM máy)."""
    from vietnamese_ai.edge.model_hub import QuanLyMoHinhEdge, do_ram_he_thong_gb

    hub = QuanLyMoHinhEdge(thu_muc_luu=getattr(args, "dir", None))
    ram_info = do_ram_he_thong_gb()

    if getattr(args, "remove", None):
        da_xoa = hub.xoa_mo_hinh(args.remove)
        print(
            f"Đã xóa mô hình '{args.remove}' khỏi bộ nhớ đệm."
            if da_xoa
            else f"Không tìm thấy mô hình '{args.remove}' trong bộ nhớ đệm."
        )
        return {"da_xoa": da_xoa, "mo_hinh": args.remove}

    if getattr(args, "installed", False):
        ds_cai = hub.danh_sach_da_tai()
        print(f"=== MÔ HÌNH GGUF ĐÃ TẢI ({hub.thu_muc_luu}) ===")
        if not ds_cai:
            print("  (Chưa có mô hình nào. Dùng: vai pull qwen2.5-3b-q4)")
        for item in ds_cai:
            mb = round(item.get("kich_thuoc_bytes", 0) / (1024 * 1024), 2)
            print(
                f"  * {item['khoa_mo_hinh']:<22s} {mb:>8.2f} MB | "
                f"HMAC: {'HỢP LỆ' if item.get('hmac_hop_le') else 'CẢNH BÁO'} | {item['duong_dan']}"
            )
        return ds_cai

    if getattr(args, "list", False) or not getattr(args, "model", None):
        goi_y = hub.goi_y_mo_hinh_theo_may()
        print(
            f"=== DANH MỤC MÔ HÌNH LLM TIẾNG VIỆT GGUF "
            f"(RAM khả dụng: {ram_info['ram_kha_dung_gb']} / {ram_info['tong_ram_gb']} GB | {ram_info['so_nhan_cpu']} CPU) ==="
        )
        for m in goi_y:
            trang_thai = "[ĐÃ TẢI]" if m["da_tai_cuc_bo"] else ("[PHÙ HỢP]" if m["phu_hop_may"] else "[NẶNG RAM]")
            print(
                f"  {trang_thai:<10s} {m['ma_mo_hinh']:<15s} | Đề xuất: {m['muc_luong_tu_de_xuat']:<6s} "
                f"(~{m['dung_luong_gb']:>4.2f} GB) - {m['ten_hien_thi']}"
            )
        ds_onnx = hub.danh_sach_mo_hinh_onnx()
        if ds_onnx:
            print("=== PRESET ONNX INT8 NGỮ NGHĨA / RERANKER TIẾNG VIỆT (KÈM TOKENIZER.JSON) ===")
            for o in ds_onnx:
                tt = "[ĐÃ TẢI]" if o["da_tai_cuc_bo"] else "[SẴN SÀNG]"
                print(
                    f"  {tt:<10s} {o['ma_mo_hinh']:<26s} | {o['loai']:<9s} (~{o['dung_luong_mb']:>5.0f} MB) - {o['ten_hien_thi']}"
                )
        ds_vis = hub.danh_sach_mo_hinh_thi_giac()
        if ds_vis:
            print("=== PRESET THỊ GIÁC MÁY TÍNH ONNX EDGE (ZERO-GPU • SHA-256 VERIFIED) ===")
            for v in ds_vis:
                tt = "[ĐÃ TẢI]" if v["da_tai_cuc_bo"] else "[SẴN SÀNG]"
                print(
                    f"  {tt:<10s} {v['ma_mo_hinh']:<20s} | {v['loai']:<15s} (~{v['dung_luong_mb']:>6.2f} MB) - {v['ten_hien_thi']}"
                )
        return goi_y

    kq = hub.tai_mo_hinh(
        ten_hoac_nguon=args.model,
        muc_luong_tu=getattr(args, "quant", "auto"),
        chay_that=not getattr(args, "dry_run", False),
        tai_lai=getattr(args, "force", False),
        sha256_mong_doi=getattr(args, "sha256", None),
        hf_token=getattr(args, "hf_token", None),
    )
    print(f"=== VAI PULL [{kq['khoa_mo_hinh']}] ({kq['trang_thai']}) ===")
    print(f"  Lý do chọn:   {kq.get('ly_do', '')}")
    print(f"  Nguồn URL:    {kq.get('url', '')}")
    print(f"  Lưu cục bộ:   {kq.get('duong_dan', '')}")
    if kq.get("sha256"):
        print(f"  SHA-256:      {kq['sha256']}")
    return kq


def cmd_run(args):
    """Xử lý lệnh `vai run` (Động cơ suy luận Edge Native Zero-GPU kèm Tường lửa & RAG pháp lý)."""
    from vietnamese_ai.edge.native_inference import DongCoSuyLuanEdge

    engine = DongCoSuyLuanEdge(
        duong_dan_mo_hinh=args.model,
        so_luong_thread=args.threads,
        nhiet_do=args.temp,
        do_dai_toi_da=args.max_tokens,
        uu_tien_native_c=bool(getattr(args, "native", False)),
    )

    rag_src = getattr(args, "rag", None)
    che_do_hc = bool(getattr(args, "admin", False))
    if rag_src:
        kq_nap = engine.nap_tai_lieu_rag(rag_src, che_do_hanh_chinh=che_do_hc)
        print(f"[RAG] Đã nạp {kq_nap['so_chunks']} phân đoạn từ '{rag_src}' (hành chính/pháp lý={che_do_hc}).")

    if args.chat:
        print("=== VIETNAMESE AI ZERO-GPU CHAT (CPU STREAMING) ===")
        print(
            f"Mô hình: {args.model} | Chế độ: {engine._che_do_suy_luan} | "
            f"CPU Threads: {args.threads} | Gõ 'exit' để thoát.\n"
        )
        while True:
            try:
                user_msg = input("Bạn: ").strip()
                if not user_msg:
                    continue
                if user_msg.lower() in ("exit", "quit", "thoat"):
                    print("Tạm biệt!")
                    break
                if rag_src:
                    kq_r = engine.hoi_kem_rag(user_msg, do_dai_toi_da=args.max_tokens, nhiet_do=args.temp)
                    print(f"\nAI: {kq_r['tra_loi']}\n")
                else:
                    print("\nAI: ", end="", flush=True)
                    for tok in engine.sinh_stream(user_msg):
                        print(tok, end="", flush=True)
                    print("\n")
            except (KeyboardInterrupt, EOFError):
                print("\nKết thúc phiên hội thoại.")
                break
        return None

    prompt = args.prompt or "Xin chào! Bạn có thể giới thiệu về khả năng của mình không?"
    print("=== ĐỘNG CƠ SUY LUẬN EDGE NATIVE (ZERO-GPU) ===")
    print(f"Mô hình: {args.model} | Chế độ: {engine._che_do_suy_luan} | Threads: {args.threads}\n")
    print(f"Prompt: {prompt}\n")

    if rag_src:
        kq_rag = engine.hoi_kem_rag(prompt, do_dai_toi_da=args.max_tokens, nhiet_do=args.temp)
        print("AI:\n" + kq_rag["tra_loi"])
        td = kq_rag.get("trich_dan_phap_ly")
        if td:
            if td.get("so_hieu_van_ban"):
                print(f"\nCăn cứ pháp lý: {', '.join(td['so_hieu_van_ban'])}")
            for cb in td.get("canh_bao_hieu_luc") or []:
                print(f"Cảnh báo hiệu lực: {cb}")
            dt = td.get("do_thi_tham_chieu") or {}
            hd_list = [x["so_hieu"] for x in dt.get("van_ban_huong_dan_con_hieu_luc") or []]
            if hd_list:
                print(f"Văn bản hướng dẫn thi hành còn hiệu lực: {', '.join(hd_list)}")
            tt_list = [x["so_hieu"] for x in dt.get("van_ban_thay_the_hien_hanh") or []]
            if tt_list:
                print(f"Văn bản thay thế hiện hành: {', '.join(tt_list)}")
        return kq_rag

    if args.bench:
        kq = engine.sinh_kem_thong_ke(prompt, do_dai_toi_da=args.max_tokens, nhiet_do=args.temp)
        print("AI:\n" + kq["van_ban"])
        print("\n" + "=" * 60)
        print("┌────────────────────────────────────────────────────────┐")
        print("│ BẢNG THỐNG KÊ HIỆU NĂNG EDGE NATIVE (CPU INTEL/AMD/ARM)│")
        print("├──────────────────────┬─────────────────────────────────┤")
        print(f"│ Tốc độ sinh văn bản  │ {kq['toc_do_token_giay']:>6.2f} tokens/giây             │")
        print(f"│ Độ trễ token đầu     │ {kq['ttft_ms']:>6.2f} ms (TTFT)                 │")
        print(f"│ Bộ nhớ RAM tiêu thụ  │ {kq['ram_su_dung_mb']:>6.2f} MB                        │")
        print(f"│ Tổng số tokens sinh  │ {kq['so_token']:>6d} tokens                     │")
        print(f"│ Thời gian thực thi   │ {kq['thoi_gian_giay']:>6.3f} giây                       │")
        print(f"│ Bảo vệ Tường lửa     │ {'AN TOÀN' if kq['an_toan'] else 'BỊ CHẶN':>12s}                    │")
        print("└──────────────────────┴─────────────────────────────────┘")
        return kq

    print("AI: ", end="", flush=True)
    full_tokens = []
    for tok in engine.sinh_stream(prompt, do_dai_toi_da=args.max_tokens, nhiet_do=args.temp):
        print(tok, end="", flush=True)
        full_tokens.append(tok)
    print("\n")
    return "".join(full_tokens)


def cmd_pack(args):
    """Xử lý lệnh `vai pack` (Đóng gói Desktop 1-Click)."""
    from vietnamese_ai.portable.desktop_packager import GoiDocLapDesktop

    packager = GoiDocLapDesktop()
    out_dir = getattr(args, "output", "vietnamese_ai_desktop")
    mode = getattr(args, "mode", "studio")
    port = getattr(args, "port", 8080)
    threads = getattr(args, "threads", 4)

    print("=== ĐÓNG GÓI 1-CLICK DESKTOP OFFLINE STANDALONE ===")
    print(f"Thư mục xuất : {out_dir}")
    print(f"Chế độ chạy  : {mode.upper()}")
    print(f"Cổng máy chủ : {port}")
    print(f"CPU Threads  : {threads}\n")

    res = packager.dong_goi_desktop(out_dir, che_do=mode, port=port, so_thread=threads)
    print("Đóng gói thành công!")
    print(f"  * Script Linux/macOS : {res['file_sh']}")
    print(f"  * Script Windows     : {res['file_bat']}")
    print(f"  * Tệp cấu hình       : {res['file_cfg']}")
    print(f"  * Hướng dẫn sử dụng  : {res['file_readme']}")
    print("\nNgười dùng chỉ cần nhấp đúp file run_desktop.sh (hoặc .bat) để khởi chạy!")
    return res


def cmd_swarm(args):
    """Xử lý lệnh `vai swarm` (Suy luận bầy đàn phân tán trên CPU văn phòng)."""
    import time

    import numpy as np

    if getattr(args, "host", False):
        from vietnamese_ai.edge.swarm_auth import phat_hien_ip_tailscale, tao_ma_pin_ngau_nhien
        from vietnamese_ai.edge.swarm_inference import NutSwarmCPU, tao_ssl_context_server

        ip_ts = phat_hien_ip_tailscale() if getattr(args, "tailscale", False) else None
        host = "0.0.0.0"
        port = getattr(args, "port", 9999)
        pin = getattr(args, "pin", None) or tao_ma_pin_ngau_nhien(6)
        tls_cert = getattr(args, "tls_cert", None)
        tls_key = getattr(args, "tls_key", None)
        tls_ca = getattr(args, "tls_ca", None)
        use_mtls = bool(getattr(args, "mtls", False))
        ssl_ctx = (
            tao_ssl_context_server(
                certfile=tls_cert, keyfile=tls_key, cafile=tls_ca, yeu_cau_mtls=use_mtls
            )
            if (tls_cert and tls_key)
            else None
        )
        print("======================================================================")
        print("🌐 MÁY CHỦ CỤM SWARM CPU (MASTER NODE) ĐANG KHỞI ĐỘNG...")
        print("======================================================================")
        print(f"📍 IP Tailscale WireGuard: {ip_ts}:{port}" if ip_ts else f"📍 Lắng nghe trên mọi mạng: 0.0.0.0:{port}")
        print(f"🔑 Mã PIN bảo mật Zero-Trust: {pin}")
        if ssl_ctx is not None:
            print(f"🔒 Mã hóa kênh truyền: {'mTLS 2 chiều (TLS 1.2+)' if use_mtls else 'TLS 1.2+'}")
        join_ip = ip_ts if ip_ts else "127.0.0.1"
        print(f"\n⚡ Đang chờ các máy worker gia nhập cụm...\n👉 vietnamese-ai swarm --join {join_ip}:{port} --pin {pin}\n")

        server = NutSwarmCPU(node_id="master_server", dai_layer=(0, 4), ma_pin=pin, ssl_context=ssl_ctx)
        server.khoi_dong_server_lan(host=host, port=port, ma_pin=pin, ssl_context=ssl_ctx)
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("\nĐang dừng máy chủ Swarm...")
            server.dung_server_lan()
        return None

    endpoint = getattr(args, "join", None)
    if endpoint:
        from vietnamese_ai.edge.swarm_inference import NutSwarmCPU, tao_ssl_context_client

        pin = getattr(args, "pin", None)
        if not pin:
            print("⚠️ Cảnh báo: Bạn chưa chỉ định --pin. Bắt tay xác thực có thể bị máy chủ từ chối.")
        tls_cert = getattr(args, "tls_cert", None)
        tls_key = getattr(args, "tls_key", None)
        tls_ca = getattr(args, "tls_ca", None)
        use_mtls = bool(getattr(args, "mtls", False))
        ssl_ctx_client = (
            tao_ssl_context_client(
                cafile=tls_ca, certfile=tls_cert, keyfile=tls_key, kiem_tra_hostname=False
            )
            if (tls_ca or (tls_cert and tls_key) or use_mtls)
            else None
        )
        print(f"🔍 Đang kiểm tra kết nối tới cụm Swarm tại {endpoint}...")
        worker = NutSwarmCPU(
            node_id="worker_cli",
            dai_layer=(0, 4),
            endpoint_url=endpoint,
            che_do="mang_vat_ly_lan",
            ma_pin=pin,
            nen_fp16=getattr(args, "fp16", False),
            ssl_context=ssl_ctx_client,
        )
        x_dummy = np.ones((1, 128), dtype=np.float32)
        try:
            _, proof = worker.thuc_thi_layer(x_dummy, tao_proof=True)
            print("✅ Bắt tay xác thực và kết nối thành công tới cụm Swarm!")
            print("  * Trạng thái xác thực: ĐÃ ĐƯỢC CẤP PHÉP")
            if getattr(args, "fp16", False):
                print("  * Nén tensor FP16: BẬT (Tiết kiệm 50% băng thông)")
            if proof and "proof_zk" in proof:
                print(f"  * Bằng chứng Verifiable AI: {proof['proof_zk'][:32]}...")
            print(f"  * Độ trễ kết nối mạng: {worker.thoi_gian_mang_gan_nhat_ms:.2f}ms")
        except PermissionError as e:
            print(f"❌ Xác thực thất bại: {e}")
        except Exception as e:
            print(f"❌ Không thể kết nối tới {endpoint}: {e}")
        return None

    from vietnamese_ai.edge.swarm_inference import DieuPhoiSwarmCPU

    so_node = getattr(args, "nodes", 3)
    tong_so_layer = getattr(args, "layers", 6)
    prompt = getattr(args, "prompt", "Trí tuệ nhân tạo Việt Nam")
    so_token = getattr(args, "tokens", 16)
    xac_thuc = getattr(args, "verify", True)
    bench = getattr(args, "bench", False)
    nen_fp16 = getattr(args, "fp16", False)

    print("=== SUY LUẬN BẦY ĐÀN PHÂN TÁN TRÊN CPU (SWARM PIPELINE PARALLELISM) ===")
    print(f"  * Số node CPU tham gia: {so_node} | Tổng số layer: {tong_so_layer}")
    print(f"  * Nén tensor FP16:     {'BẬT (Float16)' if nen_fp16 else 'TẮT (Float32)'}")
    print(f"  * Xác thực Verifiable: {'BẬT (Merkle Tree & zkML)' if xac_thuc else 'TẮT'}")
    print(f"  * Prompt:              \"{prompt}\"\n")

    orchestrator = DieuPhoiSwarmCPU(
        tong_so_layer=tong_so_layer, bat_xac_thuc_mat_ma=xac_thuc, nen_fp16=nen_fp16
    )
    orchestrator.khoi_tao_cum_gia_lap(so_node=so_node, so_core_moi_node=4)

    gguf_path = getattr(args, "gguf", None)
    if gguf_path:
        print(f"📦 Đang nạp và phân mảnh mô hình GGUF từ '{gguf_path}'...")
        kq_pm = orchestrator.phan_manh_mo_hinh_gguf(gguf_path)
        print(
            f"✅ Đã phân mảnh thành công {kq_pm.get('tong_so_tensors', 0)} tensors "
            f"vào {len(orchestrator.danh_sach_node)} nodes."
        )

    thong_tin_cum = orchestrator.lay_trang_thai_cum()
    print("Phân bổ Layer trên các Node CPU:")
    for n in thong_tin_cum["danh_sach_node"]:
        print(
            f"  Node [{n['node_id']}]: Layer {n['dai_layer'][0]} -> {n['dai_layer'][1]} "
            f"({n['so_core_cpu']} cores, {n['ram_mb']}MB RAM)"
        )

    print("\nAI (Swarm Streaming): ", end="", flush=True)
    tokens = []
    t0 = time.perf_counter()
    for tok in orchestrator.sinh_stream(prompt, do_dai_toi_da=so_token):
        print(tok, end="", flush=True)
        tokens.append(tok)
    thoi_gian = time.perf_counter() - t0
    van_ban = "".join(tokens)
    print("\n")

    if bench:
        toc_do = len(tokens) / thoi_gian if thoi_gian > 0 else 0
        print(
            f"Swarm Stats: nodes={so_node} | tokens={len(tokens)} | "
            f"time={thoi_gian:.3f}s | speed={toc_do:.2f} tok/s | verify={xac_thuc}"
        )

    orch_port = getattr(args, "orchestrator_port", None)
    if orch_port:
        from vietnamese_ai.orchestrator.swarm_bridge import NutCauNoiSwarm

        bridge = NutCauNoiSwarm(swarm=orchestrator, port=orch_port)
        print(f"🚀 CẦU NỐI HTTP ORCHESTRATOR ĐANG CHẠY TẠI http://127.0.0.1:{orch_port}")
        try:
            bridge.chay()
        except KeyboardInterrupt:
            print("\nĐang tắt Cầu nối HTTP Orchestrator...")
            bridge.dung()
        return {"van_ban": van_ban, "so_token": len(tokens), "so_node": so_node, "bridge_port": orch_port}

    return {"van_ban": van_ban, "so_token": len(tokens), "so_node": so_node}
