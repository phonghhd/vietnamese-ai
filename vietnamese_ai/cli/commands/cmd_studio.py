"""Nhóm lệnh Studio, Web, Fine-Tuning, Remote GPU Flywheel, DPO & Benchmark (`web`, `studio`, `export-dpo`, `finetune`, `train-cloud`, `benchmark`)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

from vietnamese_ai.cli.commands.cmd_core import _tai_mo_hinh_an_toan

# Tiện ích re-export cho các lệnh MCP/Agent thuộc workbench Studio
from vietnamese_ai.cli.commands.cmd_mcp import (  # noqa: F401
    cmd_agent,
    cmd_connector,
    cmd_mcp_config,
    cmd_mcp_server,
)


def register_studio_parsers(subparsers: Any) -> None:
    """Đăng ký các subparser thuộc nhóm Studio, Chat, Fine-Tune, Remote GPU, Export DPO & Benchmark."""
    chat_parser = subparsers.add_parser("chat", help="Trò chuyện trực tiếp với mô hình kèm Tường lửa AI")
    chat_parser.add_argument("--model", default="vgpt2", help="Tên hoặc đường dẫn mô hình")
    chat_parser.add_argument(
        "--prompt",
        default=None,
        help="Câu hỏi đơn lẻ (bỏ trống để vào chế độ hội thoại tương tác)",
    )

    web_parser = subparsers.add_parser("web", help="Khởi động giao diện web no-code")
    web_parser.add_argument("--port", type=int, default=5000, help="Port (mặc định: 5000)")
    web_parser.add_argument("--host", default="0.0.0.0", help="Host (mặc định: 0.0.0.0)")

    studio_parser = subparsers.add_parser("studio", help="Khởi động Vietnamese AI Web Studio Dashboard")
    studio_parser.add_argument("--port", type=int, default=8080, help="Cổng máy chủ (mặc định: 8080)")
    studio_parser.add_argument("--host", default="0.0.0.0", help="Địa chỉ host (mặc định: 0.0.0.0)")
    studio_parser.add_argument("--vaidb", default=None, help="Đường dẫn tệp kho tri thức bền vững `.vaidb` (tùy chọn)")
    studio_parser.add_argument("--workspace-dir", default=None, help="Thư mục lưu SQLite Chat Workspace & `.vaidb` theo phòng ban")
    studio_parser.add_argument("--auth", action="store_true", help="Bật xác thực RBAC & nhật ký kiểm toán trên Studio Workspace")

    dpo_parser = subparsers.add_parser(
        "export-dpo",
        help="Xuất phản hồi Thumbs Up/Down từ Studio Workspace sang tập dữ liệu DPO JSONL đã ẩn PII",
    )
    dpo_parser.add_argument("--workspace-dir", required=True, help="Thư mục dữ liệu Workspace SQLite")
    dpo_parser.add_argument("--workspace", default=None, help="Lọc theo mã Workspace (tùy chọn)")
    dpo_parser.add_argument("--output", default="studio_dpo_feedback.jsonl", help="Đường dẫn tệp DPO JSONL xuất ra")
    dpo_parser.add_argument(
        "--filter-noise",
        action="store_true",
        help="Bật bộ lọc nhiễu cặp ưu tiên 6 tín hiệu (BoLocNhieuCapUuTien) trước khi xuất JSONL",
    )

    ft_parser = subparsers.add_parser("finetune", help="Tinh chỉnh (Fine-tune) LLM / Transformers với LoRA/DoRA")
    ft_parser.add_argument("--data", required=True, help="Đường dẫn file dữ liệu (.jsonl / .json)")
    ft_parser.add_argument("--model", default="vgpt2", help="Tên model (phobert, vit5-base, qwen3.8, gemma4, vgpt2)")
    ft_parser.add_argument("--task", default="sft", help="Nhiệm vụ (sft, dpo, grpo, rlhf, instruction, phan_loai, ner, qa)")
    ft_parser.add_argument("--epochs", type=int, default=3, help="Số vòng huấn luyện")
    ft_parser.add_argument("--rank", type=int, default=8, help="Rank của LoRA")
    ft_parser.add_argument("--output", default="outputs/finetuned", help="Thư mục lưu mô hình")

    tc_parser = subparsers.add_parser(
        "train-cloud",
        help="Tinh chỉnh GPU từ xa đa nhà cung cấp (Modal Serverless GPU, SSH GPU nội bộ, Local Subprocess) và kéo GGUF/LoRA về Edge",
    )
    tc_parser.add_argument("--data", default=None, help="Đường dẫn tệp dữ liệu (.jsonl / .json)")
    tc_parser.add_argument(
        "--from-workspace",
        default=None,
        help="Xuất thẳng phản hồi DPO đã ẩn PII từ thư mục Studio Workspace SQLite để đưa lên GPU tinh chỉnh",
    )
    tc_parser.add_argument("--workspace", default=None, help="Lọc mã Workspace khi dùng `--from-workspace`")
    tc_parser.add_argument(
        "--provider",
        default="modal",
        choices=["modal", "ssh", "local"],
        help="Nhà cung cấp GPU (modal, ssh, local — mặc định: modal)",
    )
    tc_parser.add_argument("--model", default="vgpt2", help="Tên mô hình gốc (VD: vgpt2, qwen2.5-1.5b, phobert)")
    tc_parser.add_argument("--task", default="sft", help="Nhiệm vụ tinh chỉnh (sft, dpo, grpo, instruction)")
    tc_parser.add_argument("--gpu", default="T4", help="Loại GPU (T4, L4, A10G, A100, H100, CPU)")
    tc_parser.add_argument("--epochs", type=int, default=3, help="Số vòng huấn luyện")
    tc_parser.add_argument("--rank", type=int, default=8, help="Rank của LoRA")
    tc_parser.add_argument("--quantization", default="q8_0", help="Mức lượng tử GGUF tải về (q4_0, q8_0, f16)")
    tc_parser.add_argument("--max-budget-usd", type=float, default=2.0, help="Trần ngân sách GPU tối đa (USD)")
    tc_parser.add_argument(
        "--eval-4-axis",
        action="store_true",
        help="Chấm hồi quy 4 trục (`CongKiemDinhMoHinh`) trước khi promote model sau khi tải artifact",
    )
    tc_parser.add_argument(
        "--allow-cloud",
        action="store_true",
        help="Xác nhận rõ ràng cho phép gửi dữ liệu đã ẩn PII lên GPU đám mây bên ngoài (Modal)",
    )
    tc_parser.add_argument(
        "--apply",
        action="store_true",
        help="Thực thi thật (mặc định chạy xem trước dry-run an toàn và xuất script)",
    )
    tc_parser.add_argument("--ssh-host", default="", help="Địa chỉ máy chủ GPU SSH (khi --provider ssh)")
    tc_parser.add_argument("--ssh-user", default=None, help="Tên người dùng SSH")
    tc_parser.add_argument("--ssh-port", type=int, default=22, help="Cổng SSH (mặc định: 22)")
    tc_parser.add_argument("--ssh-key", default=None, help="Đường dẫn khóa riêng SSH (.pem / id_ed25519)")
    tc_parser.add_argument("--output", default="vai_remote_jobs", help="Thư mục lưu tác vụ và artifact tải về")

    bench_parser = subparsers.add_parser(
        "benchmark",
        help="Đo kiểm hiệu năng, Ablation ViLegal-TempBench và so sánh đối đầu khoa học",
    )
    bench_parser.add_argument(
        "--suite",
        choices=("speed", "compare", "legal-temporal", "edge-systems", "align-safety"),
        default=None,
        help="Chọn bộ đo: 'speed', 'compare', 'legal-temporal', 'edge-systems' hoặc 'align-safety' (ViAlign-SafeBench)",
    )
    bench_parser.add_argument("--scale", type=int, default=20000, help="Số lượng vector cho suite edge-systems (mặc định: 20000)")
    bench_parser.add_argument("--dim", type=int, default=384, help="Số chiều vector cho suite edge-systems (mặc định: 384)")
    bench_parser.add_argument("--rounds", type=int, default=5, help="Số vòng lặp Continual Alignment cho suite align-safety (mặc định: 5)")
    bench_parser.add_argument("--compare", action="store_true", help="Chạy bộ đo lường tái lập lõi (cold-start, RAM thực, tách từ, Legal RAG 100 điều/35 QA)")
    bench_parser.add_argument("--quick", action="store_true", help="Chạy chế độ rút gọn nhanh cho CI")
    bench_parser.add_argument("--seed", type=int, default=42, help="Hạt giống tái lập kết quả (mặc định: 42)")
    bench_parser.add_argument("--latex", action="store_true", help="Xuất bảng số liệu định dạng LaTeX cho bài báo khoa học")
    bench_parser.add_argument(
        "--llm-provider",
        choices=("none", "gemini", "openai", "ollama"),
        default="none",
        help="Tùy chọn dùng LLM thật (gemini/openai/ollama) cho suite legal-temporal",
    )
    bench_parser.add_argument("--llm-model", default="", help="Tên mô hình LLM (mặc định: gemini-2.5-flash / gpt-4o-mini / qwen2.5:3b)")
    bench_parser.add_argument("--base-url", default="", help="URL API tùy chỉnh cho Ollama hoặc OpenAI-compatible")
    bench_parser.add_argument("--llm-delay", type=float, default=0.0, help="Độ trễ giữa các lần gọi API LLM (giây)")
    bench_parser.add_argument("--onnx-embedder", default="", help="Đường dẫn tệp .onnx INT8 thật cho bộ nhúng suite legal-temporal")
    bench_parser.add_argument("--onnx-reranker", default="", help="Đường dẫn tệp .onnx INT8 thật cho Cross-Encoder reranker suite legal-temporal")
    bench_parser.add_argument("--output", default=None, help="Đường dẫn tệp xuất báo cáo (.json, .md hoặc .tex)")


def cmd_chat(args):
    """Trò chuyện trực tiếp qua CLI được bảo vệ bởi `TuongLuaBaoVeFramework`."""
    from vietnamese_ai.security.llm_firewall import TuongLuaBaoVeFramework

    mo_hinh = _tai_mo_hinh_an_toan(getattr(args, "model", "vgpt2"))
    tuong_lua = TuongLuaBaoVeFramework(gioi_han_req_moi_phut=10000)

    def _tra_loi_mot_luot(cau_hoi: str) -> str:
        kq_fw = tuong_lua.kiem_tra_dau_vao(cau_hoi, client_id="cli_user")
        if not kq_fw["an_toan"]:
            return f"[Bị chặn bởi Tường lửa AI]: {kq_fw['ly_do']}"
        if hasattr(mo_hinh, "sinh_van_ban"):
            raw = str(mo_hinh.sinh_van_ban(cau_hoi, do_dai=32))
        elif hasattr(mo_hinh, "hoi"):
            r = mo_hinh.hoi(cau_hoi)
            raw = str(r.get("tra_loi", r) if isinstance(r, dict) else r)
        else:
            raw = str(mo_hinh)
        return tuong_lua.loc_dau_ra(raw)

    prompt_don = getattr(args, "prompt", None)
    if prompt_don is not None:
        tra_loi = _tra_loi_mot_luot(prompt_don)
        print(f"AI: {tra_loi}")
        return tra_loi

    print("Nhập câu hỏi (gõ 'thoat' hoặc 'exit' để kết thúc):")
    while True:
        try:
            cau = input("Bạn: ").strip()
        except EOFError:
            break
        if not cau or cau.lower() in ("thoat", "exit", "quit"):
            break
        print(f"AI: {_tra_loi_mot_luot(cau)}")
    return ""


def cmd_web(args):
    """Khởi động giao diện web no-code."""
    from vietnamese_ai.ui.web_app import UngDungWeb

    app = UngDungWeb(port=args.port, host=args.host)
    app.chay()


def cmd_studio(args):
    """Khởi động Vietnamese AI Web Studio Dashboard."""
    from vietnamese_ai.ui.studio_dashboard import StudioDashboard

    app = StudioDashboard(
        host=args.host,
        port=args.port,
        duong_dan_vaidb=getattr(args, "vaidb", None),
        thu_muc_workspace=getattr(args, "workspace_dir", None),
        bat_xac_thuc=bool(getattr(args, "auth", False)),
    )
    app.chay()


def cmd_export_dpo(args: Any) -> Any:
    """Xuất phản hồi người dùng từ Workspace sang tập huấn luyện DPO (`vai export-dpo`)."""
    from vietnamese_ai.ui.workspace_store import QuanLyPhienChatWorkspace

    ql = QuanLyPhienChatWorkspace(thu_muc_du_lieu=args.workspace_dir, bat_xac_thuc=False)
    try:
        loc_nhieu = bool(getattr(args, "filter_noise", False))
        kq = ql.xuat_tap_du_lieu_dpo(
            duong_dan_jsonl=args.output,
            ma_workspace=getattr(args, "workspace", None),
            an_pii=True,
            loc_nhieu=loc_nhieu,
        )
        suffix = ""
        if loc_nhieu and kq.get("bao_cao_loc_nhieu"):
            bc = kq["bao_cao_loc_nhieu"]
            suffix = f" [đã lọc nhiễu: giữ {bc['so_giu_lai']}/{bc['tong_dau_vao']}, cách ly {bc['so_cach_ly']}]"
        print(f"Đã xuất {kq['so_mau_dpo']} mẫu DPO sạch (đã ẩn PII){suffix} tại: {kq['duong_dan_jsonl']}")
        return kq
    finally:
        ql.dong()


def cmd_finetune(args):
    """Tinh chỉnh mô hình từ CLI."""
    import json

    from vietnamese_ai.fine_tuning.auto_finetuner import BoTinhChinhMoHinh

    data_path = Path(args.data)
    if not data_path.exists():
        print(f"Lỗi: Không tìm thấy file dữ liệu '{args.data}'")
        sys.exit(1)

    lines = data_path.read_text(encoding="utf-8").strip().splitlines()
    samples = [json.loads(line) for line in lines if line.strip()]
    tuner = BoTinhChinhMoHinh(
        mo_hinh=args.model,
        nhiem_vu=args.task,
        dung_lora=True,
        rank_lora=args.rank,
        che_do_offline=True,
    )
    kq = tuner.huan_luyen(samples, so_vong=args.epochs)
    tuner.luu(args.output)
    print(
        f"Đã fine-tune thành công ({args.epochs} epochs, loss_min={kq.get('train_loss_min', 0.0):.4f}) -> {args.output}"
    )


def cmd_train_cloud(args):
    """Tinh chỉnh GPU từ xa đa nhà cung cấp (`vai train-cloud`), hỗ trợ lấy trực tiếp tập DPO từ `--from-workspace`."""
    from vietnamese_ai.fine_tuning.remote_gpu import (
        BoDieuPhoiTinhChinhXa,
        CauHinhTinhChinhXa,
        NhaCungCapSSH,
    )

    data_source = getattr(args, "data", None)
    from_ws = getattr(args, "from_workspace", None)
    if not data_source and not from_ws:
        print("Lỗi: Cần truyền `--data <file.jsonl>` hoặc `--from-workspace <thu_muc_workspace>`.")
        sys.exit(1)

    dieu_phoi = BoDieuPhoiTinhChinhXa(thu_muc_lam_viec=args.output)
    task_name = str(getattr(args, "task", "sft"))
    if from_ws:
        kq_dpo = dieu_phoi.chuan_bi_du_lieu_tu_workspace(
            thu_muc_workspace=from_ws,
            ma_workspace=getattr(args, "workspace", None),
            an_pii=True,
        )
        data_source = kq_dpo["duong_dan_jsonl"]
        if task_name == "sft":
            task_name = "dpo"
        print(f"[WORKSPACE -> DPO] Đã xuất {kq_dpo['so_mau_dpo']} mẫu DPO sạch tại: {data_source}")

    if args.provider == "ssh" and getattr(args, "ssh_host", ""):
        dieu_phoi.dang_ky_nha_cung_cap(
            "ssh",
            NhaCungCapSSH(
                host=args.ssh_host,
                user=getattr(args, "ssh_user", None),
                port=int(getattr(args, "ssh_port", 22)),
                khoa_ssh=getattr(args, "ssh_key", None),
            ),
        )

    cfg = CauHinhTinhChinhXa(
        mo_hinh=args.model,
        nhiem_vu=task_name,
        loai_gpu=args.gpu,
        so_vong=args.epochs,
        rank_lora=args.rank,
        quantization=args.quantization,
        ngan_sach_toi_da_usd=float(getattr(args, "max_budget_usd", 2.0)),
        cho_phep_gui_cloud=bool(getattr(args, "allow_cloud", False)),
    )
    kq = dieu_phoi.chay_vong_lap_flywheel(
        nguon_du_lieu=data_source,
        ten_nha_cung_cap=args.provider,
        cau_hinh=cfg,
        chay_that=bool(getattr(args, "apply", False)),
        su_dung_eval_gate_4_truc=bool(getattr(args, "eval_4_axis", False)),
    )
    print(f"=== REMOTE GPU FLYWHEEL [{kq.nha_cung_cap.upper()}] ({kq.trang_thai}) ===")
    print(f"  Mã tác vụ:          {kq.ma_tac_vu}")
    if kq.bao_cao_an_ninh_du_lieu:
        an = kq.bao_cao_an_ninh_du_lieu
        print(
            f"  Làm sạch dữ liệu:   {an.get('so_mau_sau_lam_sach')}/{an.get('tong_mau_ban_dau')} mẫu hợp lệ "
            f"(đã ẩn PII: {an.get('so_mau_da_an_pii', 0)})"
        )
    if kq.bao_cao_chi_phi:
        cp = kq.bao_cao_chi_phi
        print(
            f"  Chi phí ước tính:   {cp.get('chi_phi_uoc_tinh_usd', 0.0)} USD "
            f"(~{int(cp.get('chi_phi_uoc_tinh_vnd', 0))} VNĐ | giới hạn {cp.get('ngan_sach_toi_da_usd')} USD)"
        )
    if kq.duong_dan_gguf:
        print(f"  GGUF tải về:        {kq.duong_dan_gguf}")
    if kq.duong_dan_script:
        print(f"  Script tác vụ:      {kq.duong_dan_script}")
    if kq.chi_tiet_loi:
        print(f"  Cảnh báo / Lỗi:     {kq.chi_tiet_loi}")
    return kq.to_dict()


def _luu_bao_cao_benchmark(out_file: Any, kq: Any, bao_cao: str, nhan: str) -> None:
    import json

    if not out_file:
        return
    p = Path(out_file)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(kq, indent=2, ensure_ascii=False), encoding="utf-8")
    else:
        p.write_text(bao_cao, encoding="utf-8")
    print(f"-> Đã lưu báo cáo {nhan} ra tệp: {out_file}")


def cmd_benchmark(args=None):
    """Đo kiểm tốc độ huấn luyện, chạy Ablation ViLegal-TempBench hoặc so sánh đối đầu khoa học."""
    suite_name = getattr(args, "suite", None) if args else None
    is_compare = (getattr(args, "compare", False) if args else False) or suite_name == "compare"
    is_latex = getattr(args, "latex", False) if args else False
    is_quick = getattr(args, "quick", False) if args else False
    seed = getattr(args, "seed", 42) if args else 42
    out_file = getattr(args, "output", None) if args else None

    if suite_name == "align-safety":
        from vietnamese_ai.benchmark.continual_alignment_benchmark import BoDanhGiaCanChinhAnToan

        n_rounds = int(getattr(args, "rounds", 5) or 5)
        print(f"Đang chạy bộ đánh giá Continual Alignment ViAlign-SafeBench ({n_rounds} vòng | quick={is_quick})...")
        align_bench = BoDanhGiaCanChinhAnToan()
        kq = align_bench.chay_ablation_da_vong(so_vong=n_rounds, nhanh=is_quick, seed=seed)
        bao_cao = align_bench.xuat_bang_latex(kq) if is_latex else align_bench.xuat_bao_cao_markdown(kq)
        print(bao_cao)
        _luu_bao_cao_benchmark(out_file, kq, bao_cao, "ViAlign-SafeBench")
        return kq

    if suite_name == "edge-systems":
        from vietnamese_ai.benchmark.edge_systems_benchmark import BoDanhGiaHeThongEdge

        n_vec = int(getattr(args, "scale", 20000) or 20000)
        dim_vec = int(getattr(args, "dim", 384) or 384)
        print(f"Đang chạy bộ đánh giá hệ thống Zero-GPU ViEdge-SysBench (N={n_vec:,}, D={dim_vec}, quick={is_quick})...")
        edge_bench = BoDanhGiaHeThongEdge()
        kq = edge_bench.chay_toan_dien(nhanh=is_quick, n_vectors=n_vec, dim=dim_vec, seed=seed)
        bao_cao = edge_bench.xuat_bang_latex(kq) if is_latex else edge_bench.xuat_bao_cao_markdown(kq)
        print(bao_cao)
        _luu_bao_cao_benchmark(out_file, kq, bao_cao, "ViEdge-SysBench")
        return kq

    if suite_name == "legal-temporal":
        from vietnamese_ai.benchmark.legal_temporal_benchmark import (
            BoDanhGiaLegalTemporalRAG,
            tao_ham_sinh_llm,
        )

        ham_llm = None
        ten_llm = "extractive-grounded"
        llm_provider = getattr(args, "llm_provider", "none") or "none"
        if llm_provider != "none":
            llm_model = getattr(args, "llm_model", "") or None
            ham_llm = tao_ham_sinh_llm(
                nha_cung_cap=llm_provider,
                model=llm_model,
                base_url=getattr(args, "base_url", "") or None,
                do_tre_giua_goi_giay=float(getattr(args, "llm_delay", 0.0) or 0.0),
            )
            ten_llm = f"{llm_provider}:{llm_model or 'default'}"

        onnx_emb = getattr(args, "onnx_embedder", "") or None
        onnx_rr = getattr(args, "onnx_reranker", "") or None
        print(f"Đang chạy bộ đánh giá khoa học ViLegal-TempBench v2 (6 cấu hình Ablation | Sinh: {ten_llm})...")
        bench = BoDanhGiaLegalTemporalRAG(
            ham_sinh_llm=ham_llm,
            ten_mo_hinh_llm=ten_llm,
            duong_dan_onnx_embed=onnx_emb,
            duong_dan_onnx_rerank=onnx_rr,
        )
        kq = bench.chay_ablation(nhanh=is_quick, seed=seed)
        bao_cao = bench.xuat_bang_latex(kq) if is_latex else bench.xuat_bao_cao_markdown(kq)
        print(bao_cao)
        _luu_bao_cao_benchmark(out_file, kq, bao_cao, "ViLegal-TempBench")
        return kq

    if is_compare:
        from vietnamese_ai.benchmark.comparative_benchmark import BoDoLuongDoiDau

        print("Đang thực hiện đo kiểm tái lập lõi Vietnamese AI (subprocess cold-start, VmRSS thực, Legal RAG 100 điều/35 QA)...")
        suite = BoDoLuongDoiDau()
        kq = suite.chay_benchmark_toan_dien()
        bao_cao = suite.xuat_bang_so_sanh_latex(kq) if is_latex else suite.xuat_bang_so_sanh_markdown(kq)
        print(bao_cao)
        if out_file:
            p = Path(out_file)
            p.parent.mkdir(parents=True, exist_ok=True)
            if p.suffix.lower() == ".json":
                suite.xuat_du_lieu_json(p)
            else:
                p.write_text(bao_cao, encoding="utf-8")
            print(f"-> Đã lưu báo cáo benchmark ra tệp: {out_file}")
        return kq

    from vietnamese_ai.fine_tuning.training_accelerator import BenchmarkTangToc

    kq_train = BenchmarkTangToc.do_toc_do_huan_luyen(so_mau=24, so_vong=2)
    kq_kv = BenchmarkTangToc.do_toc_do_suy_luan_kv_cache(do_dai_prompt=16, so_token_sinh=24)
    print("=== KẾT QUẢ BENCHMARK TĂNG TỐC THỰC TẾ ===")
    print(
        f"  [Huấn luyện] Gốc: {kq_train['tokens_moi_giay_goc']} tok/s -> "
        f"Tăng tốc: {kq_train['tokens_moi_giay_tang_toc']} tok/s "
        f"(Nhanh gấp {kq_train['he_so_tang_toc_train']}x)"
    )
    print(
        f"  [KV-Cache]   Không cache: {kq_kv['tokens_moi_giay_khong_cache']} tok/s -> "
        f"KV-Cache: {kq_kv['tokens_moi_giay_kv_cache']} tok/s "
        f"(Nhanh gấp {kq_kv['he_so_tang_toc_kv_cache']}x | Khớp tuyệt đối: {kq_kv['khop_dau_ra_tuyet_doi']})"
    )
    return {"train": kq_train, "kv_cache": kq_kv}
