"""Nhóm lệnh Tác tử, MCP Server & Kênh Kết Nối (`agent`, `mcp-config`, `mcp-server`, `connector`)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List


def register_mcp_parsers(subparsers: Any) -> None:
    """Đăng ký các subparser thuộc nhóm Agent, MCP & Channel Connectors."""
    agent_parser = subparsers.add_parser(
        "agent", help="Tác tử tự hành cao cấp (Nghiên cứu sâu & Tự sửa mã nguồn)"
    )
    agent_subs = agent_parser.add_subparsers(dest="subagent", help="Loại tác tử")

    res_parser = agent_subs.add_parser(
        "research", help="Tác tử nghiên cứu tự hành đa bước (TacTuNghienCuuSau)"
    )
    res_parser.add_argument("query", help="Chủ đề hoặc câu hỏi cần nghiên cứu sâu")
    res_parser.add_argument("--output", "-o", default=None, help="Đường dẫn file markdown xuất báo cáo")
    res_parser.add_argument("--steps", type=int, default=5, help="Số bước thu thập tối đa")

    code_parser = agent_subs.add_parser(
        "code", help="Tác tử lập trình TDD tự chạy test & sửa lỗi (TacTuLapTrinhTuSua)"
    )
    code_parser.add_argument("prompt", help="Yêu cầu lập trình")
    code_parser.add_argument("--output", "-o", default=None, help="Đường dẫn lưu mã nguồn đã kiểm thử")
    code_parser.add_argument("--max-retries", type=int, default=3, help="Số lần tự sửa tối đa")

    mcp_parser = subparsers.add_parser(
        "mcp-server",
        help="Khởi chạy MCP Server chuẩn stdio/SSE cắm trực tiếp vào Cursor, VS Code & Claude Desktop",
    )
    mcp_parser.add_argument("--transport", default="stdio", choices=["stdio", "sse"], help="Giao vận MCP (stdio hoặc sse)")
    mcp_parser.add_argument("--host", default="127.0.0.1", help="Host cho chế độ SSE (mặc định: 127.0.0.1)")
    mcp_parser.add_argument("--port", type=int, default=8090, help="Cổng cho chế độ SSE (mặc định: 8090)")
    mcp_parser.add_argument("--vaidb", default=None, help="Đường dẫn tệp kho tri thức `.vaidb` gắn cho MCP tools")
    mcp_parser.add_argument("--plugin-dir", default=None, help="Thư mục V-Plugin 2.0 tự động nạp thêm vào MCP Server")
    mcp_parser.add_argument(
        "--extended-tools",
        action="store_true",
        help="Bật thêm các công cụ MCP chuyên sâu (Point-in-Time Điều luật, Viterbi NLP, HNSW .vaidb)",
    )
    mcp_parser.add_argument(
        "--temporal-legal-tools",
        action="store_true",
        help="Bật thêm 2 công cụ MCP ViLegal-TemporalRAG (tra_cuu_phap_ly_thoi_gian & kiem_chung_trich_dan_phap_ly)",
    )
    mcp_parser.add_argument(
        "--print-config",
        default=None,
        choices=["cursor", "claude", "vscode", "antigravity"],
        help="In cấu hình JSON mẫu để dán trực tiếp vào Cursor / Claude Desktop / VS Code / Antigravity rồi thoát",
    )

    mcp_cfg_parser = subparsers.add_parser(
        "mcp-config",
        help="Sinh cấu hình JSON MCP 1-click cho Cursor, Claude Desktop, VS Code hoặc Antigravity",
    )
    mcp_cfg_parser.add_argument(
        "--client",
        default="cursor",
        choices=["cursor", "claude", "vscode", "antigravity"],
        help="Ứng dụng IDE / AI client đích (mặc định: cursor)",
    )
    mcp_cfg_parser.add_argument("--kb", "--vaidb", dest="kb", default=None, help="Đường dẫn tệp kho tri thức `.vaidb` gắn cho MCP")
    mcp_cfg_parser.add_argument("--transport", default="stdio", choices=["stdio", "sse"], help="Giao vận MCP (stdio hoặc sse)")
    mcp_cfg_parser.add_argument("--host", default="127.0.0.1", help="Host khi dùng transport SSE (mặc định: 127.0.0.1)")
    mcp_cfg_parser.add_argument("--port", type=int, default=8090, help="Cổng khi dùng transport SSE (mặc định: 8090)")
    mcp_cfg_parser.add_argument(
        "--extended-tools", action="store_true", help="Bật thêm bộ công cụ MCP mở rộng (Point-in-Time, Viterbi, HNSW)"
    )
    mcp_cfg_parser.add_argument(
        "--no-temporal-legal-tools",
        action="store_true",
        help="Tắt 2 công cụ ViLegal-TemporalRAG mặc định trong cấu hình sinh ra",
    )
    mcp_cfg_parser.add_argument("--write", default=None, help="Ghi trực tiếp (hoặc gộp an toàn) vào tệp cấu hình JSON đích")

    conn_parser = subparsers.add_parser(
        "connector",
        help="Khởi động Webhook Server kết nối Zalo OA & Telegram Bot với Trợ lý Pháp lý / CSKH",
    )
    conn_parser.add_argument("channel", choices=["zalo", "telegram", "both"], help="Kênh kết nối cần chạy")
    conn_parser.add_argument("--solution", default="phap-ly", choices=["phap-ly", "cskh"], help="Bộ xử lý AI gắn vào kênh")
    conn_parser.add_argument("--host", default="0.0.0.0", help="Host lắng nghe Webhook")
    conn_parser.add_argument("--port", type=int, default=8095, help="Cổng lắng nghe Webhook (mặc định: 8095)")
    conn_parser.add_argument("--vaidb", default=None, help="Đường dẫn tệp `.vaidb` (khi dùng giải pháp pháp lý)")
    conn_parser.add_argument("--workspace-dir", default=None, help="Thư mục SQLite Workspace để lưu bền vững lịch sử chat & gom DPO")
    conn_parser.add_argument("--dry-run", action="store_true", help="Chỉ in cấu hình endpoint và trạng thái mà không mở socket chặn")


def cmd_agent(args):
    """Xử lý lệnh `vai agent` (research | code)."""
    subagent = getattr(args, "subagent", None)
    if subagent == "research":
        from vietnamese_ai.agents.deep_research import TacTuNghienCuuSau

        print("=== TÁC TỬ NGHIÊN CỨU SÂU TIẾNG VIỆT ===")
        print(f"Đề tài: {args.query}\n")
        agent = TacTuNghienCuuSau(buoc_thu_thap_toi_da=args.steps)
        kq = agent.nghien_cuu(args.query, tep_xuat=args.output)
        print(f"Hoàn thành nghiên cứu! Điểm kiểm chứng: {kq.get('diem_kiem_chung', 1.0):.2f}")
        print(f"Số bằng chứng thu thập: {len(kq.get('bang_chung', []))}")
        if args.output:
            print(f"Báo cáo Markdown đã được lưu tại: {args.output}")
        else:
            print("\n--- BÁO CÁO TÓM TẮT ---")
            lines = kq.get("bao_cao_cuoi", "").split("\n")[:15]
            print("\n".join(lines) + ("\n..." if len(lines) >= 15 else ""))
        return kq

    if subagent == "code":
        from vietnamese_ai.agents.code_healing import TacTuLapTrinhTuSua

        print("=== TÁC TỬ LẬP TRÌNH TỰ SỬA MÃ (TDD SELF-HEALING) ===")
        print(f"Yêu cầu: {args.prompt}\n")
        agent = TacTuLapTrinhTuSua(so_lan_thu_lai_toi_da=args.max_retries)
        kq = agent.lap_trinh_va_tu_sua(args.prompt)
        print(f"Trạng thái: {'THÀNH CÔNG' if kq.get('thanh_cong') else 'CẦN KIỂM TRA THÊM'}")
        print(f"Số chu kỳ tự sửa: {kq.get('so_chu_ky', 1)}")
        if args.output and kq.get("ma_nguon"):
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(kq["ma_nguon"])
            print(f"Mã nguồn đã được lưu tại: {args.output}")
        else:
            print("\n--- MÃ NGUỒN HOÀN THIỆN ---")
            print(kq.get("ma_nguon", ""))
        return kq

    print("Vui lòng chọn loại tác tử: vai agent research ... hoặc vai agent code ...")
    return None


def cmd_mcp_config(args: Any) -> Dict[str, Any]:
    """Sinh hoặc ghi tệp cấu hình MCP 1-click cho Cursor, Claude Desktop, VS Code hoặc Antigravity (`vai mcp-config`)."""
    import json

    from vietnamese_ai.agents.mcp_transport import MayChuMCPThucTe

    client = str(getattr(args, "client", "cursor") or "cursor").strip().lower()
    kb_path = getattr(args, "kb", None)
    transport = str(getattr(args, "transport", "stdio") or "stdio").strip().lower()
    host = str(getattr(args, "host", "127.0.0.1") or "127.0.0.1")
    port = int(getattr(args, "port", 8090) or 8090)
    ext_tools = bool(getattr(args, "extended_tools", False))
    temp_tools = not bool(getattr(args, "no_temporal_legal_tools", False))

    cfg = MayChuMCPThucTe.xuat_cau_hinh_ide(
        ten_ide=client,
        duong_dan_vaidb=kb_path,
        giao_van=transport,
        host=host,
        port=port,
        bat_cong_cu_mo_rong=ext_tools,
        bat_cong_cu_phap_ly_thoi_gian=temp_tools,
    )

    write_path = getattr(args, "write", None)
    if write_path:
        dich = Path(write_path)
        dich.parent.mkdir(parents=True, exist_ok=True)
        hien_co: Dict[str, Any] = {}
        if dich.is_file():
            try:
                loaded = json.loads(dich.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    hien_co = loaded
            except Exception:
                hien_co = {}
        khoa_goc = "servers" if client == "vscode" else "mcpServers"
        nhom = hien_co.get(khoa_goc)
        if not isinstance(nhom, dict):
            nhom = {}
        nhom.update(cfg[khoa_goc])
        hien_co[khoa_goc] = nhom
        dich.write_text(json.dumps(hien_co, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"Đã ghi cấu hình MCP ({client}) vào: {dich}")
        return hien_co

    print(json.dumps(cfg, ensure_ascii=False, indent=2))
    return cfg


def cmd_mcp_server(args: Any) -> Any:
    """Khởi chạy máy chủ MCP chuẩn stdio/SSE hoặc in cấu hình IDE (`vai mcp-server`)."""
    import json

    from vietnamese_ai.agents.mcp_transport import MayChuMCPThucTe

    print_cfg = getattr(args, "print_config", None)
    vaidb = getattr(args, "vaidb", None)
    if print_cfg:
        cfg = MayChuMCPThucTe.xuat_cau_hinh_ide(ten_ide=print_cfg, duong_dan_vaidb=vaidb)
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return cfg

    quan_ly_plugin = None
    plugin_dir = getattr(args, "plugin_dir", None)
    if plugin_dir:
        from vietnamese_ai.plugin.plugin_manager import QuanLyPlugin

        quan_ly_plugin = QuanLyPlugin()
        p_dir = Path(plugin_dir)
        if p_dir.is_dir():
            for py_f in sorted(p_dir.glob("*.py")):
                if not py_f.name.startswith("__"):
                    try:
                        quan_ly_plugin.nap_plugin(str(py_f))
                    except Exception:
                        pass

    server = MayChuMCPThucTe(
        duong_dan_vaidb=vaidb,
        quan_ly_plugin=quan_ly_plugin,
        bat_cong_cu_mo_rong=bool(getattr(args, "extended_tools", False)),
        bat_cong_cu_phap_ly_thoi_gian=bool(getattr(args, "temporal_legal_tools", False)),
    )
    try:
        if getattr(args, "transport", "stdio") == "sse":
            server.chay_sse(host=getattr(args, "host", "127.0.0.1"), port=int(getattr(args, "port", 8090)))
        else:
            server.chay_stdio()
    finally:
        server.dong()
    return {"trang_thai": "da_dung"}


def cmd_connector(args: Any) -> Any:
    """Khởi động Webhook Server cho Zalo OA / Telegram Bot (`vai connector <zalo|telegram|both>`)."""
    import os

    from vietnamese_ai.connectors.telegram_bot import KetNoiTelegram
    from vietnamese_ai.connectors.webhook_server import MayChuWebhookKenh
    from vietnamese_ai.connectors.zalo_oa import KetNoiZaloOA

    sol = getattr(args, "solution", "phap-ly")
    if sol == "cskh":
        from vietnamese_ai.solutions.cskh import TongDaiCSKH

        handler: Any = TongDaiCSKH()
    else:
        from vietnamese_ai.solutions.phap_ly import TroLyPhapLy

        handler = TroLyPhapLy(
            nap_kho_mo=True,
            duong_dan_vaidb=getattr(args, "vaidb", None),
            dung_onnx_semantic=True,
        )

    ws_dir = getattr(args, "workspace_dir", None)
    ql_ws = None
    if ws_dir:
        from vietnamese_ai.ui.workspace_store import QuanLyPhienChatWorkspace

        ql_ws = QuanLyPhienChatWorkspace(thu_muc_du_lieu=ws_dir, bat_xac_thuc=False)

    channel = getattr(args, "channel", "both")
    zalo = (
        KetNoiZaloOA(
            bo_xu_ly=handler,
            app_id=os.environ.get("ZALO_APP_ID", ""),
            oa_secret_key=os.environ.get("ZALO_OA_SECRET", ""),
            access_token=os.environ.get("ZALO_OA_ACCESS_TOKEN", ""),
            che_do_gui_that=bool(os.environ.get("ZALO_OA_ACCESS_TOKEN")),
            quan_ly_workspace=ql_ws,
        )
        if channel in ("zalo", "both")
        else None
    )
    telegram = (
        KetNoiTelegram(
            bo_xu_ly=handler,
            bot_token=os.environ.get("TELEGRAM_BOT_TOKEN", ""),
            webhook_secret=os.environ.get("TELEGRAM_WEBHOOK_SECRET", ""),
            che_do_gui_that=bool(os.environ.get("TELEGRAM_BOT_TOKEN")),
            quan_ly_workspace=ql_ws,
        )
        if channel in ("telegram", "both")
        else None
    )

    host = getattr(args, "host", "0.0.0.0")
    port = int(getattr(args, "port", 8095))
    endpoints: List[str] = [
        *(["/webhook/zalo"] if zalo is not None else []),
        *(["/webhook/telegram"] if telegram is not None else []),
        "/health",
    ]
    info: Dict[str, Any] = {
        "kenh": channel,
        "giai_phap": sol,
        "host": host,
        "port": port,
        "endpoints": endpoints,
        "workspace_dir": ws_dir,
    }
    if getattr(args, "dry_run", False):
        print(f"=== [DRY-RUN] VIETNAMESE AI CONNECTOR ({channel.upper()}) ===")
        print(f"  Giải pháp gắn kết: {sol} | Endpoints: {', '.join(endpoints)}")
        if ql_ws is not None:
            ql_ws.dong()
        return info

    srv = MayChuWebhookKenh(ket_noi_zalo=zalo, ket_noi_telegram=telegram, host=host, port=port)
    try:
        srv.chay()
    finally:
        if ql_ws is not None:
            ql_ws.dong()
    return info
