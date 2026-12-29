"""Nhóm lệnh RAG, `.vaidb`, Pháp lý & Tách từ tiếng Việt (`rag`, `pull-kb`, `legal-graph`, `legal-ingest`, `legal-ask`, `contract-review`, `tokenize`)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional


def register_rag_parsers(subparsers: Any) -> None:
    """Đăng ký các subparser thuộc nhóm RAG, Legal & Vietnamese Tokenization."""
    rag_parser = subparsers.add_parser(
        "rag", help="Truy vấn cơ sở tri thức RAG đa định dạng & kho bền vững .vaidb"
    )
    rag_parser.add_argument(
        "--docs",
        default=None,
        help="Đường dẫn tệp (.txt/.md/.docx/.pdf/.png/.json/.jsonl) hoặc thư mục tài liệu",
    )
    rag_parser.add_argument("--query", default=None, help="Câu hỏi cần truy vấn")
    rag_parser.add_argument(
        "--db",
        default=None,
        help="Đường dẫn tệp kho tri thức bền vững `.vaidb` (SQLite + FTS5 + Vector)",
    )
    rag_parser.add_argument(
        "--build-hnsw",
        action="store_true",
        help="Xây dựng và lưu bền vững đồ thị chỉ mục HNSW bên trong tệp `.vaidb`",
    )
    rag_parser.add_argument(
        "--semantic-onnx",
        action="store_true",
        help="Dùng Bộ nhúng & Reranker ngữ nghĩa đồng nghĩa tiếng Việt / ONNX INT8 CPU",
    )
    rag_parser.add_argument(
        "--admin",
        "--hanh-chinh",
        action="store_true",
        help="Kích hoạt chế độ tối ưu hóa văn bản hành chính, hiệu lực & đồ thị tham chiếu pháp luật Việt Nam",
    )

    tok_parser = subparsers.add_parser(
        "tokenize",
        help="Tách từ và chuẩn hóa văn bản tiếng Việt siêu tốc (Native Fast Tokenizer)",
    )
    tok_parser.add_argument(
        "text",
        nargs="?",
        default="Trí tuệ nhân tạo và chuyển đổi số tại Việt Nam",
        help="Văn bản tiếng Việt cần phân tích",
    )
    tok_parser.add_argument(
        "--no-compound", action="store_true", help="Không nối từ ghép bằng dấu gạch dưới"
    )
    tok_parser.add_argument(
        "--unaccent", action="store_true", help="Loại bỏ dấu tiếng Việt (unaccented / slugify)"
    )
    tok_parser.add_argument(
        "--encode", action="store_true", help="Mã hóa văn bản thành chuỗi Token IDs số nguyên"
    )
    tok_parser.add_argument(
        "--method",
        default="max_match",
        choices=["max_match", "viterbi"],
        help="Chiến lược tách từ: max_match hoặc viterbi (Word Lattice DAG tối ưu toàn cục)",
    )
    tok_parser.add_argument(
        "--normalize-tone",
        action="store_true",
        help="Hiển thị văn bản sau khi chuẩn hóa dấu thanh âm vị học FST",
    )

    pull_kb_parser = subparsers.add_parser(
        "pull-kb",
        help="Tải, dựng offline hoặc đóng gói kho tri thức pháp lý `.vaidb` theo lĩnh vực kèm HNSW và SHA-256",
    )
    pull_kb_parser.add_argument(
        "package",
        nargs="?",
        default="vn-business-core-2025",
        help="Mã gói kho tri thức (vd: vn-business-core-2025, vn-labor-bhxh-2025, vn-tax-invoice-2025)",
    )
    pull_kb_parser.add_argument(
        "--list", action="store_true", help="Liệt kê danh mục kho tri thức pháp lý chuẩn và trạng thái cục bộ"
    )
    pull_kb_parser.add_argument("--output", "-o", default=None, help="Đường dẫn tệp `.vaidb` đầu ra tùy chỉnh")
    pull_kb_parser.add_argument(
        "--dir", default=None, help="Thư mục lưu kho tri thức (mặc định: ~/.vietnamese_ai/kb)"
    )
    pull_kb_parser.add_argument(
        "--remote", action="store_true", help="Tải gói `.vaidb` từ URL từ xa thay vì tự dựng cục bộ"
    )
    pull_kb_parser.add_argument("--url", default=None, help="URL tải tệp `.vaidb` tùy chỉnh (HTTPS)")
    pull_kb_parser.add_argument("--sha256", default=None, help="Mã băm SHA-256 kỳ vọng khi tải từ xa")
    pull_kb_parser.add_argument(
        "--dry-run", action="store_true", help="Chỉ xem trước cấu hình tải/dựng mà không ghi tệp"
    )
    pull_kb_parser.add_argument(
        "--build-from",
        default=None,
        help="Đóng gói kho `.vaidb` từ thư mục/tệp văn bản pháp quy hoặc quy chế doanh nghiệp",
    )
    pull_kb_parser.add_argument("--name", default="custom-legal-kb", help="Tên gói khi dùng --build-from")
    pull_kb_parser.add_argument(
        "--verify", default=None, help="Kiểm chứng SHA-256 và cấu trúc SQLite của một tệp `.vaidb`"
    )

    lg_parser = subparsers.add_parser(
        "legal-graph",
        help="Truy vấn Đồ thị Tham chiếu Pháp lý Việt Nam (Luật ↔ Nghị định ↔ Thông tư ↔ Sửa đổi/Thay thế)",
    )
    lg_parser.add_argument(
        "so_hieu", help="Số hiệu văn bản cần tra cứu (VD: 45/2013/QH13, 31/2024/QH15, 123/2020/NĐ-CP)"
    )
    lg_parser.add_argument("--date", default=None, help="Ngày tra cứu hiệu lực dạng YYYY-MM-DD (mặc định: hôm nay)")
    lg_parser.add_argument("--dieu", default=None, help="Tra cứu phiên bản Point-in-Time của một Điều cụ thể (VD: 'Điều 19')")
    lg_parser.add_argument("--khoan", default=None, help="Lọc thêm theo Khoản cụ thể khi dùng `--dieu`")
    lg_parser.add_argument("--active-only", action="store_true", help="Chỉ hiển thị văn bản liên quan còn hiệu lực")
    lg_parser.add_argument("--mermaid", action="store_true", help="In thêm sơ đồ Mermaid flowchart LR")

    li_parser = subparsers.add_parser(
        "legal-ingest",
        help="Nạp tự động văn bản pháp quy / văn bản hợp nhất (.docx/.pdf/.txt/.md hoặc thư mục) thành 1 tệp .vaidb HNSW + Point-in-Time",
    )
    li_parser.add_argument("source", help="Đường dẫn tệp hoặc thư mục văn bản pháp quy cần nạp")
    li_parser.add_argument("--output", "-o", required=True, help="Đường dẫn tệp kho tri thức `.vaidb` đầu ra")
    li_parser.add_argument("--no-hnsw", action="store_true", help="Không dựng chỉ mục HNSW bền vững trong tệp `.vaidb`")
    li_parser.add_argument("--json", action="store_true", help="Xuất báo cáo nạp tự động dưới dạng JSON thuần")

    la_parser = subparsers.add_parser(
        "legal-ask",
        help="Hỏi đáp pháp lý theo mốc thời gian & đồ thị điều khoản kèm kiểm chứng trích dẫn 3 tầng (ViLegal-TemporalRAG)",
    )
    la_parser.add_argument(
        "query", help="Câu hỏi pháp lý tiếng Việt (tự bóc tách mốc thời gian nếu không truyền --date)"
    )
    la_parser.add_argument("--date", default=None, help="Mốc ngày tra cứu hiệu lực tường minh dạng YYYY-MM-DD")
    la_parser.add_argument(
        "--mode",
        choices=("bm25", "hybrid", "temporal", "temporal_graph", "full"),
        default="full",
        help="Chế độ truy hồi (mặc định: full)",
    )
    la_parser.add_argument("--top-k", type=int, default=5, help="Số điều khoản truy hồi tối đa (mặc định: 5)")
    la_parser.add_argument(
        "--llm-provider",
        choices=("none", "gemini", "openai", "ollama"),
        default="none",
        help="Tùy chọn sinh câu trả lời bằng LLM thật (gemini/openai/ollama)",
    )
    la_parser.add_argument(
        "--llm-model", default="", help="Tên mô hình LLM (mặc định: gemini-2.5-flash / gpt-4o-mini / qwen2.5:3b)"
    )
    la_parser.add_argument("--base-url", default="", help="URL API tùy chỉnh cho Ollama hoặc OpenAI-compatible")
    la_parser.add_argument("--json", action="store_true", help="Xuất kết quả đầy đủ dưới dạng JSON thuần")

    cr_parser = subparsers.add_parser(
        "contract-review",
        help="Rà soát rủi ro & so sánh hợp đồng (.docx/.pdf/.txt) kèm xuất báo cáo Redline Markdown & Word .docx",
    )
    cr_parser.add_argument("partner", help="Đường dẫn tệp hợp đồng đối tác gửi (.docx/.pdf/.txt)")
    cr_parser.add_argument(
        "--template", default=None, help="Đường dẫn tệp hợp đồng mẫu chuẩn để đối chiếu từng điều khoản"
    )
    cr_parser.add_argument(
        "--type",
        dest="contract_type",
        default="tu_dong",
        choices=("tu_dong", "lao_dong", "dich_vu", "mua_ban", "thue_nha", "nda"),
        help="Loại hợp đồng Việt Nam áp dụng bộ quy tắc chuyên biệt (mặc định: tu_dong)",
    )
    cr_parser.add_argument("--date", default=None, help="Ngày kiểm toán hiệu lực luật dạng YYYY-MM-DD")
    cr_parser.add_argument("--output-md", default=None, help="Đường dẫn xuất báo cáo Redline định dạng Markdown (.md)")
    cr_parser.add_argument("--output-docx", default=None, help="Đường dẫn xuất báo cáo Redline định dạng Word (.docx)")
    cr_parser.add_argument(
        "--track-changes-docx",
        default=None,
        help="Đường dẫn xuất tệp Word (.docx) chứa Track Changes thực (<w:ins>/<w:del>) và chú thích lề comments.xml",
    )


def cmd_rag(args):
    """Truy vấn RAG đa định dạng từ CLI (TXT/MD/DOCX/PDF/Ảnh OCR/JSON/JSONL, thư mục & kho bền vững `.vaidb`)."""
    from vietnamese_ai.rag.rag_pipeline import RAGPipeline

    docs_arg = getattr(args, "docs", None)
    db_arg = getattr(args, "db", None)
    query_arg = getattr(args, "query", None)
    build_hnsw = bool(getattr(args, "build_hnsw", False))
    if not docs_arg and not db_arg:
        print("Lỗi: Cần truyền ít nhất `--docs <tệp/thư mục>` hoặc `--db <file.vaidb>`.")
        sys.exit(1)
    if not query_arg and not build_hnsw:
        print("Lỗi: Cần truyền `--query <câu hỏi>` hoặc `--build-hnsw`.")
        sys.exit(1)

    che_do_hc = bool(getattr(args, "admin", False))
    dung_onnx = bool(getattr(args, "semantic_onnx", False))
    rag = RAGPipeline(
        backend="vaidb" if db_arg else "memory",
        duong_dan_vaidb=db_arg,
        che_do_nhung="onnx_viet" if dung_onnx else "auto",
        che_do_rerank="onnx_viet" if dung_onnx else "mmr",
        che_do_hanh_chinh=che_do_hc,
    )

    try:
        if docs_arg:
            doc_path = Path(docs_arg)
            if not doc_path.exists():
                print(f"Lỗi: Không tìm thấy tài liệu '{docs_arg}'")
                sys.exit(1)
            if doc_path.is_dir():
                if db_arg:
                    sync_bc = rag.dong_bo_thu_muc(doc_path, che_do_hanh_chinh=che_do_hc)
                    print(
                        f"[VAIDB] Đồng bộ thư mục: cập nhật {sync_bc['so_tep_cap_nhat']}, "
                        f"bỏ qua không đổi {sync_bc['so_tep_bo_qua_khong_doi']}, xóa {sync_bc['so_tep_da_xoa']}."
                    )
                else:
                    rag.them_thu_muc(doc_path, che_do_hanh_chinh=che_do_hc)
            else:
                rag.them_tep(doc_path, ma=doc_path.name, che_do_hanh_chinh=che_do_hc)

        hnsw_info: Optional[Dict[str, Any]] = None
        if build_hnsw:
            if hasattr(rag.csdl_vector, "xay_dung_chi_muc_hnsw"):
                hnsw_info = rag.csdl_vector.xay_dung_chi_muc_hnsw()
                print(
                    f"[VAIDB HNSW] Đã xây dựng chỉ mục bền vững: "
                    f"{hnsw_info.get('so_nut', 0)} nút, {hnsw_info.get('so_tang', 0)} tầng."
                )
            else:
                print("[VAIDB HNSW] Cảnh báo: Cần truyền `--db <file.vaidb>` để lưu đồ thị HNSW bền vững.")

        if not query_arg:
            return {"hnsw": hnsw_info, "thong_ke": rag.thong_ke()}

        kq = rag.hoi(query_arg)
        if hnsw_info is not None:
            kq["hnsw"] = hnsw_info
        print(f"Trả lời: {kq.get('tra_loi', '')}")
        if che_do_hc and kq.get("trich_dan_phap_ly"):
            td = kq["trich_dan_phap_ly"]
            if td.get("dieu_khoan"):
                print(f"Điều khoản căn cứ: {', '.join(td['dieu_khoan'])}")
            if td.get("so_hieu_van_ban"):
                print(f"Số hiệu văn bản: {', '.join(td['so_hieu_van_ban'])}")
            for cb in td.get("canh_bao_hieu_luc") or []:
                print(f"Cảnh báo hiệu lực: {cb}")
            dt = td.get("do_thi_tham_chieu") or {}
            hd_list = [x["so_hieu"] for x in dt.get("van_ban_huong_dan_con_hieu_luc") or []]
            if hd_list:
                print(f"Văn bản hướng dẫn thi hành còn hiệu lực: {', '.join(hd_list)}")
        return kq
    finally:
        rag.dong()


def cmd_tokenize(args):
    """Xử lý lệnh `vai tokenize` (Tách từ & chuẩn hóa tiếng Việt)."""
    from vietnamese_ai.nlp.native_tokenizer import BoTachTuTiengVietSieuToc

    tok = BoTachTuTiengVietSieuToc()
    text = getattr(args, "text", "Trí tuệ nhân tạo và chuyển đổi số tại Việt Nam")
    noi_tu = not getattr(args, "no_compound", False)
    xoa_dau = getattr(args, "unaccent", False)
    phuong_phap = getattr(args, "method", "max_match")
    chuan_dau = bool(getattr(args, "normalize_tone", False))

    print("=== TÁCH TỪ & CHUẨN HÓA TIẾNG VIỆT (NATIVE FAST TOKENIZER) ===")
    print(f"Văn bản gốc   : {text}")
    print(f"Phương pháp   : {phuong_phap}")

    if chuan_dau:
        vb_dau = tok.chuan_hoa_dau_thanh(text)
        print(f"Chuẩn hóa dấu : {vb_dau}")

    if xoa_dau:
        khong_dau = tok.xoa_dau_tieng_viet(text)
        print(f"Không dấu      : {khong_dau}")

    tokens = tok.tach_tu(text, noi_tu_ghep=noi_tu, phuong_phap=phuong_phap)
    print(f"Số lượng tokens: {len(tokens)}")
    print(f"Tokens kết quả : {tokens}")

    if getattr(args, "encode", False):
        token_ids = tok.ma_hoa(text)
        print(f"Token IDs      : {token_ids}")
        return token_ids

    return tokens


def cmd_pull_kb(args: Any) -> Any:
    """Xử lý lệnh `vai pull-kb` (quản lý, dựng cục bộ, tải và đóng gói kho tri thức `.vaidb`)."""
    from vietnamese_ai.rag.legal.kb_hub import QuanLyKhoTriThucPhapLy

    hub = QuanLyKhoTriThucPhapLy(thu_muc_luu=getattr(args, "dir", None))

    if getattr(args, "verify", None):
        kq_xm = hub.xac_minh_goi(args.verify)
        trang_thai = "HỢP LỆ" if kq_xm.get("hop_le") else "KHÔNG HỢP LỆ"
        print(f"=== XÁC MINH KHO `.VAIDB` [{trang_thai}] ===")
        for k, v in kq_xm.items():
            print(f"  {k}: {v}")
        return kq_xm

    if getattr(args, "list", False):
        ds = hub.danh_sach_goi()
        print(f"=== DANH MỤC KHO TRI THỨC PHÁP LÝ `.VAIDB` (Thư mục: {hub.thu_muc_luu}) ===")
        for item in ds:
            tt = "[ĐÃ CÀI]" if item["da_cai_cuc_bo"] else "[SẴN SÀNG]"
            print(f"  {tt:<10s} {item['ma_goi']:<24s} | {item['linh_vuc']:<24s} - {item['ten_hien_thi']}")
        return ds

    if getattr(args, "build_from", None):
        kq_build = hub.dong_goi_tu_thu_muc(
            thu_muc_nguon=args.build_from,
            ma_goi=getattr(args, "name", "custom-legal-kb"),
            duong_dan_dich=getattr(args, "output", None),
        )
        print(f"=== ĐÓNG GÓI KHO `.VAIDB` [{kq_build['ma_goi']}] ({kq_build['trang_thai']}) ===")
        print(f"  Tệp `.vaidb`:   {kq_build['duong_dan_vaidb']}")
        print(f"  Manifest:       {kq_build.get('duong_dan_manifest', '')}")
        print(f"  Tổng điều/khoản:{kq_build['tong_dieu_khoan']}")
        print(f"  SHA-256:        {kq_build.get('sha256', '')}")
        return kq_build

    kq = hub.tai_hoac_dung_goi(
        ma_goi=getattr(args, "package", "vn-business-core-2025"),
        duong_dan_dich=getattr(args, "output", None),
        uu_tien_cuc_bo=not bool(getattr(args, "remote", False)),
        url_tuy_chinh=getattr(args, "url", None),
        sha256_ky_vong=getattr(args, "sha256", None),
        chay_that=not bool(getattr(args, "dry_run", False)),
    )
    print(f"=== VAI PULL-KB [{kq['ma_goi']}] ({kq['trang_thai']}) ===")
    print(f"  Tệp `.vaidb`:   {kq.get('duong_dan_vaidb', '')}")
    if kq.get("tong_dieu_khoan") is not None:
        print(f"  Điều khoản:     {kq['tong_dieu_khoan']}")
    if kq.get("sha256"):
        print(f"  SHA-256:        {kq['sha256']}")
    return kq


def cmd_legal_graph(args: Any) -> Any:
    """Truy vấn Đồ thị Tham chiếu Pháp lý Việt Nam (`vai legal-graph <so_hieu>`)."""
    from vietnamese_ai.rag.legal.citation_graph import DoThiThamChieuPhapLy

    do_thi = DoThiThamChieuPhapLy()
    kq = do_thi.truy_van_van_ban_lien_quan(
        args.so_hieu,
        ngay_tra_cuu=getattr(args, "date", None),
        chi_lay_con_hieu_luc=bool(getattr(args, "active_only", False)),
    )
    hl = kq["hieu_luc_goc"]
    print(f"=== ĐỒ THỊ THAM CHIẾU PHÁP LÝ: {kq['so_hieu']} ===")
    print(f"  Tên văn bản:          {hl.get('ten_van_ban', kq['so_hieu'])}")
    print(f"  Trạng thái hiệu lực:  {hl['trang_thai']} (ngày tra cứu: {hl['ngay_tra_cuu']})")
    if kq["van_ban_thay_the_hien_hanh"]:
        ds_tt = ", ".join(x["so_hieu"] for x in kq["van_ban_thay_the_hien_hanh"])
        print(f"  Thay thế hiện hành:   {ds_tt}")
    if kq["van_ban_huong_dan"]:
        print("  Nghị định / Thông tư hướng dẫn:")
        for item in kq["van_ban_huong_dan"]:
            print(f"    - {item['so_hieu']} [{item['trang_thai']}]: {item['ten_van_ban']}")
    if kq["van_ban_sua_doi_bo_sung"]:
        print("  Văn bản sửa đổi, bổ sung:")
        for item in kq["van_ban_sua_doi_bo_sung"]:
            print(f"    - {item['so_hieu']} [{item['trang_thai']}]: {item['ten_van_ban']}")
    if getattr(args, "dieu", None):
        pb = do_thi.bo_theo_doi.tra_cuu_dieu_khoan_theo_ngay(
            so_hieu=args.so_hieu,
            dieu=str(args.dieu),
            ngay_tra_cuu=getattr(args, "date", None),
            khoan=getattr(args, "khoan", None),
        )
        kq["phien_ban_dieu_khoan"] = pb
        print(f"\n--- PHIÊN BẢN ĐIỀU KHOẢN POINT-IN-TIME ({pb['dieu']} @ {pb['ngay_tra_cuu']}) ---")
        print(f"  Trạng thái: {pb['trang_thai']}")
        if pb.get("phien_ban_hieu_luc"):
            print(f"  Nội dung:   {pb['phien_ban_hieu_luc']['noi_dung']}")
    if getattr(args, "mermaid", False):
        mmd = do_thi.xuat_do_thi_mermaid(so_hieu_trung_tam=args.so_hieu)
        kq["mermaid"] = mmd
        print("\n--- SƠ ĐỒ MERMAID ---")
        print(mmd)
    return kq


def cmd_legal_ingest(args: Any) -> Any:
    """Nạp tự động văn bản pháp quy / văn bản hợp nhất thành 1 tệp `.vaidb` HNSW + Point-in-Time (`vai legal-ingest`)."""
    import json

    from vietnamese_ai.rag.legal.auto_ingest import BoNapVanBanPhapQuyTuDong

    pipeline = BoNapVanBanPhapQuyTuDong(che_do_nhung="onnx_viet")
    kq = pipeline.dong_goi_kho_vaidb(
        nguon_dau_vao=args.source,
        duong_dan_vaidb=args.output,
        xay_dung_hnsw=not bool(getattr(args, "no_hnsw", False)),
    )
    if getattr(args, "json", False):
        print(json.dumps(kq, ensure_ascii=False, indent=2))
        return kq
    print(f"=== ĐÃ ĐÓNG GÓI KHO PHÁP QUY .VAIDB: {kq['duong_dan_vaidb']} ===")
    print(
        f"  Tệp đã nạp: {kq['so_tep_da_nap']} | Điều khoản: {kq['tong_dieu_khoan']} | "
        f"Phiên bản Point-in-Time: {kq['so_phien_ban_point_in_time']} | Quan hệ đồ thị: {kq['so_quan_he_do_thi']}"
    )
    if kq.get("hnsw"):
        print(
            f"  HNSW bền vững: {kq['hnsw'].get('so_nut', 0)} nút, {kq['hnsw'].get('so_tang', 0)} tầng"
        )
    return kq


def cmd_contract_review(args: Any) -> Any:
    """Rà soát rủi ro & so sánh hợp đồng (`vai contract-review <partner> [--template ...] [--output-docx ...] [--track-changes-docx ...]`)."""
    from vietnamese_ai.rag.legal.contract_review import BoSoSanhRaSoatHopDong

    engine = BoSoSanhRaSoatHopDong()
    kq = engine.so_sanh_va_ra_soat(
        hop_dong_doi_tac=Path(args.partner),
        hop_dong_chuan=Path(args.template) if getattr(args, "template", None) else None,
        ngay_tra_cuu=getattr(args, "date", None),
        loai_hop_dong=str(getattr(args, "contract_type", "tu_dong") or "tu_dong"),
    )
    md = engine.xuat_bao_cao_markdown(kq)
    print(md)
    if kq.get("cau_truc_tach_gop"):
        tk = kq.get("thong_ke_so_sanh", {})
        print(
            f"Phát hiện cấu trúc tách/gộp điều khoản: "
            f"tách={tk.get('tach_dieu_khoan', 0)}, gộp={tk.get('gop_dieu_khoan', 0)}"
        )
    if getattr(args, "output_md", None):
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
        print(f"Đã xuất báo cáo Markdown tại: {out_md}")
    if getattr(args, "output_docx", None):
        out_docx = engine.xuat_bao_cao_docx(kq, args.output_docx)
        print(f"Đã xuất báo cáo Word (.docx) tại: {out_docx}")
    if getattr(args, "track_changes_docx", None):
        out_tc = engine.xuat_bao_cao_track_changes_docx(kq, args.track_changes_docx)
        kq["track_changes_docx_path"] = str(out_tc)
        print(f"Đã xuất Word Track Changes + Comments (.docx) tại: {out_tc}")
    return kq


def cmd_legal_ask(args: Any) -> Dict[str, Any]:
    """Hỏi đáp pháp lý theo mốc thời gian & đồ thị điều khoản kèm kiểm chứng 3 tầng (`vai legal-ask`)."""
    import json

    from vietnamese_ai.benchmark.legal_temporal_benchmark import tao_ham_sinh_llm
    from vietnamese_ai.rag.legal.temporal_rag import tao_dong_co_phap_ly_thoi_gian_mac_dinh

    engine = tao_dong_co_phap_ly_thoi_gian_mac_dinh()
    ham_llm = None
    llm_provider = getattr(args, "llm_provider", "none") or "none"
    if llm_provider != "none":
        ham_llm = tao_ham_sinh_llm(
            nha_cung_cap=llm_provider,
            model=getattr(args, "llm_model", "") or None,
            base_url=getattr(args, "base_url", "") or None,
        )

    kq = engine.tra_loi_phap_ly(
        cau_hoi=str(args.query),
        ngay_tra_cuu=getattr(args, "date", None),
        top_k=int(getattr(args, "top_k", 5)),
        che_do=str(getattr(args, "mode", "full")),
        ham_sinh_llm=ham_llm,
    )
    if getattr(args, "json", False):
        print(json.dumps(kq, ensure_ascii=False, indent=2))
        return kq

    kc = kq.get("kiem_chung_trich_dan", {})
    print(f"=== VILEGAL-TEMPORALRAG ({kq['che_do']} | Mốc hiệu lực: {kq['ngay_tra_cuu']}) ===")
    if kq.get("canh_bao_thoi_gian"):
        for cb in kq["canh_bao_thoi_gian"]:
            print(f"[!] {cb}")
    print(f"\nTrả lời:\n{kq['tra_loi']}\n")
    if kq.get("ket_qua"):
        print("Căn cứ truy hồi:")
        for item in kq["ket_qua"][:3]:
            nhan_graph = " [Đồ thị đa bước]" if item.get("tu_do_thi_da_buoc") else ""
            print(
                f"  #{item['hang']} [{item['so_hieu']} - {item['dieu']}] "
                f"{item['ten_van_ban']} (hiệu lực={item['con_hieu_luc']}){nhan_graph}"
            )
    print(
        f"\nKiểm chứng 3 tầng: hợp lệ={kc.get('hop_le')} | "
        f"trung thực={kc.get('diem_trung_thuc')} | "
        f"thời gian={kc.get('diem_nhat_quan_thoi_gian')} | "
        f"số liệu={kc.get('diem_nhat_quan_so_lieu')} | "
        f"độ trễ={kq.get('thoi_gian_ms')} ms"
    )
    return kq
