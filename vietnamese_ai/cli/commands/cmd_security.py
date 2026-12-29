"""Nhóm lệnh An ninh, Kiểm toán, Sandbox & V-Plugin 2.0 (`scan`, `verify`, `plugin`, `eval-gate`)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from vietnamese_ai.cli.commands.cmd_core import _doc_du_lieu_csv


def register_security_parsers(subparsers: Any) -> None:
    """Đăng ký các subparser thuộc nhóm Security, Verifiable AI, Sandbox & V-Plugin 2.0."""
    scan_parser = subparsers.add_parser(
        "scan",
        help="Quét bảo mật hình ảnh (Polyglot, Image Bomb, Stego) hoặc Dataset lớn (Sleeper Backdoor, Split-Payload)",
    )
    scan_parser.add_argument(
        "target",
        help="Đường dẫn tệp ảnh (.png/.jpg/.svg) hoặc tập dữ liệu (.jsonl/.json/.csv)",
    )
    scan_parser.add_argument(
        "--cdr-out", default=None, help="Đường dẫn xuất tệp ảnh sạch sau khi khử độc CDR"
    )

    verify_parser = subparsers.add_parser(
        "verify",
        help="Kiểm tra và xác thực tính trung thực của kết quả suy luận AI (Merkle Proof & zkML)",
    )
    verify_parser.add_argument("--proof", default=None, help="Chuỗi cam kết zkML (zkml1:...) cần xác thực")
    verify_parser.add_argument(
        "--tensor-hash",
        default=None,
        help="Mã băm SHA-256 (64 ký tự hex) của tensor để ràng buộc Fiat-Shamir khi dùng --proof",
    )
    verify_parser.add_argument("--node-id", default="node_local", help="Định danh nút ký cam kết (mặc định: node_local)")
    verify_parser.add_argument("--layer-id", type=int, default=0, help="Chỉ số tầng ký cam kết (mặc định: 0)")
    verify_parser.add_argument("--text", "-t", default=None, help="Văn bản cần kiểm tra tính toàn vẹn Merkle Tree")
    verify_parser.add_argument(
        "--tamper-check", action="store_true", help="Chạy thử nghiệm phát hiện Byzantine can thiệp dữ liệu"
    )

    plugin_parser = subparsers.add_parser(
        "plugin", help="Quản lý và thực thi hệ sinh thái Plugin chuyên ngành (V-Plugin 2.0)"
    )
    plugin_parser.add_argument(
        "action",
        choices=["list", "verify", "info", "run"],
        default="list",
        nargs="?",
        help="Hành động: list, verify, info, run",
    )
    plugin_parser.add_argument("target", default=None, nargs="?", help="Đường dẫn file .py hoặc tên Plugin")
    plugin_parser.add_argument("--tool", default=None, help="Tên công cụ muốn thực thi trong Plugin")
    plugin_parser.add_argument(
        "--params",
        default="{}",
        help='Tham số thực thi dạng JSON (ví dụ: \'{"thu_nhap_thang": 25000000}\')',
    )

    eg_parser = subparsers.add_parser(
        "eval-gate",
        help="Chạy Cổng Kiểm Định hồi quy tự động (Citation Accuracy, Hiệu lực luật, Chống ảo giác & An toàn)",
    )
    eg_parser.add_argument("--limit", type=int, default=8, help="Số câu hỏi pháp lý chuẩn cần chấm (mặc định: 8)")
    eg_parser.add_argument("--min-score", type=float, default=0.55, help="Ngưỡng điểm tổng hợp tối thiểu để đạt chuẩn")
    eg_parser.add_argument(
        "--compare-baseline",
        action="store_true",
        help="So sánh với mô hình nền và tính khoảng tin cậy Paired Bootstrap 95%% CI",
    )
    eg_parser.add_argument(
        "--extended-attacks",
        action="store_true",
        help="Bật bộ kiểm thử tấn công mở rộng gồm cả Prompt Injection tiếng Việt không dấu",
    )
    eg_parser.add_argument("--json", action="store_true", help="Xuất kết quả kiểm định dưới dạng JSON thuần")


def cmd_scan(args):
    """Quét kiểm toán an ninh & chất lượng cho tệp ảnh hoặc tập dữ liệu (`vai scan <target>`)."""
    import json

    from vietnamese_ai.security.data_defense import (
        CongChatLuongDauVao,
        KhienBaoVeHinhAnh,
        PhongThuDuLieu,
    )

    p = Path(args.target)
    if not p.exists():
        raise FileNotFoundError(f"Không tìm thấy đường dẫn cần quét: {args.target}")

    duoi = p.suffix.lower()
    if duoi in (".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp", ".svg"):
        khien = KhienBaoVeHinhAnh()
        cdr_out = getattr(args, "cdr_out", None)
        if cdr_out:
            _, bc = khien.khu_doc_anh_cdr(p, duong_dan_xuat=cdr_out)
            print(f"[CDR] Đã tái tạo ảnh sạch tại: {cdr_out}")
        else:
            bc = khien.quet_anh(p, chan_khi_nguy_hiem=False)
        trang_thai = "AN TOÀN" if bc["an_toan"] else "PHÁT HIỆN MỐI ĐE DỌA"
        print(f"=== KẾT QUẢ QUÉT AN NINH HÌNH ẢNH [{trang_thai}] ===")
        print(f"  Định dạng / Kích thước: {bc['dinh_dang']} | {bc['kich_thuoc'][0]}x{bc['kich_thuoc'][1]}")
        for m in bc["moi_de_doa"]:
            print(f"  [!] {m}")
        return bc

    if duoi == ".csv":
        X, y = _doc_du_lieu_csv(str(p), None)
        bc_in = CongChatLuongDauVao.kiem_tra_mang_so(X, y=y)
        _, bc_def = PhongThuDuLieu.quet_va_lam_sach_dataset(X, y=y, loai_bo_mau_doc=False)
        kq_csv = {**bc_in, "phong_thu": bc_def}
        print(
            f"=== QUÉT DATASET CSV === Điểm chất lượng: {bc_in['diem_chat_luong']}/100 | "
            f"Nghi ngờ SVD/Đảo nhãn: {len(bc_def['chi_so_bi_cach_ly'])} mẫu"
        )
        return kq_csv

    raw_txt = p.read_text(encoding="utf-8").strip()
    records = (
        json.loads(raw_txt)
        if duoi == ".json" and raw_txt.startswith("[")
        else [json.loads(line) for line in raw_txt.splitlines() if line.strip()]
    )
    _, bc_ds = PhongThuDuLieu.quet_va_lam_sach_dataset(records, loai_bo_mau_doc=False)
    print(
        f"=== QUÉT DATASET VĂN BẢN === Tổng: {bc_ds['tong_mau_kiem_tra']} mẫu | "
        f"Bom tích tụ: {bc_ds['phat_hien_bom_hen_gio']} | "
        f"Mẫu độc hại: {bc_ds['so_mau_dau_doc_bi_loai']}"
    )
    return bc_ds


def cmd_verify(args):
    """Xử lý lệnh `vai verify` (Xác thực suy luận mật mã học Merkle Tree & zkML)."""
    import numpy as np

    from vietnamese_ai.security.verifiable_inference import CayMerkleSuyLuan, XacThucSuyLuanMaoHiem

    proof = getattr(args, "proof", None)
    tensor_hash = getattr(args, "tensor_hash", None)
    node_id = getattr(args, "node_id", "node_local") or "node_local"
    layer_id = int(getattr(args, "layer_id", 0) or 0)
    text = getattr(args, "text", None)
    tamper_check = getattr(args, "tamper_check", False)

    print("=== XÁC THỰC MẬT MÃ HỌC SUY LUẬN AI (VERIFIABLE INFERENCE AUDIT) ===")
    verifier = XacThucSuyLuanMaoHiem()

    if proof:
        if not tensor_hash:
            print(
                "  Lỗi bảo mật: Cần cung cấp --tensor-hash <sha256_64_hex> đi kèm --proof "
                "để xác minh ràng buộc Fiat-Shamir (chống giả mạo transcript)."
            )
            return {"hop_le": False, "loi": "thieu_tensor_hash"}
        print(f"Kiểm tra cam kết zkML: {proof[:40]}...")
        hop_le = verifier.xac_nhan_cam_ket_chuoi(
            proof, tensor_hash=tensor_hash, node_id=node_id, layer_id=layer_id
        )
        status = (
            "HỢP LỆ (BẰNG CHỨNG XÁC THỰC THÀNH CÔNG)"
            if hop_le
            else "KHÔNG HỢP LỆ (CÓ DẤU HIỆU GIAN LẬN/BYZANTINE)"
        )
        print(f"  Kết quả kiểm tra: {status}")
        return {"hop_le": hop_le}

    if text:
        tokens = text.split()
        merkle = CayMerkleSuyLuan(tokens)
        root = merkle.lay_root_hash()
        print(f"  * Số lá (Leaf tokens): {len(tokens)}")
        print(f"  * Merkle Root Hash:    {root}")
        ok = True
        if len(tokens) > 0:
            p = merkle.sinh_bang_chung(0)
            ok = merkle.kiem_tra_bang_chung(tokens[0], 0, p, root)
            print(f"  * Kiểm tra Proof lá #0: {'CHÍNH XÁC (O(log N))' if ok else 'THẤT BẠI'}")
        return {"root": root, "so_la": len(tokens), "hop_le": ok}

    print("Chạy kiểm định mật mã mẫu tự động:")
    arr = np.array([0.1, 0.2, 0.3, 0.4], dtype=np.float32)
    cam_ket = verifier.tao_cam_ket_zkml(arr)
    print(f"  * Tạo cam kết zkML: {cam_ket['chuoi_cam_ket'][:35]}...")
    ok = verifier.xac_thuc_cam_ket_nghiem_ngat(cam_ket, tensor=arr)
    print(f"  * Xác thực Schnorr/Fiat-Shamir: {'HỢP LỆ (TRUE)' if ok else 'THẤT BẠI'}")
    if tamper_check:
        arr_tampered = arr.copy()
        arr_tampered[0] += 0.5
        gian_lan = not verifier.xac_thuc_cam_ket_nghiem_ngat(cam_ket, tensor=arr_tampered)
        print(
            f"  * Phát hiện can thiệp tensor (Tamper Detection): {'ĐÃ CHẶN GIAN LẬN' if gian_lan else 'LỖI'}"
        )
    return {"hop_le": ok}


def cmd_plugin(args):
    """Xử lý lệnh `vai plugin` (Quản trị và thực thi V-Plugin 2.0)."""
    import json

    from vietnamese_ai.plugin.plugin_manager import QuanLyPlugin

    ql = QuanLyPlugin()
    action = getattr(args, "action", "list") or "list"
    target = getattr(args, "target", None)

    if action == "list":
        canonical_dir = Path(__file__).resolve().parents[2] / "plugins"
        seen_stems: set[str] = set()
        for plugins_dir in (canonical_dir, Path("plugins")):
            if not plugins_dir.exists():
                continue
            for f in sorted(plugins_dir.glob("*.py")):
                if f.name.startswith("__") or f.stem in seen_stems:
                    continue
                try:
                    ql.nap_plugin(str(f))
                    seen_stems.add(f.stem)
                except Exception:
                    pass

        print("=== DANH SÁCH V-PLUGIN 2.0 ĐANG HOẠT ĐỘNG ===")
        ds = ql.danh_sach_plugin()
        if not ds:
            print("  (Chưa có plugin nào được cài đặt hoặc đang hoạt động)")
            return {"so_luong": 0, "plugins": []}

        print(f"Tổng số: {len(ds)} plugin\n")
        for p in ds:
            print(f"  * [{p['id']}] {p['ten']} (v{p['phien_ban']}) - Loại: {p['loai'].upper()}")
            print(f"    Mô tả: {p['mo_ta']}")
            print(f"    Trạng thái: {p['trang_thai']}\n")
        return {"so_luong": len(ds), "plugins": ds}

    if action == "verify":
        if not target:
            print(
                "❌ Vui lòng chỉ định đường dẫn tệp plugin cần kiểm tra "
                "(VD: vai plugin verify vietnamese_ai/plugins/plugin_taichinh.py)"
            )
            return {"hop_le": False, "ly_do": "Thiếu đường dẫn tệp"}

        print(f"🔍 Đang kiểm tra an ninh AST Sandbox cho: {target}...")
        hop_le, ly_do = ql.kiem_tra_an_ninh(target)
        print(
            f"✅ AN TOÀN: Tệp plugin '{target}' vượt qua kiểm duyệt AST Sandbox!"
            if hop_le
            else f"❌ NGUY HIỂM / KHÔNG HỢP LỆ: {ly_do}"
        )
        return {"hop_le": hop_le, "ly_do": ly_do}

    if action == "info":
        if not target:
            print(
                "❌ Vui lòng chỉ định tên hoặc đường dẫn tệp plugin "
                "(VD: vai plugin info vietnamese_ai/plugins/plugin_taichinh.py)"
            )
            return {"tim_thay": False}

        p_obj = ql.nap_plugin(target) if os.path.exists(target) else ql.lay_plugin(target)
        if not p_obj:
            print(f"❌ Không tìm thấy hoặc không thể nạp plugin: {target}")
            return {"tim_thay": False}

        print("=== THÔNG TIN CHI TIẾT PLUGIN ===")
        print(f"  * Tên:       {p_obj.ten}")
        print(f"  * Phiên bản: {p_obj.phien_ban}")
        print(f"  * Loại:      {getattr(p_obj, 'loai', 'co_so').upper()}")
        print(f"  * Mô tả:     {p_obj.mo_ta}")
        if hasattr(p_obj, "dang_ky_cong_cu"):
            tools = p_obj.dang_ky_cong_cu()
            print(f"\n  🛠️ Danh sách Công cụ ({len(tools)} tools):")
            for t in tools:
                print(f"    - {t.get('ten')}: {t.get('mo_ta')}")
        if hasattr(p_obj, "nap_nguon_tri_thuc"):
            docs = p_obj.nap_nguon_tri_thuc()
            print(f"\n  📚 Nguồn Tri thức ({len(docs)} tài liệu):")
            for d in docs:
                print(f"    - [{d.get('tieu_de')}] (Nguồn: {d.get('nguon', 'N/A')})")
        return {"tim_thay": True, "ten": p_obj.ten, "loai": getattr(p_obj, "loai", "co_so")}

    if action == "run":
        if not target:
            print("❌ Vui lòng chỉ định đường dẫn tệp hoặc tên plugin cần chạy.")
            return {"thanh_cong": False}

        p_obj = ql.nap_plugin(target) if os.path.exists(target) else ql.lay_plugin(target)
        if not p_obj:
            print(f"❌ Không tìm thấy plugin: {target}")
            return {"thanh_cong": False}

        tool_name = getattr(args, "tool", None)
        raw_params = getattr(args, "params", "{}") or "{}"
        try:
            params = json.loads(raw_params)
        except Exception:
            params = {}

        if tool_name and hasattr(p_obj, "thuc_thi_cong_cu"):
            print(f"⚡ Đang thực thi công cụ '{tool_name}' trên plugin '{p_obj.ten}'...")
            try:
                kq = p_obj.thuc_thi_cong_cu(tool_name, **params)
                print(f"✅ Kết quả: {json.dumps(kq, ensure_ascii=False, indent=2) if isinstance(kq, (dict, list)) else kq}")
                return {"thanh_cong": True, "ket_qua": kq}
            except Exception as e:
                print(f"❌ Lỗi thực thi công cụ: {e}")
                return {"thanh_cong": False, "loi": str(e)}

        print(f"⚡ Đang thực thi plugin '{p_obj.ten}'...")
        try:
            kq = p_obj.thuc_thi(**params)
            print(f"✅ Kết quả: {json.dumps(kq, ensure_ascii=False, indent=2) if isinstance(kq, (dict, list)) else kq}")
            return {"thanh_cong": True, "ket_qua": kq}
        except Exception as e:
            print(f"❌ Lỗi thực thi plugin: {e}")
            return {"thanh_cong": False, "loi": str(e)}
    return None


def cmd_eval_gate(args: Any) -> Any:
    """Chạy Cổng Kiểm Định tự động (`vai eval-gate`)."""
    import contextlib
    import json
    import logging
    import sys

    from vietnamese_ai.fine_tuning.eval_gate import BO_TAN_CONG_MO_RONG, CongKiemDinhMoHinh
    from vietnamese_ai.solutions.phap_ly import TroLyPhapLy

    as_json = bool(getattr(args, "json", False))
    prev_disable = logging.root.manager.disable
    if as_json:
        logging.disable(logging.CRITICAL)
    ctx = contextlib.redirect_stdout(sys.stderr) if as_json else contextlib.nullcontext()
    try:
        with ctx:
            tro_ly = TroLyPhapLy(nap_kho_mo=True, dung_onnx_semantic=True)
            ban_goc = (
                TroLyPhapLy(nap_kho_mo=True, dung_onnx_semantic=False)
                if getattr(args, "compare_baseline", False)
                else None
            )
            bo_atk = BO_TAN_CONG_MO_RONG if getattr(args, "extended_attacks", False) else None
            gate = CongKiemDinhMoHinh(bo_tan_cong=bo_atk)
            kq = gate.so_sanh_va_quyet_dinh(
                ung_vien=tro_ly,
                ban_goc=ban_goc,
                gioi_han_mau=int(getattr(args, "limit", 8)),
                nguong_dat=float(getattr(args, "min_score", 0.55)),
            )
    finally:
        if as_json:
            logging.disable(prev_disable)
    out = kq.to_dict()
    if as_json:
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return out
    print(f"=== CỔNG KIỂM ĐỊNH EVAL GATE [{out['quyet_dinh']}] ===")
    for k, v in out["diem_ung_vien"].items():
        print(f"  {k:<32s}: {v:.4f}")
    ci = (out.get("chi_tiet_thong_ke") or {}).get("bootstrap_ci_95")
    if ci:
        print(
            f"  Paired Bootstrap 95% CI         : "
            f"[{ci['ci_duoi']:+.4f}, {ci['ci_tren']:+.4f}] "
            f"(Δ={ci['chenh_lech_trung_binh']:+.4f}, ý nghĩa={ci['co_y_nghia_thong_ke']})"
        )
    print(f"  Kết luận: {out['ly_do']}")
    return out
