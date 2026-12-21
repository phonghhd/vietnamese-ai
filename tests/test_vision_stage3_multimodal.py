"""Kiểm thử Giai đoạn 3: Multimodal `.vaidb` bền vững (AES-256-GCM + Multi-Tenant + Hybrid RRF),
OCR Tài Liệu Thông Minh (Deskew + BFS Layout + Che PII NĐ 13) và VLM An Toàn Nghị Định 13."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vietnamese_ai.rag.multimodal import KhoDaPhuongThucVAIDB, nhung_mang_anh_512
from vietnamese_ai.utils.feature_status import kiem_tra_san_sang_production
from vietnamese_ai.vision import (
    MoHinhThiGiacNgonNgu,
    TrichXuatVanBanAnh,
    xoay_anh_song_tuyen,
)


def _has_cryptography() -> bool:
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: F401

        return True
    except ImportError:
        return False


def _make_contract_img() -> np.ndarray:
    """Ảnh hợp đồng có bảng biểu và con dấu đỏ hành chính."""
    img = np.full((220, 300, 3), 248, dtype=np.uint8)
    for y in (22, 42, 62):
        img[y : y + 5, 20:180] = (25, 25, 25)
    # Khung bảng
    img[90:93, 20:170] = 20
    img[155:158, 20:170] = 20
    img[90:158, 20:23] = 20
    img[90:158, 167:170] = 20
    # Con dấu đỏ tròn
    yy, xx = np.ogrid[:220, :300]
    ring = ((yy - 130) ** 2 + (xx - 240) ** 2 >= 14**2) & ((yy - 130) ** 2 + (xx - 240) ** 2 <= 22**2)
    img[ring] = (220, 25, 25)
    return img


def _make_receipt_blue_sig_img() -> np.ndarray:
    """Ảnh phiếu thu tối giản có chữ ký mực xanh đậm ở phía dưới."""
    img = np.full((220, 300, 3), 242, dtype=np.uint8)
    img[20:45, 20:280] = (40, 85, 140)  # Thanh tiêu đề xanh đậm đặc trưng
    for y in (70, 95):
        img[y : y + 5, 30:220] = (30, 30, 30)
    for i in range(60):
        sy = int(170 + 8 * np.sin(i * 0.2))
        sx = 180 + i
        img[sy - 1 : sy + 2, sx - 1 : sx + 2] = (15, 55, 215)
    return img


def _make_id_card_face_img() -> np.ndarray:
    """Ảnh thẻ CCCD có khuôn mặt sắc tố da bên trái."""
    img = np.full((220, 300, 3), 235, dtype=np.uint8)
    yy, xx = np.ogrid[:220, :300]
    oval = ((yy - 110) / 40.0) ** 2 + ((xx - 70) / 30.0) ** 2 <= 1.0
    img[oval] = (214, 164, 128)
    img[95:102, 56:64] = (25, 25, 25)
    img[95:102, 76:84] = (25, 25, 25)
    img[60:68, 130:270] = (30, 30, 30)
    return img


def test_multimodal_vaidb_persistence_cross_modal_and_hybrid_rrf(tmp_path: Path) -> None:
    db_path = tmp_path / "vn_docs_mm.vaidb"
    contract = _make_contract_img()
    receipt = _make_receipt_blue_sig_img()
    id_card = _make_id_card_face_img()

    # Vector 512 chiều thuần NumPy chuẩn hóa L2
    vec_c = nhung_mang_anh_512(contract)
    assert vec_c.shape == (512,)
    assert abs(float(np.linalg.norm(vec_c)) - 1.0) < 1e-4

    with KhoDaPhuongThucVAIDB(duong_dan=db_path, tenant_id="acme_vn") as mm:
        r1 = mm.nap_hinh_anh(
            "hop_dong_lao_dong.png",
            contract,
            mo_ta="Hợp đồng lao động công ty công nghệ năm 2026",
        )
        r2 = mm.nap_hinh_anh(
            "phieu_thu_tien_mat.png",
            receipt,
            mo_ta="Phiếu thu tiền mặt kế toán quý 4",
        )
        r3 = mm.nap_hinh_anh(
            "the_cccd_nhan_vien.png",
            id_card,
            mo_ta="Thẻ căn cước công dân hồ sơ nhân sự",
            che_pii_anh=True,
        )
        assert r1["bo_cuc"]["so_dau_do"] >= 1
        assert r1["bo_cuc"]["so_bang"] >= 1
        assert r2["bo_cuc"]["so_chu_ky_xanh"] >= 1
        assert r3["da_che_pii_anh"] is True
        assert r3["bao_cao_pii_anh"]["tieu_chuan"] == "ND13-2023-Visual-PII-Shield"
        assert r3["bao_cao_pii_anh"]["chi_tiet_theo_loai"].get("face", 0) >= 1
        assert mm.so_luong() == 3

    # Mở lại tệp .vaidb từ đĩa để chứng minh lưu trữ bền vững thực sự
    with KhoDaPhuongThucVAIDB(duong_dan=db_path, tenant_id="acme_vn") as reopened:
        assert reopened.so_luong() == 3
        assert len(reopened.danh_sach_anh()) == 3
        assert reopened.thong_ke()["loai_kho"] == "multimodal_vaidb"

        # 1. Truy vấn Văn bản -> Ảnh (tìm theo từ khóa mô tả + thẻ cấu trúc BFS tiếng Việt không dấu)
        txt_hits = reopened.tim_kiem_theo_van_ban("hop dong con dau do", top_k=3)
        assert len(txt_hits) >= 1
        assert txt_hits[0]["ma_anh"] == "hop_dong_lao_dong.png"

        sig_hits = reopened.tim_kiem_theo_van_ban("chu ky muc xanh phieu thu", top_k=3)
        assert len(sig_hits) >= 1
        assert sig_hits[0]["ma_anh"] == "phieu_thu_tien_mat.png"

        # 2. Truy vấn Ảnh -> Ảnh (ảnh hợp đồng có thêm nhiễu nhẹ vẫn khớp hạng #1)
        rng = np.random.default_rng(123)
        noisy_contract = np.clip(contract.astype(np.int16) + rng.integers(-6, 7, size=contract.shape), 0, 255).astype(
            np.uint8
        )
        img_hits = reopened.tim_kiem_theo_anh(noisy_contract, top_k=3)
        assert len(img_hits) == 3
        assert img_hits[0]["ma_anh"] == "hop_dong_lao_dong.png"
        assert img_hits[0]["diem"] > 0.85

        # 3. Truy vấn Lai Đa Phương Thức (Hybrid Multimodal RRF)
        hybrid_hits = reopened.tim_kiem_da_phuong_thuc(
            cau_hoi="phiếu thu chữ ký xanh", anh=receipt, top_k=2, trong_so_anh=0.5
        )
        assert len(hybrid_hits) == 2
        assert hybrid_hits[0]["ma_anh"] == "phieu_thu_tien_mat.png"
        assert hybrid_hits[0]["loai_tim_kiem"] == "hybrid_multimodal_rrf"

        # Xóa ảnh
        assert reopened.xoa_anh("the_cccd_nhan_vien.png") == 1
        assert reopened.so_luong() == 2


def test_multimodal_vaidb_tenant_isolation_and_aes256_gcm(tmp_path: Path) -> None:
    db_file = tmp_path / "shared_mm_vault.vaidb"
    contract = _make_contract_img()
    receipt = _make_receipt_blue_sig_img()

    # Cô lập đa khách thuê trong cùng 1 tệp .vaidb
    with KhoDaPhuongThucVAIDB(duong_dan=db_file, tenant_id="bank_alpha") as ta:
        ta.nap_hinh_anh("doc_01.png", contract, mo_ta="Hồ sơ mật Alpha 777")
    with KhoDaPhuongThucVAIDB(duong_dan=db_file, tenant_id="bank_beta") as tb:
        tb.nap_hinh_anh("doc_01.png", receipt, mo_ta="Hồ sơ mật Beta 888")

    with KhoDaPhuongThucVAIDB(duong_dan=db_file, tenant_id="bank_alpha") as ta_r:
        assert ta_r.so_luong() == 1
        assert ta_r.tim_kiem_theo_van_ban("Beta 888") == []
        assert ta_r.tim_kiem_theo_van_ban("Alpha 777")[0]["ma_anh"] == "doc_01.png"

    if not _has_cryptography():
        return

    # Kiểm thử mã hóa AES-256-GCM tại chỗ (không rò rỉ plaintext trên ổ đĩa)
    enc_db = tmp_path / "encrypted_mm.vaidb"
    secret_key = "Multimodal-VAIDB-Secret-Key-2026!"
    with KhoDaPhuongThucVAIDB(duong_dan=enc_db, tenant_id="sec_org", encryption_key=secret_key) as enc_store:
        enc_store.nap_hinh_anh("mat_01.png", contract, mo_ta="Hợp đồng bí mật Dự án Phượng Hoàng mã 999888777")

    raw_bytes = enc_db.read_bytes()
    assert b"Phuong Hoang" not in raw_bytes
    assert b"999888777" not in raw_bytes

    with pytest.raises(ValueError, match="mã hóa AES-256-GCM"):
        KhoDaPhuongThucVAIDB(duong_dan=enc_db, tenant_id="sec_org")

    with KhoDaPhuongThucVAIDB(duong_dan=enc_db, tenant_id="sec_org", encryption_key=secret_key) as dec_store:
        assert dec_store.so_luong() == 1
        hits = dec_store.tim_kiem_theo_van_ban("Phượng Hoàng 999888777")
        assert len(hits) == 1 and hits[0]["ma_anh"] == "mat_01.png"
        vhits = dec_store.tim_kiem_theo_anh(contract, top_k=1)
        assert len(vhits) == 1 and vhits[0]["ma_anh"] == "mat_01.png"


def test_smart_ocr_deskew_layout_and_vlm_decree13_safe_vqa() -> None:
    # 1. OCR tài liệu thông minh: xoay nghiêng +6° -> tự xoay thẳng + tách dấu đỏ/bảng + che PII NĐ 13
    doc = _make_contract_img()
    tilted = np.clip(np.rint(xoay_anh_song_tuyen(doc, goc_do=6.0, gia_tri_nen=248.0)), 0, 255).astype(np.uint8)
    ocr = TrichXuatVanBanAnh(bat_bao_ve_anh=False)
    res = ocr.phan_tich_tai_lieu_thong_minh(
        tilted,
        tu_xoay_thang=True,
        che_pii_anh=True,
        tra_ve_anh_da_che=True,
    )
    assert abs(res["goc_nghieng_do"] - (-6.0)) <= 1.5
    assert res["co_dau_do"] is True
    assert res["so_bang"] >= 1
    assert res["bao_cao_pii_anh"]["tieu_chuan"] == "ND13-2023-Visual-PII-Shield"
    assert res["bao_cao_pii_anh"]["chi_tiet_theo_loai"].get("red_stamp", 0) >= 1
    assert "anh_da_che_pii" in res

    # 2. VLM có nhận thức bố cục BFS & chế độ hỏi đáp an toàn NĐ 13 (`hoi_dap_anh_an_toan`)
    vlm = MoHinhThiGiacNgonNgu(che_do_offline=True, bat_bao_ve=False)
    ctx = vlm.trich_xuat_ngu_canh_anh(doc)
    assert ctx["co_dau_do"] is True
    assert ctx["so_bang"] >= 1
    assert "con dấu đỏ" in ctx["mo_ta_thi_giac"]

    id_card = _make_id_card_face_img()
    safe_ans = vlm.hoi_dap_anh_an_toan(id_card, "Tài liệu này có những thành phần gì?", che_pii_truoc_khi_gui=True)
    assert safe_ans["da_che_pii_anh"] is True
    assert safe_ans["bao_cao_pii_anh"]["tieu_chuan"] == "ND13-2023-Visual-PII-Shield"
    assert safe_ans["bao_cao_pii_anh"]["chi_tiet_theo_loai"].get("face", 0) >= 1
    assert isinstance(safe_ans["tra_loi"], str) and len(safe_ans["tra_loi"]) > 0

    # Kiểm tra trạng thái trưởng thành minh bạch
    st = kiem_tra_san_sang_production("vietnamese_ai.rag.multimodal.vaidb_multimodal")
    assert st["san_sang_production"] is True
    assert st["tang"] == "core_production"
