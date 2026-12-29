"""Kiểm thử Mốc 2: 1-Click ONNX Vision Hub (`vai pull yunet-face / scrfd-2.5g / doclayout-yolo / vietocr-onnx`),
xác minh SHA-256 nghiêm ngặt (fail-closed khi giả mạo), ký HMAC cục bộ và tự động nạp qua `.tu_hub()`."""

from __future__ import annotations

import argparse
import hashlib
import http.server
import json
import threading
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest

from vietnamese_ai.cli.main import cmd_pull
from vietnamese_ai.edge.model_hub import (
    DANH_MUC_MO_HINH_THI_GIAC_ONNX,
    QuanLyMoHinhEdge,
    ThongTinMoHinhThiGiacONNX,
)
from vietnamese_ai.vision import (
    BoNhanDienChuVietONNX,
    BoPhatHienKhuonMat,
    BoPhatHienVatTheONNX,
)


def _start_local_model_server(files: Dict[str, bytes]) -> Tuple[http.server.HTTPServer, str]:
    """Khởi chạy HTTP server cục bộ thật trên cổng ngẫu nhiên phục vụ kiểm thử tải tệp không phụ thuộc mạng ngoài."""

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            key = self.path.lstrip("/")
            if key not in files:
                self.send_response(404)
                self.end_headers()
                return
            body = files[key]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Content-Type", "application/octet-stream")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            return None

    srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    return srv, f"http://127.0.0.1:{port}"


def _build_tiny_yolo_onnx_bytes() -> bytes:
    """Dựng tệp ONNX IRv7/Opset13 hợp lệ (input 1x3x64x64 -> output 1x1x6) chạy thật trên onnxruntime."""
    from tests.test_vision_stage1_stage2 import _build_minimal_doclayout_onnx_bytes

    return _build_minimal_doclayout_onnx_bytes()


def test_vision_onnx_catalog_has_valid_pinned_sha256_and_https_urls() -> None:
    expected_presets = {"yunet-face", "yunet-face-int8", "scrfd-2.5g", "doclayout-yolo", "vietocr-onnx"}
    assert expected_presets.issubset(set(DANH_MUC_MO_HINH_THI_GIAC_ONNX.keys()))

    for name, info in DANH_MUC_MO_HINH_THI_GIAC_ONNX.items():
        assert info.url.startswith("https://"), f"Preset {name} phải dùng HTTPS"
        assert len(info.sha256) == 64 and all(c in "0123456789abcdef" for c in info.sha256), (
            f"Preset {name} phải ghim mã SHA-256 64 ký tự hex"
        )
        for aux in info.tep_phu:
            assert aux["url"].startswith("https://")
            assert len(aux["sha256"]) == 64

    v_ocr = DANH_MUC_MO_HINH_THI_GIAC_ONNX["vietocr-onnx"]
    aux_names = {a["ten_tep"] for a in v_ocr.tep_phu}
    assert aux_names == {"decoder.onnx", "vocab.json"}


def test_vision_hub_download_sha256_verify_tamper_fail_closed_and_multifile_cleanup(tmp_path: Path) -> None:
    onnx_bytes = _build_tiny_yolo_onnx_bytes()
    onnx_sha = hashlib.sha256(onnx_bytes).hexdigest()

    dec_bytes = b"MOCK_DECODER_BYTES_FOR_SHA256_CHECK_2026"
    dec_sha = hashlib.sha256(dec_bytes).hexdigest()
    vocab_bytes = json.dumps("aAàÀảẢãÃáÁạẠăĂâÂđĐeEêÊiIoOôÔơƠuUưƯyY ").encode("utf-8")
    vocab_sha = hashlib.sha256(vocab_bytes).hexdigest()
    tampered_bytes = onnx_bytes[:-1] + bytes([onnx_bytes[-1] ^ 0xFF])

    srv, base_url = _start_local_model_server(
        {
            "doclayout.onnx": onnx_bytes,
            "doclayout_tampered.onnx": tampered_bytes,
            "encoder.onnx": onnx_bytes,
            "decoder.onnx": dec_bytes,
            "vocab.json": vocab_bytes,
        }
    )
    try:
        hub = QuanLyMoHinhEdge(thu_muc_luu=tmp_path / "models", allow_private_url=True)
        hub.danh_muc_thi_giac["doclayout-yolo"] = ThongTinMoHinhThiGiacONNX(
            ma_mo_hinh="doclayout-yolo",
            ten_hien_thi="DocLayout Test ONNX",
            loai="document_layout",
            url=f"{base_url}/doclayout.onnx",
            ten_tep="doclayout.onnx",
            sha256=onnx_sha,
            kich_thuoc_dau_vao=(64, 64),
            dung_luong_mb=0.01,
            ram_toi_thieu_gb=0.1,
            mo_ta="Test preset",
        )
        hub.danh_muc_thi_giac["tampered-test"] = ThongTinMoHinhThiGiacONNX(
            ma_mo_hinh="tampered-test",
            ten_hien_thi="Tampered ONNX",
            loai="face_yunet",
            url=f"{base_url}/doclayout_tampered.onnx",
            ten_tep="tampered.onnx",
            sha256=onnx_sha,  # Khác 1 byte so với tampered_bytes!
            kich_thuoc_dau_vao=(320, 320),
            dung_luong_mb=0.01,
            ram_toi_thieu_gb=0.1,
            mo_ta="Must fail SHA-256",
        )
        hub.danh_muc_thi_giac["vietocr-onnx"] = ThongTinMoHinhThiGiacONNX(
            ma_mo_hinh="vietocr-onnx",
            ten_hien_thi="VietOCR Multi-file Bundle",
            loai="ocr_vn_onnx",
            url=f"{base_url}/encoder.onnx",
            ten_tep="encoder.onnx",
            sha256=onnx_sha,
            kich_thuoc_dau_vao=(32, 256),
            dung_luong_mb=0.02,
            ram_toi_thieu_gb=0.1,
            mo_ta="Multi-file test",
            tep_phu=[
                {"ten_tep": "decoder.onnx", "url": f"{base_url}/decoder.onnx", "sha256": dec_sha},
                {"ten_tep": "vocab.json", "url": f"{base_url}/vocab.json", "sha256": vocab_sha},
            ],
        )

        # 1. Dry-run không ghi tệp
        dry = hub.tai_mo_hinh("doclayout-yolo", chay_that=False)
        assert dry["trang_thai"] == "xem_truoc_dry_run"
        assert dry["da_ton_tai"] is False

        # 2. Tải thật -> SHA-256 khớp + ký HMAC + tim_mo_hinh_thi_giac trả về đường dẫn đúng
        res = hub.tai_mo_hinh("doclayout-yolo", chay_that=True)
        assert res["trang_thai"] == "da_tai_thanh_cong"
        assert res["sha256"] == onnx_sha
        p_cached = hub.tim_mo_hinh_thi_giac("doclayout-yolo")
        assert p_cached is not None and p_cached.is_file()

        ds = {item["ma_mo_hinh"]: item for item in hub.danh_sach_mo_hinh_thi_giac()}
        assert ds["doclayout-yolo"]["da_tai_cuc_bo"] is True
        assert ds["doclayout-yolo"]["hmac_hop_le"] is True

        # 3. Gọi lại trúng cache (da_co_san)
        res2 = hub.tai_mo_hinh("doclayout-yolo", chay_that=True)
        assert res2["trang_thai"] == "da_co_san"

        # 4. Tệp bị sửa 1 byte PHẢI fail-closed và bị xóa sạch khỏi đĩa
        with pytest.raises(ValueError, match="SHA-256"):
            hub.tai_mo_hinh("tampered-test", chay_that=True)
        assert hub.tim_mo_hinh_thi_giac("tampered-test") is None
        assert not (tmp_path / "models" / "vision" / "tampered-test" / "tampered.onnx").exists()

        # 5. Gói đa tệp `vietocr-onnx` tải đủ 3 tệp + xóa sạch toàn bộ khi xoa_mo_hinh
        v_res = hub.tai_mo_hinh("vietocr-onnx", chay_that=True)
        assert v_res["trang_thai"] == "da_tai_thanh_cong"
        assert set(v_res["tep_phu_da_tai"].keys()) == {"decoder.onnx", "vocab.json"}
        assert hub.xoa_mo_hinh("vietocr-onnx:ONNX") is True
        assert hub.tim_mo_hinh_thi_giac("vietocr-onnx") is None
        assert not (tmp_path / "models" / "vision" / "vietocr-onnx" / "decoder.onnx").exists()
        assert not (tmp_path / "models" / "vision" / "vietocr-onnx" / "vocab.json").exists()

        # 6. Tự động nạp trực tiếp vào BoPhatHienVatTheONNX.tu_hub & chạy onnxruntime thật (nếu đã cài)
        try:
            import onnxruntime  # noqa: F401

            has_ort = True
        except ImportError:
            has_ort = False

        if has_ort:
            det = BoPhatHienVatTheONNX.tu_hub(
                "doclayout-yolo", thu_muc_luu=tmp_path / "models", nguong_tin_cay=0.5, strict=True
            )
            det.kich_thuoc_dau_vao = (64, 64)
            rep = det.phat_hien_kem_bao_cao(np.full((128, 128, 3), 240, dtype=np.uint8))
            assert rep["phuong_phap"] == "yolo_onnx"
            assert rep["so_doi_tuong"] == 1 and rep["doi_tuong"][0]["nhan"] == "table"
    finally:
        srv.shutdown()
        srv.server_close()


def test_face_detector_tu_hub_cli_pull_listing_and_vietocr_vocab(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. BoPhatHienKhuonMat.tu_hub khi chưa tải: strict=False -> fallback minh bạch; strict=True -> báo lỗi
    det_soft = BoPhatHienKhuonMat.tu_hub("yunet-face", thu_muc_luu=tmp_path / "empty_hub", strict=False)
    rep = det_soft.phat_hien_kem_bao_cao(np.full((120, 120, 3), 245, dtype=np.uint8))
    assert rep["la_du_phong"] is True

    with pytest.raises(ValueError):
        BoPhatHienKhuonMat.tu_hub("yunet-face", thu_muc_luu=tmp_path / "empty_hub", strict=True)

    # 2. CLI `vai pull --list` & `vai pull yunet-face --dry-run`
    cmd_pull(argparse.Namespace(list=True, model=None, dir=str(tmp_path / "cli_hub"), installed=False, remove=None))
    out_list = capsys.readouterr().out
    assert "yunet-face" in out_list
    assert "doclayout-yolo" in out_list
    assert "vietocr-onnx" in out_list

    kq_dry = cmd_pull(
        argparse.Namespace(
            list=False,
            model="yunet-face",
            quant="auto",
            dry_run=True,
            force=False,
            sha256=None,
            hf_token=None,
            dir=str(tmp_path / "cli_hub"),
            installed=False,
            remove=None,
        )
    )
    assert kq_dry["trang_thai"] == "xem_truoc_dry_run"
    assert kq_dry["sha256_mong_doi"] == DANH_MUC_MO_HINH_THI_GIAC_ONNX["yunet-face"].sha256

    # 3. BoNhanDienChuVietONNX giải mã đầy đủ dấu tiếng Việt & báo lỗi rõ khi thiếu model
    with pytest.raises(FileNotFoundError, match="vai pull vietocr-onnx"):
        BoNhanDienChuVietONNX.tu_hub(thu_muc_luu=tmp_path / "empty_hub", tu_dong_tai=False)

    # Kiểm thử trực tiếp hàm giai_ma_token_ids với bảng ký tự tiếng Việt chuẩn VietOCR
    eng = object.__new__(BoNhanDienChuVietONNX)
    eng.chars = list("aAàÀảẢãÃáÁạẠăĂâÂđĐeEêÊiIoOôÔơƠuUưƯyY ViệtNam")
    target = "Việt Nam"
    ids = [eng.chars.index(ch) + BoNhanDienChuVietONNX.VOCAB_OFFSET for ch in target]
    ids.append(BoNhanDienChuVietONNX.EOS_ID)
    assert eng.giai_ma_token_ids(ids) == "Việt Nam"
