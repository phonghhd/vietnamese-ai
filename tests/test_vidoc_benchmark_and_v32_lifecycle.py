"""Kiểm thử Mốc 4: ViDoc-Vision Benchmark v1 (Zero-Mock) & Kiểm toán Tinh gọn Lõi v32.0.0."""

from __future__ import annotations

import types

from vietnamese_ai.cli.main import _tao_parser, cmd_audit_v32, cmd_benchmark_vision
from vietnamese_ai.utils.feature_status import (
    DANH_MUC_LOI_THOI_V32,
    bao_cao_don_dep_v32,
    kiem_tra_tuong_thich_v32,
)
from vietnamese_ai.vision import BoChuanDoThiGiacViDoc, ViDocVisionBenchmark, tinh_cer_wer


def test_vidoc_vision_benchmark_offline_all_5_core_axes() -> None:
    """Chạy thật 5 trục offline của ViDoc-Vision Benchmark v1 và kiểm định ngưỡng chất lượng."""
    assert ViDocVisionBenchmark is BoChuanDoThiGiacViDoc
    cw_perfect = tinh_cer_wer("Hợp đồng dịch vụ 2026", "Hợp đồng dịch vụ 2026")
    assert cw_perfect["cer"] == 0.0 and cw_perfect["wer"] == 0.0
    cw_diff = tinh_cer_wer("Cộng hòa Việt Nam", "Cộng hòa Viet Nam")
    assert 0.0 < cw_diff["cer"] < 0.25 and 0.0 < cw_diff["wer"] <= 0.5

    bench = BoChuanDoThiGiacViDoc()
    res = bench.chay_toan_bo(
        bao_gom_onnx_hub=False,
        cac_goc_deskew=(-8.0, -3.0, 4.0, 9.0),
        so_mau_bo_cuc_moi_lop=2,
        so_tai_lieu_pii=4,
        so_epoch_cnn=8,
    )

    assert res["benchmark"] == "ViDoc-Vision Benchmark v1"
    # 1. Deskew recovery
    assert res["deskew"]["mae_do"] <= 1.5, res["deskew"]
    # 2. Layout BFS (red stamps, blue signatures, tables)
    assert res["layout_bfs"]["dau_do"]["f1"] >= 0.90, res["layout_bfs"]
    assert res["layout_bfs"]["chu_ky_xanh"]["f1"] >= 0.90, res["layout_bfs"]
    assert res["layout_bfs"]["bang_bieu"]["f1"] >= 0.90, res["layout_bfs"]
    # 3. Decree 13 Visual PII Shield
    assert res["visual_pii_shield_nd13"]["overall_sensitive_recall"] >= 0.90, res["visual_pii_shield_nd13"]
    assert 0.5 <= res["visual_pii_shield_nd13"]["avg_surgical_redacted_area_pct"] <= 35.0
    # 4. Multimodal .vaidb AES-256-GCM retrieval + Zero-Plaintext-Leak
    db = res["multimodal_vaidb_aes256"]
    assert db["encrypted_aes256_gcm"] is True
    assert db["zero_plaintext_leak_on_disk"] is True
    assert db["recall_at_5"] >= 0.90, db
    assert db["mrr_at_5"] >= 0.80, db
    # 5. Analytical CNN real convergence
    cnn = res["cnn_convergence"]
    assert cnn["final_loss"] < cnn["initial_loss"], cnn
    assert cnn["test_accuracy"] >= 0.75, cnn


def test_v32_deprecation_audit_and_core_ast_cleanliness() -> None:
    """Đảm bảo lõi Production Core hoàn toàn không phụ thuộc vào bất kỳ module deprecated v32 nào."""
    assert len(DANH_MUC_LOI_THOI_V32) >= 9
    report = bao_cao_don_dep_v32()
    assert report["phien_ban_muc_tieu"] == "32.0.0"
    assert report["tong_so_tep_tinh_gon"] > 0
    assert report["tong_so_dong_ma_tinh_gon"] > 0
    assert report["so_tep_core_da_quet_ast"] >= 30
    assert report["core_sach_khong_phu_thuoc_deprecated"] is True, report["vi_pham_import_trong_core"]

    chk_old = kiem_tra_tuong_thich_v32("vietnamese_ai.edge.webxr_node")
    assert chk_old["tuong_thich_v32"] is False
    assert chk_old["removal_target"] == "32.0.0"
    assert chk_old["thay_the"]

    chk_core = kiem_tra_tuong_thich_v32("vietnamese_ai.vision.detectors")
    assert chk_core["tuong_thich_v32"] is True
    assert chk_core["hanh_dong"] == "keep_in_core"


def test_cli_benchmark_vision_and_audit_v32_wiring(tmp_path) -> None:
    """Kiểm tra đăng ký CLI `vai benchmark-vision` và `vai audit-v32`."""
    parser = _tao_parser()
    ns_v32 = parser.parse_args(["audit-v32", "--json"])
    assert ns_v32.command == "audit-v32"
    bc = cmd_audit_v32(ns_v32)
    assert bc["core_sach_khong_phu_thuoc_deprecated"] is True

    out_json = tmp_path / "vidoc.json"
    ns_vb = parser.parse_args(["benchmark-vision", "--quick", "--output", str(out_json)])
    assert ns_vb.command == "benchmark-vision"
    res = cmd_benchmark_vision(
        types.SimpleNamespace(download_onnx=False, presets="", quick=True, output=str(out_json), json=False)
    )
    assert out_json.is_file()
    assert res["multimodal_vaidb_aes256"]["zero_plaintext_leak_on_disk"] is True
