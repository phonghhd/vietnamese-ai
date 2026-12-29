"""Kiểm thử Phase 2 Wave 3: Fast Deskew (>10x), Realistic Degraded Vision Benchmarks (IoU + Negative FPR),
External Real Dataset Evaluation & Fail-Closed ONNX Zero-Detection Contract (Zero-Mock).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vietnamese_ai.cli.main import _tao_parser, cmd_benchmark_vision
from vietnamese_ai.vision.benchmark import (
    BoChuanDoThiGiacViDoc,
    _format_onnx_detector_benchmark,
    _khop_khung_iou,
    _suy_giam_anh_scan_thuc_te,
    _tao_anh_tai_lieu_chuan,
)
from vietnamese_ai.vision.image_ops import (
    uoc_luong_goc_nghieng_va_xoay_thang,
    xoay_anh_song_tuyen,
)


def test_fast_deskew_accuracy_and_speed_on_standard_and_a4_scans() -> None:
    """Fast coarse-to-fine coordinate-projection deskew đạt MAE <= 0.75°, p50 < 80ms (260x380) & A4 < 500ms."""
    # Warmup lazy import / allocator once
    _ = xoay_anh_song_tuyen(np.zeros((16, 16), dtype=np.uint8), 1.0)

    h, w = 260, 380
    base = np.full((h, w), 255, dtype=np.uint8)
    for y in range(44, h - 44, 24):
        base[y : y + 7, 46 : w - 46] = 20

    angles = (-10.0, -7.5, -5.0, -2.5, 2.5, 5.0, 7.5, 10.0)
    errs = []
    lats_ms = []
    for gt_deg in angles:
        rot = xoay_anh_song_tuyen(base, gt_deg, gia_tri_nen=255.0)
        t0 = time.perf_counter()
        fixed, est_corr = uoc_luong_goc_nghieng_va_xoay_thang(rot, goc_toi_da=15.0, buoc=0.5)
        lats_ms.append((time.perf_counter() - t0) * 1000.0)
        assert fixed.shape == rot.shape
        errs.append(abs((-est_corr) - gt_deg))

    mae = float(np.mean(errs))
    p50 = float(np.median(lats_ms))
    assert mae <= 0.75, f"Deskew MAE quá cao: {mae:.3f}° (errs={errs})"
    assert p50 < 80.0, f"Fast deskew p50={p50:.2f}ms vượt ngưỡng 80ms trên 260x380"

    # Kiểm tra tốc độ & độ chính xác trên trang scan A4 1200x1600
    a4 = np.full((1600, 1200), 250, dtype=np.uint8)
    for y in range(120, 1480, 42):
        a4[y : y + 12, 100:1100] = 20
    rot_a4 = np.clip(np.rint(xoay_anh_song_tuyen(a4, 6.5, gia_tri_nen=255.0)), 0, 255).astype(np.uint8)
    t_a4 = time.perf_counter()
    fixed_a4, corr_a4 = uoc_luong_goc_nghieng_va_xoay_thang(rot_a4, goc_toi_da=12.0, buoc=0.5)
    a4_ms = (time.perf_counter() - t_a4) * 1000.0
    assert fixed_a4.shape == rot_a4.shape
    assert abs((-corr_a4) - 6.5) <= 0.75, f"A4 deskew corr={corr_a4} lệch quá 0.75° so với -6.5°"
    assert a4_ms < 500.0, f"A4 1200x1600 deskew mất {a4_ms:.2f}ms (> 500ms)"

    # Kiểm tra trang trắng (< 8 pixel tiền cảnh) không chia 0 / không vỡ góc
    blank = np.full((120, 160), 255, dtype=np.uint8)
    fixed_blank, ang_blank = uoc_luong_goc_nghieng_va_xoay_thang(blank)
    assert ang_blank == 0.0
    assert fixed_blank.shape == blank.shape


def test_iou_matching_helper_and_real_degradation_pipeline() -> None:
    """Kiểm chứng khớp khung IoU 1-1 tham lam và phép suy giảm JPEG + bóng đổ + nhiễu thật."""
    # Exact 1-to-1 greedy IoU: 2 GT boxes, 3 pred boxes (1 khớp cao, 1 trùng lặp thành FP, 1 lệch hoàn toàn thành FP)
    gt = [[10, 10, 50, 50], [100, 100, 140, 140]]
    preds = [
        [12, 12, 52, 52],   # Khớp GT[0] (IoU > 0.8)
        [11, 11, 51, 51],   # Trùng GT[0] -> 1-to-1 greedy chỉ khớp tốt nhất, hộp còn lại là FP
        [200, 200, 230, 230],  # Không khớp GT nào -> FP
    ]
    res = _khop_khung_iou(gt, preds, iou_thresh=0.30)
    assert res["tp"] == 1
    assert res["fp"] == 2
    assert res["fn"] == 1
    assert res["mean_matched_iou"] > 0.80
    assert abs(res["precision"] - (1.0 / 3.0)) < 1e-3
    assert abs(res["recall"] - 0.5) < 1e-3

    # Real degradation pipeline (Pillow JPEG + shadow + Gaussian blur + sensor noise)
    rng = np.random.default_rng(99)
    clean, _ = _tao_anh_tai_lieu_chuan(rong=320, cao=400, co_dau_do=True, co_chu_ky_xanh=True, co_bang=True, rng=rng)
    degraded = _suy_giam_anh_scan_thuc_te(
        clean,
        rng,
        skew_deg=3.0,
        jpeg_quality=55,
        noise_sigma=6.0,
        add_shadow=True,
        blur_sigma=0.7,
    )
    assert degraded.dtype == np.uint8
    assert degraded.shape == clean.shape
    assert float(np.mean(np.abs(degraded.astype(np.float32) - clean.astype(np.float32)))) > 5.0


def test_realistic_degraded_document_benchmark_iou_fpr_and_deskew() -> None:
    """Chạy thật trục `realistic_degraded_document` (JPEG + shadow + noise + IoU + negative control FPR)."""
    bench = BoChuanDoThiGiacViDoc()
    res = bench.do_tai_lieu_suy_giam_thuc_te(so_mau_duong=4, so_mau_am=4)

    assert res["benchmark_tier"] == "realistic_degraded_document"
    assert res["degradations"]["shadow_gradient"] is True
    assert 48 <= res["degradations"]["pillow_jpeg_quality_range"][0] <= 72

    # Layout BFS IoU trên ảnh suy giảm thật
    ly = res["layout_iou"]
    assert ly["red_stamp"]["f1"] >= 0.75, ly["red_stamp"]
    assert ly["blue_signature"]["f1"] >= 0.75, ly["blue_signature"]
    assert ly["table_region"]["f1"] >= 0.75, ly["table_region"]
    assert ly["overall"]["mean_matched_iou"] >= 0.60, ly["overall"]

    # Visual PII Shield IoU trên ảnh suy giảm thật
    pii = res["pii_shield_iou"]
    assert pii["overall"]["recall"] >= 0.80, pii["overall"]
    assert pii["overall"]["f1"] >= 0.75, pii["overall"]
    assert pii["overall"]["mean_matched_iou"] >= 0.55, pii["overall"]

    # Negative Control False Positive Rate trên trang sạch bị nhiễu + bóng đổ + JPEG
    assert res["layout_false_positive_rate"] <= 0.25, res["negative_control"]
    assert res["pii_false_positive_rate"] <= 0.25, res["negative_control"]
    assert res["clean_page_false_redaction_area_pct"] <= 5.0, res["negative_control"]

    # Degraded Deskew trên trang nghiêng có bóng đổ + nhiễu + nén JPEG
    assert res["degraded_deskew_mae_do"] <= 1.5, res
    assert res["degraded_deskew_p50_ms"] > 0.0


def test_external_real_dataset_evaluation_from_disk_manifest(tmp_path: Path) -> None:
    """Kiểm thử `do_bo_du_lieu_thuc_te_ngoai` trên tệp JPEG/PNG thật + `manifest.json` (gồm mẫu dương & mẫu âm)."""
    ds_dir = tmp_path / "vn_docs_external"
    (ds_dir / "images").mkdir(parents=True)
    rng = np.random.default_rng(202699)

    samples = []
    # 2 trang dương thực tế lưu dạng JPEG (chất lượng 62) & PNG
    for idx, (ext, jq) in enumerate((("jpg", 62), ("png", 95))):
        img, gt = _tao_anh_tai_lieu_chuan(
            rong=480,
            cao=600,
            co_dau_do=True,
            co_chu_ky_xanh=True,
            co_bang=True,
            co_chan_dung=True,
            rng=rng,
        )
        deg = _suy_giam_anh_scan_thuc_te(
            img,
            rng,
            skew_deg=0.0,
            jpeg_quality=jq,
            noise_sigma=5.0,
            add_shadow=True,
            blur_sigma=0.5,
        )
        rel = f"images/pos_{idx}.{ext}"
        im_pil = Image.fromarray(deg, mode="RGB")
        if ext == "jpg":
            im_pil.save(ds_dir / rel, format="JPEG", quality=jq)
        else:
            im_pil.save(ds_dir / rel, format="PNG")
        samples.append({"image": rel, "skew_deg": 0.0, "boxes": gt["boxes"]})

    # 2 trang âm sạch (chỉ văn bản + bảng, 0 dấu đỏ / 0 chữ ký / 0 khuôn mặt)
    for idx in range(2):
        clean_img, clean_gt = _tao_anh_tai_lieu_chuan(
            rong=480,
            cao=600,
            co_dau_do=False,
            co_chu_ky_xanh=False,
            co_bang=True,
            co_chan_dung=False,
            rng=rng,
        )
        deg_neg = _suy_giam_anh_scan_thuc_te(
            clean_img,
            rng,
            skew_deg=0.0,
            jpeg_quality=58,
            noise_sigma=5.0,
            add_shadow=True,
            blur_sigma=0.5,
        )
        rel = f"images/neg_{idx}.jpg"
        Image.fromarray(deg_neg, mode="RGB").save(ds_dir / rel, format="JPEG", quality=58)
        samples.append({"image": rel, "boxes": clean_gt["boxes"]})

    manifest = {"dataset_name": "vn-admin-sample-v1", "samples": samples}
    (ds_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    bench = BoChuanDoThiGiacViDoc()
    assert bench.evaluate_external_dataset == bench.do_bo_du_lieu_thuc_te_ngoai
    ext_res = bench.do_bo_du_lieu_thuc_te_ngoai(ds_dir, iou_thresh=0.30)

    assert ext_res["benchmark_tier"] == "real_external_dataset"
    assert ext_res["dataset_name"] == "vn-admin-sample-v1"
    assert ext_res["num_samples"] == 4
    assert ext_res["per_label_iou"]["red_stamp"]["f1"] >= 0.80, ext_res["per_label_iou"]
    assert ext_res["per_label_iou"]["blue_signature"]["f1"] >= 0.80, ext_res["per_label_iou"]
    assert ext_res["per_label_iou"]["table_region"]["f1"] >= 0.80, ext_res["per_label_iou"]
    assert ext_res["per_label_iou"]["face"]["f1"] >= 0.80, ext_res["per_label_iou"]
    assert ext_res["negative_control"]["negative_samples"] == 2
    assert ext_res["negative_control"]["layout_false_positive_rate"] <= 0.25
    assert ext_res["negative_control"]["pii_false_positive_rate"] <= 0.25
    assert ext_res["deskew"]["so_mau"] == 2
    assert ext_res["deskew"]["mae_do"] <= 1.0

    # Chống path traversal trong manifest.json
    bad_dir = tmp_path / "bad_ds"
    bad_dir.mkdir()
    (bad_dir / "manifest.json").write_text(
        json.dumps({"dataset_name": "bad", "samples": [{"image": "../escape.jpg", "boxes": []}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="vượt ra ngoài"):
        bench.do_bo_du_lieu_thuc_te_ngoai(bad_dir)


def test_chay_toan_bo_honest_tiers_and_cli_dataset_dir_wiring(tmp_path: Path) -> None:
    """Kiểm tra gắn nhãn `benchmark_tier` trung thực trên mọi trục và nối dây CLI `--dataset-dir`."""
    ds_dir = tmp_path / "mini_ext"
    ds_dir.mkdir()
    img, gt = _tao_anh_tai_lieu_chuan(rong=360, cao=460, co_dau_do=True, co_chu_ky_xanh=True, co_bang=True)
    Image.fromarray(img, mode="RGB").save(ds_dir / "doc0.jpg", format="JPEG", quality=75)
    (ds_dir / "manifest.json").write_text(
        json.dumps({"dataset_name": "cli-mini", "samples": [{"image": "doc0.jpg", "boxes": gt["boxes"]}]}),
        encoding="utf-8",
    )

    out_json = tmp_path / "cli_report.json"
    parser = _tao_parser()
    ns = parser.parse_args(
        ["benchmark-vision", "--quick", "--dataset-dir", str(ds_dir), "--output", str(out_json)]
    )
    assert ns.command == "benchmark-vision"
    assert ns.dataset_dir == str(ds_dir)

    res = cmd_benchmark_vision(ns)
    assert out_json.is_file()
    assert res["benchmark"] == "ViDoc-Vision Benchmark v1"
    for axis in ("deskew", "layout_bfs", "visual_pii_shield_nd13", "multimodal_vaidb_aes256", "cnn_convergence"):
        assert res[axis]["benchmark_tier"] == "synthetic_micro", f"Thiếu tier trên {axis}"
    assert res["onnx_vision_hub"]["benchmark_tier"] == "onnx_runtime_throughput_only"
    assert res["realistic_degraded_document"]["benchmark_tier"] == "realistic_degraded_document"
    assert res["external_real_dataset"]["benchmark_tier"] == "real_external_dataset"
    assert res["external_real_dataset"]["dataset_name"] == "cli-mini"


def test_onnx_zero_detection_fail_closed_contract() -> None:
    """Đảm bảo ONNX detector ra 0 detections KHÔNG BAO GIỜ giả mạo `detection_verified=True` hay `accuracy_evaluated=True`."""
    zero_det = _format_onnx_detector_benchmark(
        loai="face_yunet",
        kich_thuoc_dau_vao=(320, 320),
        dung_luong_mb=0.23,
        sha256_verified=True,
        pull_or_cache_ms=1.2,
        load_ms=4.5,
        p50_ms=6.0,
        p95_ms=7.2,
        so_vong_lap=10,
        last_detections=0,
    )
    assert zero_det["benchmark_tier"] == "onnx_runtime_throughput_only"
    assert zero_det["trang_thai"] == "throughput_only_zero_detections"
    assert zero_det["detection_verified"] is False
    assert zero_det["accuracy_evaluated"] is False
    assert zero_det["warning"] == "zero_detections_on_probe_image_accuracy_not_verified"

    pos_det = _format_onnx_detector_benchmark(
        loai="document_layout",
        kich_thuoc_dau_vao=(640, 640),
        dung_luong_mb=39.2,
        sha256_verified=True,
        pull_or_cache_ms=1.0,
        load_ms=25.0,
        p50_ms=45.0,
        p95_ms=None,
        so_vong_lap=5,
        last_detections=3,
    )
    assert pos_det["benchmark_tier"] == "onnx_runtime_throughput_only"
    assert pos_det["trang_thai"] == "verified_real_onnx"
    assert pos_det["detection_verified"] is True
    assert pos_det["accuracy_evaluated"] is False
    assert "warning" not in pos_det
