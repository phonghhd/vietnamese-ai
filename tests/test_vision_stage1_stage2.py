"""Kiểm thử toàn diện Giai đoạn 1 + 2 Thị Giác Máy Tính Cạnh (Zero-Mock).

Bao gồm:
1. Xử lý ảnh thuần NumPy (`tich_chap_2d`, `loc_gaussian`, `phat_hien_bien_sobel`,
   `nhi_phan_otsu`, `nhi_phan_thich_nghi`, `uoc_luong_goc_nghieng_va_xoay_thang`,
   `tach_dau_do_va_chu_ky_xanh`, `lam_mo_vung_anh`).
2. Thuật toán BFS & DFS lặp (`tim_thanh_phan_lien_thong_bfs`, `to_loang_dfs`,
   `tim_bo_cuc_tai_lieu_bfs`, `duyet_do_thi_bfs`, `duyet_do_thi_dfs`).
3. Kiểm tra đạo hàm số (Numerical Gradient Check `eps=1e-5`) cho từng lớp trong `MangCNN`,
   huấn luyện hội tụ thật trên tập ảnh 3 lớp và lưu/tải `.npz` zero-pickle.
4. Bộ giải mã YuNet / SCRFD / YOLO11-DocLayout ONNX thật, suy luận `TrinhChayONNXThiGiac`,
   `BoPhatHienKhuonMat` (ONNX / MTCNN kế thừa / Skin-BFS), `BoPhatHienVatTheONNX`
   và Lá chắn Che PII Hình Ảnh theo Nghị định 13/2023/NĐ-CP (`ChePIIHinhAnh`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import pytest

from vietnamese_ai.utils.feature_status import kiem_tra_san_sang_production
from vietnamese_ai.utils.lazy_loader import QuanLyPhuThuoc
from vietnamese_ai.vision import (
    DOCLAYOUT_LABELS,
    BatchNorm2D,
    BoPhatHienKhuonMat,
    BoPhatHienVatTheONNX,
    ChePIIHinhAnh,
    Conv2D,
    GlobalAvgPool2D,
    KhungGioiHan,
    LopTuyenTinh,
    MangCNN,
    MaxPool2D,
    TrinhChayONNXThiGiac,
    chuyen_anh_xam,
    duyet_do_thi_bfs,
    duyet_do_thi_dfs,
    giai_ma_scrfd_outputs,
    giai_ma_toa_do_letterbox,
    giai_ma_yolo_outputs,
    giai_ma_yunet_outputs,
    lam_mo_vung_anh,
    loc_gaussian,
    nhi_phan_otsu,
    nhi_phan_thich_nghi,
    nms_khung,
    phat_hien_bien_sobel,
    resize_letterbox,
    tach_dau_do_va_chu_ky_xanh,
    tich_chap_2d,
    tim_bo_cuc_tai_lieu_bfs,
    tim_thanh_phan_lien_thong_bfs,
    to_loang_dfs,
    uoc_luong_goc_nghieng_va_xoay_thang,
    xoay_anh_song_tuyen,
)


def _numerical_gradient(fn: Callable[[], float], arr: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    """Tính đạo hàm số sai phân trung tâm để kiểm chứng lan truyền ngược giải tích."""
    grad = np.zeros_like(arr, dtype=np.float64)
    it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = float(arr[idx])
        arr[idx] = old + eps
        pos = float(fn())
        arr[idx] = old - eps
        neg = float(fn())
        arr[idx] = old
        grad[idx] = (pos - neg) / (2.0 * eps)
        it.iternext()
    return grad


def _make_synthetic_vn_document(h: int = 240, w: int = 320) -> np.ndarray:
    """Tạo ảnh tài liệu hành chính Việt Nam tổng hợp có dòng chữ, bảng, dấu đỏ và chữ ký xanh."""
    img = np.full((h, w, 3), 248, dtype=np.uint8)
    # 3 dòng văn bản mực đen sắc nét
    for row_y in (24, 46, 68):
        img[row_y : row_y + 6, 20:190] = (25, 25, 25)
    # 1 khối bảng có viền và dòng ngang/dọc liên thông
    img[95:165, 20:180] = (245, 245, 245)
    img[95:98, 20:180] = (20, 20, 20)
    img[162:165, 20:180] = (20, 20, 20)
    img[95:165, 20:23] = (20, 20, 20)
    img[95:165, 177:180] = (20, 20, 20)
    img[128:131, 20:180] = (20, 20, 20)
    img[95:165, 98:101] = (20, 20, 20)
    # 1 con dấu đỏ tròn bên phải
    yy, xx = np.ogrid[:h, :w]
    dist_sq = (yy - 135) ** 2 + (xx - 255) ** 2
    stamp_ring = (dist_sq >= 14**2) & (dist_sq <= 22**2)
    img[stamp_ring] = (215, 28, 28)
    # 1 chữ ký mực bút bi xanh phía dưới bên phải
    for i in range(45):
        sy = int(200 + 6 * np.sin(i * 0.25))
        sx = 220 + i
        img[sy - 1 : sy + 2, sx - 1 : sx + 2] = (20, 60, 205)
    return img


# =============================================================================
# 1. Pure-NumPy Image Processing & BFS/DFS Tests
# =============================================================================
def test_image_ops_conv_gaussian_sobel_and_thresholds() -> None:
    img = np.arange(1, 26, dtype=np.float32).reshape(5, 5)
    kernel = np.array([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [1.0, 0.0, -1.0]], dtype=np.float32)
    conv = tich_chap_2d(img, kernel, stride=1, padding=0)
    assert conv.shape == (3, 3)
    # Mỗi hàng tăng 1 theo trục x -> cột trái trừ cột phải = -2, tổng 3 hàng = -6
    assert np.allclose(conv, -6.0, atol=1e-5)

    # Ảnh 3 kênh
    img3 = np.stack([img, img * 2.0, img * 3.0], axis=-1)
    conv3 = tich_chap_2d(img3, kernel, stride=2, padding=1)
    assert conv3.shape == (3, 3, 3)

    # Lọc Gaussian giảm phương sai nhiễu nhưng bảo toàn ảnh phẳng
    flat = np.full((32, 32), 120.0, dtype=np.float32)
    assert np.allclose(loc_gaussian(flat, kich_thuoc=5, sigma=1.2), 120.0, atol=1e-4)
    rng = np.random.default_rng(7)
    noisy = flat + rng.normal(0.0, 20.0, size=(32, 32)).astype(np.float32)
    smooth = loc_gaussian(noisy, kich_thuoc=5, sigma=1.5)
    assert float(np.std(smooth)) < float(np.std(noisy)) * 0.5

    # Sobel phát hiện biên dọc và biên ngang
    v_edge = np.zeros((32, 32), dtype=np.float32)
    v_edge[:, 16:] = 200.0
    mag, gx, gy = phat_hien_bien_sobel(v_edge)
    assert float(np.max(np.abs(gx[:, 15:17]))) > 400.0
    assert float(np.max(np.abs(gy[2:-2, 2:-2]))) < 1e-3
    assert float(np.max(mag)) > 400.0

    # Otsu tách nhị phân 2 đỉnh sắc nét
    bimodal = np.full((40, 40), 230.0, dtype=np.float32)
    bimodal[10:25, 10:25] = 35.0
    mask_otsu, thresh = nhi_phan_otsu(bimodal, nen_sang=True)
    assert 35.0 <= thresh <= 230.0
    assert mask_otsu[15, 15]
    assert not mask_otsu[2, 2]

    # Nhị phân thích nghi O(HW) chống bóng đổ không đều trên trang giấy
    yy, xx = np.mgrid[:64, :128]
    bg = (110.0 + 1.0 * xx).astype(np.float32)  # Nền thay đổi từ 110 -> 237 (bóng đổ nặng)
    bg[28:36, 15:35] -= 60.0  # Chữ vùng tối
    bg[28:36, 85:105] -= 60.0  # Chữ vùng sáng
    adapt = nhi_phan_thich_nghi(bg, kich_thuoc_cua_so=17, hang_so_c=15.0, nen_sang=True)
    assert bool(adapt[32, 25]) is True
    assert bool(adapt[32, 95]) is True
    assert bool(adapt[5, 5]) is False


def test_deskew_recovers_rotation_angle_and_improves_alignment() -> None:
    doc = np.full((180, 260), 255.0, dtype=np.float32)
    for y in range(25, 155, 22):
        doc[y : y + 5, 35:225] = 15.0
    skewed = xoay_anh_song_tuyen(doc, goc_do=7.0, gia_tri_nen=255.0)
    fixed, recovered_angle = uoc_luong_goc_nghieng_va_xoay_thang(skewed, goc_toi_da=12.0, buoc=0.5)
    assert fixed.shape == doc.shape
    assert abs(recovered_angle - (-7.0)) <= 1.0, f"Góc khôi phục {recovered_angle}° lệch quá 1° so với -7.0°"

    skew_var = float(np.var(np.sum(skewed < 128.0, axis=1)))
    fixed_var = float(np.var(np.sum(fixed < 128.0, axis=1)))
    assert fixed_var > skew_var * 1.4


def test_bfs_connected_components_dfs_flood_fill_and_document_layout() -> None:
    # BFS Connected Components: 3 khối thật + 1 nhiễu 2 pixel + kiểm tra 4 vs 8 kết nối
    mask = np.zeros((40, 40), dtype=bool)
    mask[2:8, 2:8] = True  # Khối 1 (36 px)
    mask[15:20, 20:26] = True  # Khối 2 (30 px)
    mask[20:25, 26:30] = True  # Chạm chéo với Khối 2 tại (19,25)-(20,26)
    mask[35, 35:37] = True  # Nhiễu 2 px < min_area=4

    labels_8, boxes_8 = tim_thanh_phan_lien_thong_bfs(mask, ket_noi=8, dien_tich_toi_thieu=4)
    assert len(boxes_8) == 2
    assert labels_8[35, 35] == 0  # Nhiễu đã bị loại sạch
    _, boxes_4 = tim_thanh_phan_lien_thong_bfs(mask, ket_noi=4, dien_tich_toi_thieu=4)
    assert len(boxes_4) == 3

    # DFS Flood Fill lặp: kiểm tra ảnh lớn 80x80 (6400 px > giới hạn đệ quy Python 1000)
    canvas = np.full((90, 90), 200, dtype=np.uint8)
    canvas[5:85, 5:85] = 40
    canvas[5:85, 45] = 250  # Vách ngăn chia đôi vùng
    filled_img, count = to_loang_dfs(canvas, (10, 10), gia_tri_moi=120, nguong_sai_so=5.0, ket_noi=4)
    assert count == 80 * 40  # Đúng nửa bên trái (x in [5..44], y in [5..84])
    assert int(filled_img[10, 10]) == 120
    assert int(filled_img[10, 60]) == 40  # Nửa bên phải không bị tràn qua vách

    # Phân tích bố cục tài liệu Việt Nam BFS + tách dấu đỏ & chữ ký xanh
    doc = _make_synthetic_vn_document()
    m_red, m_blue = tach_dau_do_va_chu_ky_xanh(doc)
    assert int(np.sum(m_red)) > 200
    assert int(np.sum(m_blue)) > 100
    assert not np.any(m_red & m_blue)

    layout = tim_bo_cuc_tai_lieu_bfs(doc)
    assert len(layout["text_lines"]) >= 3
    assert len(layout["table_regions"]) >= 1
    assert len(layout["red_stamps"]) >= 1
    assert len(layout["blue_signatures"]) >= 1
    assert layout["so_vung_tong"] >= 6


def test_graph_bfs_shortest_path_and_dfs_cycle_detection() -> None:
    graph = {
        "A": ["B", "C"],
        "B": ["D"],
        "C": ["E"],
        "D": ["E"],
        "E": [],
    }
    bfs_res = duyet_do_thi_bfs(graph, "A", dinh_dich="E")
    assert bfs_res["tim_thay_dich"] is True
    assert bfs_res["duong_di_ngan_nhat"] == ["A", "C", "E"]

    dfs_dag = duyet_do_thi_dfs({"A": ["B", "C"], "B": ["D"], "C": [], "D": []}, "A")
    assert dfs_dag["thu_tu_duyet"] == ["A", "B", "D", "C"]
    assert dfs_dag["co_chu_trinh"] is False

    dfs_cyc = duyet_do_thi_dfs({"A": ["B"], "B": ["C"], "C": ["A"]}, "A")
    assert dfs_cyc["co_chu_trinh"] is True


# =============================================================================
# 2. Analytical-Backprop NumPy CNN & Real Training Convergence Tests
# =============================================================================
@pytest.mark.parametrize("stride", [1, 2])
def test_cnn_conv2d_analytical_gradient_matches_numerical(stride: int) -> None:
    rng = np.random.default_rng(100 + stride)
    x = rng.normal(0.0, 1.0, size=(2, 2, 6, 6)).astype(np.float64)
    conv = Conv2D(so_kenh_vao=2, so_kenh_ra=3, kich_thuoc_kernel=3, stride=stride, padding=1, seed=11)
    out = conv.tien(x, huan_luyen=True)
    upstream = rng.normal(0.0, 1.0, size=out.shape).astype(np.float64)
    dx_analytic = conv.lui(upstream)

    def loss_fn() -> float:
        return float(np.sum(conv.tien(x, huan_luyen=False) * upstream))

    dx_num = _numerical_gradient(loss_fn, x)
    dW_num = _numerical_gradient(loss_fn, conv.W)
    db_num = _numerical_gradient(loss_fn, conv.b)

    assert np.max(np.abs(dx_analytic - dx_num)) < 1e-6
    assert np.max(np.abs(conv.dW - dW_num)) < 1e-6
    assert np.max(np.abs(conv.db - db_num)) < 1e-6


def test_cnn_batchnorm_maxpool_gap_linear_gradients_match_numerical() -> None:
    rng = np.random.default_rng(2026)

    # BatchNorm2D
    x_bn = rng.normal(0.3, 1.2, size=(2, 3, 4, 4)).astype(np.float64)
    bn = BatchNorm2D(so_kenh=3)
    bn.gamma[...] = rng.uniform(0.5, 1.5, size=bn.gamma.shape)
    bn.beta[...] = rng.uniform(-0.5, 0.5, size=bn.beta.shape)
    out_bn = bn.tien(x_bn, huan_luyen=True)
    up_bn = rng.normal(0.0, 1.0, size=out_bn.shape)
    dx_bn = bn.lui(up_bn)
    dgamma_a = bn.dgamma.copy()
    dbeta_a = bn.dbeta.copy()

    def bn_loss() -> float:
        # Dùng thống kê batch (huan_luyen=True) không đổi tham số khác
        return float(np.sum(bn.tien(x_bn, huan_luyen=True) * up_bn))

    assert np.max(np.abs(dx_bn - _numerical_gradient(bn_loss, x_bn))) < 1e-6
    assert np.max(np.abs(dgamma_a - _numerical_gradient(bn_loss, bn.gamma))) < 1e-6
    assert np.max(np.abs(dbeta_a - _numerical_gradient(bn_loss, bn.beta))) < 1e-6

    # MaxPool2D (dùng dữ liệu không trùng giá trị max để đạo hàm trơn tại điểm kiểm tra)
    x_mp = rng.normal(0.0, 1.0, size=(2, 2, 4, 4)).astype(np.float64)
    mp = MaxPool2D(kich_thuoc=2, stride=2)
    out_mp = mp.tien(x_mp, huan_luyen=True)
    up_mp = rng.normal(0.0, 1.0, size=out_mp.shape)
    dx_mp = mp.lui(up_mp)
    assert np.max(np.abs(dx_mp - _numerical_gradient(lambda: float(np.sum(mp.tien(x_mp, False) * up_mp)), x_mp))) < 1e-6

    # GlobalAvgPool2D
    x_gap = rng.normal(0.0, 1.0, size=(2, 3, 4, 4)).astype(np.float64)
    gap = GlobalAvgPool2D()
    out_gap = gap.tien(x_gap, huan_luyen=True)
    up_gap = rng.normal(0.0, 1.0, size=out_gap.shape)
    dx_gap = gap.lui(up_gap)
    assert np.max(np.abs(dx_gap - _numerical_gradient(lambda: float(np.sum(gap.tien(x_gap, False) * up_gap)), x_gap))) < 1e-6

    # LopTuyenTinh
    x_lin = rng.normal(0.0, 1.0, size=(3, 5)).astype(np.float64)
    lin = LopTuyenTinh(5, 4, seed=9)
    out_lin = lin.tien(x_lin, huan_luyen=True)
    up_lin = rng.normal(0.0, 1.0, size=out_lin.shape)
    dx_lin = lin.lui(up_lin)
    assert np.max(np.abs(dx_lin - _numerical_gradient(lambda: float(np.sum(lin.tien(x_lin, False) * up_lin)), x_lin))) < 1e-6
    assert np.max(np.abs(lin.dW - _numerical_gradient(lambda: float(np.sum(lin.tien(x_lin, False) * up_lin)), lin.W))) < 1e-6
    assert np.max(np.abs(lin.db - _numerical_gradient(lambda: float(np.sum(lin.tien(x_lin, False) * up_lin)), lin.b))) < 1e-6


def test_mang_cnn_real_training_convergence_and_npz_persistence(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    X_list = []
    y_list = []
    for _ in range(30):
        # Lớp 0: sọc ngang
        img0 = rng.normal(0.0, 0.08, size=(12, 12))
        img0[2:4, :] += 1.0
        img0[8:10, :] += 1.0
        X_list.append(img0)
        y_list.append(0)
        # Lớp 1: sọc dọc
        img1 = rng.normal(0.0, 0.08, size=(12, 12))
        img1[:, 2:4] += 1.0
        img1[:, 8:10] += 1.0
        X_list.append(img1)
        y_list.append(1)
        # Lớp 2: hình vuông tâm
        img2 = rng.normal(0.0, 0.08, size=(12, 12))
        img2[3:9, 3:9] += 1.0
        X_list.append(img2)
        y_list.append(2)

    X = np.stack(X_list, axis=0).astype(np.float32)  # (90, 12, 12) -> tự chuyển (90, 1, 12, 12)
    y = np.array(y_list, dtype=np.int64)

    cnn = MangCNN(so_kenh_vao=1, so_lop=3, so_kenh_an=(6, 12), seed=42)
    hist = cnn.huan_luyen(X, y, so_epoch=20, batch_size=15, lr=1e-2)
    assert hist["loss_cuoi"] < hist["loss_dau"] * 0.45
    assert hist["do_chinh_xac_cuoi"] >= 0.92

    preds_before = cnn.du_doan(X)
    probs_before = cnn.du_doan_xac_suat(X)
    assert float(np.mean(preds_before == y)) >= 0.92

    saved = cnn.luu_trong_so(tmp_path / "vietnamese_cnn_weights.npz")
    with np.load(saved, allow_pickle=False) as raw_npz:
        assert "meta_config" in raw_npz.files

    reloaded = MangCNN.tai_trong_so(saved)
    probs_after = reloaded.du_doan_xac_suat(X)
    assert np.allclose(probs_before, probs_after, atol=1e-6)
    assert np.array_equal(preds_before, reloaded.du_doan(X))


# =============================================================================
# 3. Stage 2: NMS, Letterbox, YuNet/SCRFD/YOLO Decoders & Visual PII Shield
# =============================================================================
def test_nms_and_letterbox_coordinate_roundtrip() -> None:
    b1 = KhungGioiHan(10, 10, 60, 60, nhan="face", do_tin_cay=0.95)
    b2 = KhungGioiHan(12, 12, 62, 62, nhan="face", do_tin_cay=0.80)  # Trùng cao với b1
    b3 = KhungGioiHan(12, 12, 62, 62, nhan="table", do_tin_cay=0.75)  # Nhãn khác
    b4 = KhungGioiHan(120, 120, 170, 170, nhan="face", do_tin_cay=0.70)

    kept_agnostic = nms_khung([b1, b2, b3, b4], nguong_iou=0.45, theo_nhan=False)
    assert len(kept_agnostic) == 2
    assert kept_agnostic[0].do_tin_cay == 0.95

    kept_per_class = nms_khung([b1, b2, b3, b4], nguong_iou=0.45, theo_nhan=True)
    assert len(kept_per_class) == 3

    # Letterbox (240, 480) -> (320, 320): scale = 320/480 = 2/3, new_h = 160, pad_y = 80
    img = np.zeros((240, 480, 3), dtype=np.uint8)
    canvas, meta = resize_letterbox(img, kich_thuoc_dich=(320, 320), gia_tri_dem=114.0)
    assert canvas.shape == (320, 320, 3)
    assert abs(meta["scale"] - (320.0 / 480.0)) < 1e-4
    assert int(meta["pad_y"]) == 80
    assert int(meta["pad_x"]) == 0

    # Roundtrip tọa độ gốc (90, 60, 210, 180)
    sc = meta["scale"]
    lx1, ly1 = 90 * sc + meta["pad_x"], 60 * sc + meta["pad_y"]
    lx2, ly2 = 210 * sc + meta["pad_x"], 180 * sc + meta["pad_y"]
    rx1, ry1, rx2, ry2 = giai_ma_toa_do_letterbox(lx1, ly1, lx2, ly2, meta)
    assert abs(rx1 - 90) <= 1 and abs(ry1 - 60) <= 1
    assert abs(rx2 - 210) <= 1 and abs(ry2 - 180) <= 1


def test_yunet_scrfd_and_yolo_onnx_decoders() -> None:
    meta = {"scale": 1.0, "pad_x": 0.0, "pad_y": 0.0, "orig_h": 320.0, "orig_w": 320.0}
    in_size: Tuple[int, int] = (320, 320)

    # --- YuNet 12-output decoder (strides 8, 16, 32) ---
    cls_list, obj_list, bbox_list, kps_list = [], [], [], []
    for s in (8, 16, 32):
        n = (320 // s) * (320 // s)
        cls_list.append(np.zeros((1, n, 1), dtype=np.float32))
        obj_list.append(np.zeros((1, n, 1), dtype=np.float32))
        bbox_list.append(np.zeros((1, n, 4), dtype=np.float32))
        kps_list.append(np.zeros((1, n, 10), dtype=np.float32))

    # Đặt 1 khuôn mặt thật tại stride 16, ô (row=5, col=6) -> cx=96, cy=80, bw=64, bh=64
    pos = 5 * (320 // 16) + 6
    cls_list[1][0, pos, 0] = 0.92
    obj_list[1][0, pos, 0] = 0.95
    bbox_list[1][0, pos] = [0.0, 0.0, float(np.log(4.0)), float(np.log(4.0))]
    kps_list[1][0, pos] = [-0.5, -0.5, 0.5, -0.5, 0.0, 0.0, -0.4, 0.5, 0.4, 0.5]

    yunet_faces = giai_ma_yunet_outputs(
        [*cls_list, *obj_list, *bbox_list, *kps_list], in_size, meta, nguong_tin_cay=0.6
    )
    assert len(yunet_faces) == 1
    f = yunet_faces[0]
    assert f.nhan == "face" and f.do_tin_cay > 0.9
    assert abs(f.x1 - 64) <= 1 and abs(f.y1 - 48) <= 1 and abs(f.x2 - 128) <= 1 and abs(f.y2 - 112) <= 1
    assert f.diem_moc is not None and len(f.diem_moc) == 5

    # --- SCRFD 9-output decoder (2 anchors/cell, strides 8, 16, 32) ---
    sc_scores, sc_bboxes, sc_kps = [], [], []
    for s in (8, 16, 32):
        n = (320 // s) * (320 // s) * 2
        sc_scores.append(np.zeros((n, 1), dtype=np.float32))
        sc_bboxes.append(np.zeros((n, 4), dtype=np.float32))
        sc_kps.append(np.zeros((n, 10), dtype=np.float32))
    # Stride 16, ô (row=10, col=10), anchor 0 -> center=(160, 160), box ±32 px
    sc_pos = (10 * 20 + 10) * 2
    sc_scores[1][sc_pos, 0] = 0.91
    sc_bboxes[1][sc_pos] = [2.0, 2.0, 2.0, 2.0]  # * stride 16 = 32 px
    sc_kps[1][sc_pos] = [-1.0, -1.0, 1.0, -1.0, 0.0, 0.0, -0.8, 1.0, 0.8, 1.0]
    scrfd_faces = giai_ma_scrfd_outputs([*sc_scores, *sc_bboxes, *sc_kps], in_size, meta, nguong_tin_cay=0.6)
    assert len(scrfd_faces) == 1
    sf = scrfd_faces[0]
    assert abs(sf.x1 - 128) <= 1 and abs(sf.x2 - 192) <= 1
    assert sf.diem_moc is not None and len(sf.diem_moc) == 5

    # --- YOLO11 / DocLayout-YOLO 3 định dạng xuất ONNX ---
    # 1) Ultralytics (1, 4 + 10, N)
    yolo_raw = np.zeros((1, 14, 20), dtype=np.float32)
    yolo_raw[0, :4, 3] = [100.0, 80.0, 80.0, 40.0]  # cx, cy, w, h -> [60, 60, 140, 100]
    yolo_raw[0, 4 + 5, 3] = 0.89  # class 5 = table
    yolo_raw[0, :4, 4] = [102.0, 81.0, 80.0, 40.0]  # trùng lặp NMS với box 3
    yolo_raw[0, 4 + 5, 4] = 0.72
    yolo_raw[0, :4, 7] = [200.0, 40.0, 120.0, 24.0]
    yolo_raw[0, 4 + 0, 7] = 0.85  # class 0 = title

    y_boxes = giai_ma_yolo_outputs(yolo_raw, meta, nhan_lop=DOCLAYOUT_LABELS, nguong_tin_cay=0.4)
    assert len(y_boxes) == 2
    assert {b.nhan for b in y_boxes} == {"table", "title"}

    # 2) Dạng chuyển vị (1, N, 4 + 10)
    y_boxes_t = giai_ma_yolo_outputs(yolo_raw.transpose(0, 2, 1), meta, nhan_lop=DOCLAYOUT_LABELS, nguong_tin_cay=0.4)
    assert len(y_boxes_t) == 2

    # 3) Dạng End-to-End Post-NMS (1, N, 6)
    post_nms = np.array([[[50.0, 50.0, 150.0, 120.0, 0.91, 3.0]]], dtype=np.float32)
    y_boxes_6 = giai_ma_yolo_outputs(post_nms, meta, nhan_lop=DOCLAYOUT_LABELS, nguong_tin_cay=0.4)
    assert len(y_boxes_6) == 1 and y_boxes_6[0].nhan == "figure"


def test_face_detector_skin_bfs_mtcnn_honesty_and_object_detector_fallback() -> None:
    # Ảnh chân dung tổng hợp: nền trắng + vùng khuôn mặt sắc tố da chuẩn YCbCr (R=215, G=165, B=130)
    portrait = np.full((180, 180, 3), 245, dtype=np.uint8)
    yy, xx = np.ogrid[:180, :180]
    face_oval = ((yy - 85) / 36.0) ** 2 + ((xx - 90) / 28.0) ** 2 <= 1.0
    portrait[face_oval] = (215, 165, 130)

    detector = BoPhatHienKhuonMat(che_do="auto")
    report = detector.phat_hien_kem_bao_cao(portrait)
    assert report["phuong_phap"] == "skin_bfs_heuristic"
    assert report["la_du_phong"] is True
    assert report["so_khuon_mat"] >= 1
    assert "onnx" in report["canh_bao"].lower()

    # MTCNN strict=True báo rõ lỗi khuyến nghị YuNet/SCRFD nếu chưa cài facenet-pytorch/mtcnn
    has_mtcnn = False
    try:
        import facenet_pytorch  # noqa: F401

        has_mtcnn = True
    except ImportError:
        try:
            import mtcnn  # noqa: F401

            has_mtcnn = True
        except ImportError:
            pass

    if not has_mtcnn:
        with pytest.raises(RuntimeError, match="yunet_onnx"):
            BoPhatHienKhuonMat(che_do="mtcnn", strict=True)
        # strict=False chuyển dự phòng minh bạch
        mtcnn_soft = BoPhatHienKhuonMat(che_do="mtcnn", strict=False)
        res_soft = mtcnn_soft.phat_hien_kem_bao_cao(portrait)
        assert res_soft["la_du_phong"] is True
        assert "mtcnn" in res_soft["canh_bao"].lower()

    # BoPhatHienVatTheONNX: strict=True yêu cầu tệp .onnx, mặc định fallback sang BFS layout
    with pytest.raises(ValueError, match="duong_dan_onnx"):
        BoPhatHienVatTheONNX(duong_dan_onnx=None, strict=True)

    obj_det = BoPhatHienVatTheONNX(duong_dan_onnx=None)
    doc = _make_synthetic_vn_document()
    obj_rep = obj_det.phat_hien_kem_bao_cao(doc)
    assert obj_rep["phuong_phap"] == "document_layout_bfs_fallback"
    assert obj_rep["so_doi_tuong"] >= 5

    # TrinhChayONNXThiGiac báo FileNotFoundError nếu thiếu tệp
    with pytest.raises(FileNotFoundError):
        TrinhChayONNXThiGiac("/nonexistent/path/model.onnx")


def test_visual_pii_shield_decree13_redacts_all_sensitive_regions() -> None:
    # Tạo ảnh thẻ CCCD/biểu mẫu tổng hợp có: mặt (với chi tiết mắt/miệng), dấu đỏ, chữ ký xanh, mã QR & vùng trống an toàn
    card = np.full((260, 380, 3), 245, dtype=np.uint8)
    # 1. Khuôn mặt chi tiết bên trái
    yy, xx = np.ogrid[:260, :380]
    oval = ((yy - 110) / 42.0) ** 2 + ((xx - 75) / 32.0) ** 2 <= 1.0
    card[oval] = (214, 164, 128)
    card[95:103, 60:68] = (30, 30, 30)  # Mắt trái
    card[95:103, 82:90] = (30, 30, 30)  # Mắt phải
    card[126:132, 65:86] = (150, 60, 60)  # Miệng

    # 2. Con dấu đỏ bên trên phải
    ring = ((yy - 65) ** 2 + (xx - 295) ** 2 >= 14**2) & ((yy - 65) ** 2 + (xx - 295) ** 2 <= 22**2)
    card[ring] = (220, 25, 25)

    # 3. Chữ ký mực xanh phía dưới phải
    for i in range(50):
        sy = int(210 + 7 * np.sin(i * 0.22))
        sx = 250 + i
        card[sy - 1 : sy + 2, sx - 1 : sx + 2] = (15, 55, 210)

    # 4. Mã QR vuông mật độ biên cao ở góc trên giữa
    for qy in range(30, 74, 4):
        for qx in range(170, 214, 4):
            if ((qy // 4) + (qx // 4)) % 2 == 0:
                card[qy : qy + 4, qx : qx + 4] = (15, 15, 15)

    # 5. Vùng số CCCD bổ sung do OCR cung cấp
    cccd_box = KhungGioiHan(140, 145, 245, 165, nhan="cccd_number")
    card[150:160, 145:240:6] = (20, 20, 20)

    shield = ChePIIHinhAnh(
        che_mat=True,
        che_dau_do=True,
        che_chu_ky_xanh=True,
        che_ma_qr_day_dac=True,
        phuong_phap_che="pixelate",
        kich_thuoc_khoi=10,
        le_mo_rong_px=4,
    )
    redacted, bao_cao = shield.che_anh(card, khung_bo_sung=[cccd_box])

    assert bao_cao["tieu_chuan"] == "ND13-2023-Visual-PII-Shield"
    assert bao_cao["tong_so_vung_da_che"] >= 4
    loai = bao_cao["chi_tiet_theo_loai"]
    assert loai.get("face", 0) >= 1
    assert loai.get("red_stamp", 0) >= 1
    assert loai.get("blue_signature", 0) >= 1
    assert loai.get("cccd_number", 0) == 1

    # Pixel bên trong vùng khuôn mặt, dấu đỏ & CCCD phải bị biến đổi không thể khôi phục
    assert not np.array_equal(redacted[85:135, 55:95], card[85:135, 55:95])
    assert not np.array_equal(redacted[45:85, 275:315], card[45:85, 275:315])
    assert not np.array_equal(redacted[145:165, 140:245], card[145:165, 140:245])

    # Vùng nền an toàn góc dưới trái (ngoài mọi PII) phải còn nguyên vẹn 100%
    assert np.array_equal(redacted[215:255, 5:45], card[215:255, 5:45])

    # Kiểm tra phương pháp `box` (che đen tuyệt đối) & `gaussian`
    boxed = lam_mo_vung_anh(card, [cccd_box], phuong_phap="box")
    assert int(np.max(boxed[145:166, 140:246])) == 0
    gauss = lam_mo_vung_anh(card, [cccd_box], kich_thuoc_khoi=7, phuong_phap="gaussian")
    assert not np.array_equal(gauss[145:166, 140:246], card[145:166, 140:246])


def _pb_varint(val: int) -> bytes:
    out = bytearray()
    v = int(val)
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _pb_tag(field_num: int, wire_type: int) -> bytes:
    return _pb_varint((field_num << 3) | wire_type)


def _pb_len(field_num: int, data: bytes) -> bytes:
    return _pb_tag(field_num, 2) + _pb_varint(len(data)) + data


def _pb_int(field_num: int, val: int) -> bytes:
    return _pb_tag(field_num, 0) + _pb_varint(val)


def _build_minimal_doclayout_onnx_bytes() -> bytes:
    """Dựng tệp mô hình ONNX IRv7/Opset13 hợp lệ thuần Python (không cần gói `onnx` nặng)."""

    def _value_info(name: str, dims: Tuple[int, ...]) -> bytes:
        shape_pb = b"".join(_pb_len(1, _pb_int(1, d)) for d in dims)
        tensor_type = _pb_int(1, 1) + _pb_len(2, shape_pb)  # elem_type=FLOAT(1)
        return _pb_len(1, name.encode()) + _pb_len(2, _pb_len(1, tensor_type))

    def _tensor(name: str, dims: Tuple[int, ...], values: Tuple[float, ...]) -> bytes:
        raw = np.array(values, dtype="<f4").tobytes()
        dims_pb = b"".join(_pb_int(1, d) for d in dims)
        return dims_pb + _pb_int(2, 1) + _pb_len(8, name.encode()) + _pb_len(9, raw)

    # AttributeProto: keepdims=0 (INT type=2)
    attr_keepdims = _pb_len(1, b"keepdims") + _pb_int(3, 0) + _pb_int(20, 2)
    n_reduce = (
        _pb_len(1, b"images")
        + _pb_len(2, b"mean_val")
        + _pb_len(4, b"ReduceMean")
        + _pb_len(5, attr_keepdims)
    )
    n_mul = (
        _pb_len(1, b"mean_val")
        + _pb_len(1, b"zero_val")
        + _pb_len(2, b"zero_scalar")
        + _pb_len(4, b"Mul")
    )
    n_add = (
        _pb_len(1, b"det_val")
        + _pb_len(1, b"zero_scalar")
        + _pb_len(2, b"output0")
        + _pb_len(4, b"Add")
    )

    init_det = _tensor("det_val", (1, 1, 6), (8.0, 10.0, 52.0, 54.0, 0.93, 5.0))  # class 5 = table
    init_zero = _tensor("zero_val", (), (0.0,))
    graph = (
        _pb_len(1, n_reduce)
        + _pb_len(1, n_mul)
        + _pb_len(1, n_add)
        + _pb_len(2, b"MiniDocLayoutONNX")
        + _pb_len(5, init_det)
        + _pb_len(5, init_zero)
        + _pb_len(11, _value_info("images", (1, 3, 64, 64)))
        + _pb_len(12, _value_info("output0", (1, 1, 6)))
    )
    opset = _pb_int(2, 13)
    return _pb_int(1, 7) + _pb_len(7, graph) + _pb_len(8, opset)


def test_real_onnxruntime_session_end_to_end_when_available(tmp_path: Path) -> None:
    """Chạy suy luận thật trên `onnxruntime.InferenceSession` khi `onnxruntime` có sẵn."""
    pytest.importorskip("onnxruntime")

    onnx_path = tmp_path / "mini_doclayout.onnx"
    onnx_path.write_bytes(_build_minimal_doclayout_onnx_bytes())

    det = BoPhatHienVatTheONNX(
        duong_dan_onnx=onnx_path,
        kich_thuoc_dau_vao=(64, 64),
        nguong_tin_cay=0.5,
        strict=True,
    )
    img = np.full((128, 128, 3), 240, dtype=np.uint8)
    report = det.phat_hien_kem_bao_cao(img)
    assert report["phuong_phap"] == "yolo_onnx"
    assert report["la_du_phong"] is False
    assert report["so_doi_tuong"] == 1
    assert report["doi_tuong"][0]["nhan"] == "table"
    # Scale 64/128 = 0.5 -> tọa độ (8,10,52,54) quy đổi ngược về (16,20,104,108)
    assert abs(report["doi_tuong"][0]["x1"] - 16) <= 1
    assert abs(report["doi_tuong"][0]["x2"] - 104) <= 1


def test_vision_feature_status_and_dependency_audit_parity() -> None:
    st_ops = kiem_tra_san_sang_production("vietnamese_ai.vision.image_ops")
    st_cnn = kiem_tra_san_sang_production("vietnamese_ai.vision.cnn")
    st_det = kiem_tra_san_sang_production("vietnamese_ai.vision.detectors")

    assert st_ops["san_sang_production"] is True
    assert st_ops["tang"] == "core_production"
    assert st_cnn["san_sang_production"] is True
    assert st_cnn["tang"] == "core_production"
    assert st_det["san_sang_production"] is True
    assert st_det["tang"] == "optional_extension"
    assert st_det["nhom"] == "vision_onnx"

    assert "vision-onnx" in QuanLyPhuThuoc.NHOM_PHU_THUOC
    assert QuanLyPhuThuoc.kiem_tra_xung_dot_phu_thuoc()["hop_le"] is True
    assert chuyen_anh_xam(np.zeros((8, 8, 3), dtype=np.uint8)).shape == (8, 8)
