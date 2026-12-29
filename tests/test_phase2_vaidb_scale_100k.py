"""Phase 2 — Wave 1 Regression & 100,000-Chunk Encrypted Scale Suite for KhoTriThucVAIDB (`.vaidb`).

Verifies:
1. Encrypted HMAC-SHA256 Blind-Index FTS5 (`vai_chunks_blind_fts`) correctness, BM25 ranking,
   Vietnamese accented & unaccented search, ZERO plaintext leakage in `.vaidb` + `.vaidb-wal`,
   strict cross-tenant blind-token disjointness & non-starvation, delete cleanup, and legacy fallback/backfill.
2. True incremental delta updates in `chen_batch()`, `xoa()`, and `xoa_tai_lieu()` with ZERO calls
   to `_nap_bo_nho_dem_vector()`.
3. Lazy metadata mode (`tai_metadata_luoi=True`), `them_tai_lieu()` non-duplication of `page_content`,
   and cached C-level `_chu_ky_tap_ids()`.
4. Real 100,000-chunk (`dim=128`, AES-256-GCM encrypted, `tai_metadata_luoi=True`) end-to-end scale test
   measuring ingest throughput, DB size, encrypted FTS p50/p95 (< 100 ms), vector p50/p95 (< 150 ms),
   incremental single-chunk delete (< 50 ms), reopen latency, and zero plaintext leak on disk/WAL.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import time
from pathlib import Path
from typing import Any, List
from unittest.mock import patch

import numpy as np
import pytest

from vietnamese_ai.rag.vaidb_store import (
    _VAIDB_ENC_TEXT_PREFIX,
    _VAIDB_ENC_VEC_MAGIC,
    _VAIDB_LEGACY_KDF_ITERS,
    _VAIDB_LEGACY_KDF_SALT,
    KhoTriThucVAIDB,
    _derive_vaidb_aes_key,
)


def _has_cryptography() -> bool:
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: F401

        return True
    except ImportError:
        return False


def _read_db_and_wal_bytes(db_file: Path) -> bytes:
    """Read raw bytes of both `.vaidb` and `.vaidb-wal` (if present)."""
    buf = bytearray()
    if db_file.exists():
        buf.extend(db_file.read_bytes())
    wal_file = Path(f"{db_file}-wal")
    if wal_file.exists():
        buf.extend(wal_file.read_bytes())
    return bytes(buf)


# =============================================================================
# 1. Encrypted Blind-Index FTS5 Correctness, Security, Tenant Disjointness & Legacy Backfill
# =============================================================================


@pytest.mark.skipif(not _has_cryptography(), reason="cryptography required for AES-256-GCM blind-index FTS5")
def test_encrypted_blind_index_vietnamese_bm25_security_tenant_disjointness_and_deletes(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "blind_fts_security.vaidb"
    key = "Phase2-Wave1-BlindIndex-Master-Key-2026!"
    rng = np.random.RandomState(2026)

    store_a = KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=16, tenant_id="tenant_alpha", encryption_key=key)
    store_b = KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=16, tenant_id="tenant_beta", encryption_key=key)
    try:
        shared_secret_text = (
            "Điều 105 Bộ luật Lao động 2019 quy định thời giờ làm việc bình thường "
            "và mật mã dự án Phượng Hoàng XQ998877 tại Hà Nội."
        )
        # Tenant A: 70 matching documents (> old FTS LIMIT 50) + distinct BM25 ranking test docs
        ids_a: List[str] = []
        metas_a: List[dict[str, Any]] = []
        for i in range(70):
            ids_a.append(f"a_doc_{i}")
            metas_a.append(
                {
                    "tai_lieu_goc": f"doc_alpha_{i // 10}.pdf",
                    "noi_dung": f"Hợp đồng bảo mật khách hàng Alpha số {i}: {shared_secret_text}",
                }
            )
        ids_a.append("a_top_bm25")
        metas_a.append(
            {
                "tai_lieu_goc": "doc_luat_dac_biet.pdf",
                "noi_dung": (
                    "Thuế giá trị gia tăng và hóa đơn điện tử theo Nghị định 123/2020/NĐ-CP "
                    "quy định rõ thuế suất thuế giá trị gia tăng hóa đơn điện tử mã đặc biệt VNGTGT42."
                ),
            }
        )
        ids_a.append("a_weak_bm25")
        metas_a.append(
            {
                "tai_lieu_goc": "doc_tin_tuc.pdf",
                "noi_dung": "Bản tin tổng hợp cuối năm nhắc thoáng qua từ thuế và nông nghiệp lâm nghiệp.",
            }
        )
        store_a.chen_batch(ids_a, rng.randn(len(ids_a), 16).astype(np.float32), metas_a)

        # Tenant B indexes the EXACT SAME text as Tenant A!
        store_b.chen(
            "b_shared_0",
            rng.randn(16).astype(np.float32),
            {"tai_lieu_goc": "doc_beta_shared.pdf", "noi_dung": shared_secret_text},
        )
        store_b.chen(
            "b_shared_1",
            rng.randn(16).astype(np.float32),
            {"tai_lieu_goc": "doc_beta_shared.pdf", "noi_dung": f"Bản sao thứ hai: {shared_secret_text}"},
        )

        # 1a. Verify accented AND unaccented Vietnamese queries find exact BM25-ranked results
        hits_acc = store_a.tim_kiem_fts("thuế giá trị gia tăng hóa đơn điện tử VNGTGT42", top_k=3)
        assert len(hits_acc) >= 1
        assert hits_acc[0]["ma"] == "a_top_bm25"
        assert hits_acc[0]["loai"] == "fts5_blind_index"
        if len(hits_acc) >= 2:
            assert hits_acc[0]["diem"] >= hits_acc[1]["diem"]

        hits_unacc = store_a.tim_kiem_fts("thue gia tri gia tang hoa don dien tu vngtgt42", top_k=3)
        assert len(hits_unacc) >= 1
        assert hits_unacc[0]["ma"] == "a_top_bm25"
        assert hits_unacc[0]["loai"] == "fts5_blind_index"

        # 1b. Non-starvation: Tenant A has 70 matches, Tenant B MUST still retrieve BOTH of its docs!
        hits_b_acc = store_b.tim_kiem_fts("Phượng Hoàng XQ998877 thời giờ làm việc", top_k=5)
        assert len(hits_b_acc) == 2, f"Tenant B starved by Tenant A: {hits_b_acc}"
        assert {h["ma"] for h in hits_b_acc} == {"b_shared_0", "b_shared_1"}
        assert all(h["loai"] == "fts5_blind_index" for h in hits_b_acc)

        hits_b_unacc = store_b.tim_kiem_fts("phuong hoang xq998877 thoi gio lam viec", top_k=5)
        assert {h["ma"] for h in hits_b_unacc} == {"b_shared_0", "b_shared_1"}

        # 1c. Raw SQLite inspection BEFORE closing (live WAL + main DB):
        #     - vai_chunks_fts MUST be 100% empty (0 rows)
        #     - Tenant A and Tenant B indexing identical text MUST share ZERO blind tokens!
        raw_conn = sqlite3.connect(str(db_file))
        try:
            assert raw_conn.execute("SELECT COUNT(*) FROM vai_chunks_fts").fetchone()[0] == 0
            toks_a_str = raw_conn.execute(
                "SELECT blind_tokens FROM vai_chunks_blind_fts WHERE tenant_id = 'tenant_alpha' AND ma_chunk = ?",
                (store_a._chunk_pk("a_doc_0"),),
            ).fetchone()[0]
            toks_b_str = raw_conn.execute(
                "SELECT blind_tokens FROM vai_chunks_blind_fts WHERE tenant_id = 'tenant_beta' AND ma_chunk = ?",
                (store_b._chunk_pk("b_shared_0"),),
            ).fetchone()[0]
            set_a = set(str(toks_a_str).split())
            set_b = set(str(toks_b_str).split())
            assert len(set_a) > 10 and len(set_b) > 10
            overlap = set_a & set_b
            assert overlap == set(), f"Cross-tenant blind token collision detected: {overlap}"
        finally:
            raw_conn.close()

        # 1d. ZERO plaintext leak across BOTH `.vaidb` AND `.vaidb-wal` (while WAL is active!)
        raw_disk = _read_db_and_wal_bytes(db_file)
        for canary in (
            b"Ph\xc6\xb0\xe1\xbb\xa3ng Ho\xc3\xa0ng",
            b"Phuong Hoang",
            b"phuong hoang",
            b"XQ998877",
            b"xq998877",
            b"VNGTGT42",
            b"vngtgt42",
            b"Lao \xc4\x91\xe1\xbb\x99ng",
            b"lao dong",
            b"h\xc3\xb3a \xc4\x91\xc6\xa1n",
            b"hoa don",
        ):
            assert canary not in raw_disk, f"Plaintext canary leaked to .vaidb/.vaidb-wal: {canary!r}"

        # 1e. xoa() and xoa_tai_lieu() MUST remove blind tokens so deleted docs NEVER reappear
        assert store_a.xoa("a_top_bm25") is True
        assert store_a.tim_kiem_fts("VNGTGT42", top_k=5) == []

        removed = store_b.xoa_tai_lieu("doc_beta_shared.pdf")
        assert removed == 2
        assert store_b.tim_kiem_fts("XQ998877", top_k=5) == []
        # Tenant A's rows remain completely untouched
        assert len(store_a.tim_kiem_fts("XQ998877", top_k=5)) == 5
    finally:
        store_a.dong()
        store_b.dong()

    # Check raw bytes again after checkpoint/close
    raw_after_close = _read_db_and_wal_bytes(db_file)
    for canary in (b"XQ998877", b"VNGTGT42", b"Phuong Hoang", b"lao dong"):
        assert canary not in raw_after_close


@pytest.mark.skipif(not _has_cryptography(), reason="cryptography required")
def test_legacy_encrypted_db_transparent_fallback_and_blind_index_backfill(tmp_path: Path) -> None:
    """Older encrypted `.vaidb` with empty `vai_chunks_blind_fts` falls back transparently and backfills cleanly."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    legacy_db = tmp_path / "legacy_no_blind.vaidb"
    pw = "Legacy-Encrypted-Backfill-2026!"
    aes = AESGCM(_derive_vaidb_aes_key(pw, salt=_VAIDB_LEGACY_KDF_SALT, iterations=_VAIDB_LEGACY_KDF_ITERS))
    vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    def _enc_t(val: str, aad: str) -> str:
        n = b"1234567890ab"
        return _VAIDB_ENC_TEXT_PREFIX + base64.urlsafe_b64encode(
            n + aes.encrypt(n, val.encode("utf-8"), aad.encode("utf-8"))
        ).decode("ascii")

    n_v = b"abcdefghijkl"
    v_blob = _VAIDB_ENC_VEC_MAGIC + n_v + aes.encrypt(n_v, vec.tobytes(), b"vaidb-vec:global:leg_1")
    conn = sqlite3.connect(str(legacy_db))
    try:
        conn.execute("CREATE TABLE vai_meta (khoa TEXT PRIMARY KEY, gia_tri TEXT NOT NULL)")
        conn.execute("INSERT INTO vai_meta VALUES ('kich_thuoc', '4'), ('khoang_cach', 'cosine'), ('encrypted_at_rest', '1')")
        conn.execute(
            """
            CREATE TABLE vai_chunks (
                ma_chunk TEXT PRIMARY KEY,
                tenant_id TEXT NOT NULL DEFAULT 'global',
                ma_tai_lieu TEXT NOT NULL,
                noi_dung TEXT NOT NULL,
                noi_dung_khong_dau TEXT NOT NULL,
                metadata_json TEXT NOT NULL,
                vector_blob BLOB NOT NULL,
                vector_norm REAL NOT NULL,
                cap_nhat_luc TEXT NOT NULL
            )
            """
        )
        txt = "Hồ sơ pháp lý cũ Dự án Bạch Đằng mã LEGACY771"
        conn.execute(
            "INSERT INTO vai_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                "leg_1",
                "global",
                "doc_leg",
                _enc_t(txt, "vaidb-txt:global:leg_1"),
                _enc_t("ho so phap ly cu du an bach dang ma legacy771", "vaidb-kd:global:leg_1"),
                _enc_t(json.dumps({"noi_dung": txt}, ensure_ascii=False), "vaidb-meta:global:leg_1"),
                v_blob,
                1.0,
                "2026-01-01T00:00:00Z",
            ),
        )
        conn.commit()
    finally:
        conn.close()

    # Open in lazy mode too -> transparent fallback still finds legacy doc!
    store = KhoTriThucVAIDB(duong_dan=legacy_db, kich_thuoc=4, encryption_key=pw, tai_metadata_luoi=True)
    try:
        hits_fallback = store.tim_kiem_fts("Bạch Đằng LEGACY771", top_k=3)
        assert len(hits_fallback) == 1
        assert hits_fallback[0]["ma"] == "leg_1"
        assert hits_fallback[0]["loai"] == "fts_encrypted_memory"

        # Backfill blind index -> subsequent queries switch to O(log N) fts5_blind_index!
        n_indexed = store.xay_dung_lai_blind_index()
        assert n_indexed == 1

        hits_blind = store.tim_kiem_fts("bach dang legacy771", top_k=3)
        assert len(hits_blind) == 1
        assert hits_blind[0]["ma"] == "leg_1"
        assert hits_blind[0]["loai"] == "fts5_blind_index"
    finally:
        store.dong()


# =============================================================================
# 2. Incremental Delta Update Proof (ZERO _nap_bo_nho_dem_vector() on mutations)
# =============================================================================


@pytest.mark.skipif(not _has_cryptography(), reason="cryptography required")
def test_incremental_delta_updates_zero_full_table_reloads(tmp_path: Path) -> None:
    db_file = tmp_path / "delta_updates.vaidb"
    key = "Phase2-Delta-Update-Key-2026!"
    rng = np.random.RandomState(77)

    store = KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=16, tenant_id="delta_org", encryption_key=key)
    try:
        reload_calls = {"count": 0}
        orig_reload = store._nap_bo_nho_dem_vector

        def _spy_reload() -> None:
            reload_calls["count"] += 1
            return orig_reload()

        with patch.object(store, "_nap_bo_nho_dem_vector", side_effect=_spy_reload):
            # 1. Batch insert 50 chunks across 5 docs
            vecs1 = rng.randn(50, 16).astype(np.float32)
            ids1 = [f"c_{i}" for i in range(50)]
            metas1 = [
                {"tai_lieu_goc": f"doc_{i // 10}", "noi_dung": f"Điều khoản ban đầu mục {i} mã INITTOK{i}"}
                for i in range(50)
            ]
            store.chen_batch(ids1, vecs1, metas1)
            assert reload_calls["count"] == 0, "chen_batch() MUST NOT call _nap_bo_nho_dem_vector()"
            assert store.so_luong() == 50

            # 2. Batch update existing IDs + append new IDs in a single chen_batch()
            vec_updated_5 = np.ones(16, dtype=np.float32)
            vec_new_50 = -np.ones(16, dtype=np.float32)
            store.chen_batch(
                ["c_5", "c_50"],
                np.vstack([vec_updated_5, vec_new_50]),
                [
                    {"tai_lieu_goc": "doc_0", "noi_dung": "Điều khoản đã cập nhật mã UPDATEDTOK5"},
                    {"tai_lieu_goc": "doc_5", "noi_dung": "Điều khoản mới bổ sung mã NEWTOK50"},
                ],
            )
            assert reload_calls["count"] == 0
            assert store.so_luong() == 51
            # Old blind token for c_5 MUST be gone; new token MUST match c_5
            assert store.tim_kiem_fts("INITTOK5", top_k=5) == []
            upd_hits = store.tim_kiem_fts("UPDATEDTOK5", top_k=5)
            assert len(upd_hits) == 1 and upd_hits[0]["ma"] == "c_5"
            # Vector search finds updated vector for c_5 at #1
            v_hits = store.tim_kiem(vec_updated_5, top_k=1)
            assert v_hits[0]["ma"] == "c_5" and v_hits[0]["diem"] > 0.999

            # 3. Single deletes (first, middle, last) via xoa() — O(1) swap-with-last, 0 reloads
            assert store.xoa("c_0") is True
            assert store.xoa("c_25") is True
            assert store.xoa("c_50") is True
            assert reload_calls["count"] == 0, "xoa() MUST NOT call _nap_bo_nho_dem_vector()"
            assert store.so_luong() == 48
            assert store.tim_kiem_fts("INITTOK0", top_k=5) == []
            assert store.tim_kiem_fts("INITTOK25", top_k=5) == []
            assert store.tim_kiem_fts("NEWTOK50", top_k=5) == []

            # 4. Document delete via xoa_tai_lieu() — boolean mask compaction, 0 reloads
            deleted_doc1 = store.xoa_tai_lieu("doc_1")
            assert deleted_doc1 == 10
            assert reload_calls["count"] == 0, "xoa_tai_lieu() MUST NOT call _nap_bo_nho_dem_vector()"
            assert store.so_luong() == 38
            assert store.tim_kiem_fts("INITTOK15", top_k=5) == []

            # Remaining vector & FTS queries remain 100% consistent in RAM
            assert store.tim_kiem(vec_updated_5, top_k=1)[0]["ma"] == "c_5"
            assert store.tim_kiem_fts("INITTOK49", top_k=1)[0]["ma"] == "c_49"
            # Check _id_to_idx bijection invariant
            assert len(store._id_to_idx) == len(store._ids) == store._vectors.shape[0] == 38
            for idx, cid in enumerate(store._ids):
                assert store._id_to_idx[cid] == idx
    finally:
        store.dong()

    # Reopen from disk -> exact same 38 items & vectors & FTS results!
    reopened = KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=16, tenant_id="delta_org", encryption_key=key)
    try:
        assert reopened.so_luong() == 38
        assert reopened.tim_kiem(np.ones(16, dtype=np.float32), top_k=1)[0]["ma"] == "c_5"
        assert reopened.tim_kiem_fts("UPDATEDTOK5", top_k=3)[0]["ma"] == "c_5"
        assert reopened.tim_kiem_fts("INITTOK15", top_k=3) == []
        assert reopened.tim_kiem_fts("INITTOK25", top_k=3) == []
    finally:
        reopened.dong()


# =============================================================================
# 3. Lazy Metadata Mode (`tai_metadata_luoi=True`), Deduplication & Cached Signature
# =============================================================================


@pytest.mark.skipif(not _has_cryptography(), reason="cryptography required")
def test_lazy_metadata_mode_page_content_dedup_and_cached_sig(tmp_path: Path) -> None:
    db_file = tmp_path / "lazy_meta.vaidb"
    key = "Phase2-Lazy-Metadata-Key-2026!"

    # Write via them_tai_lieu() and verify SQLite metadata_json does NOT duplicate page_content
    writer = KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=64, encryption_key=key, tai_metadata_luoi=True)
    try:
        assert writer.thong_ke()["tai_metadata_luoi"] is True
        writer.them_tai_lieu(
            "doc_nd13",
            "Nghị định 13/2023/NĐ-CP yêu cầu thông báo vi phạm dữ liệu cá nhân trong 72 giờ cho Bộ Công an.",
            metadata={"linh_vuc": "du_lieu"},
        )
        writer.them_tai_lieu(
            "doc_ld2019",
            "Điều 105 Bộ luật Lao động 2019 quy định thời giờ làm việc bình thường không quá 08 giờ mỗi ngày.",
            metadata={"linh_vuc": "lao_dong"},
        )
        assert len(writer._metadata) == 0, "tai_metadata_luoi=True MUST NOT hold metadata dicts in RAM!"

        # Inspect decrypted metadata_json directly in SQLite: page_content must NOT be stored twice!
        row_meta_enc = writer._conn.execute(
            "SELECT metadata_json FROM vai_chunks WHERE ma_chunk = 'doc_nd13'"
        ).fetchone()["metadata_json"]
        raw_meta = json.loads(writer._dec_text(str(row_meta_enc), "vaidb-meta:global:doc_nd13"))
        assert "noi_dung" in raw_meta
        assert "page_content" not in raw_meta, "SQLite metadata_json should not duplicate page_content == noi_dung"

        # Read APIs transparently provide both noi_dung and lazy page_content
        m = writer.lay_metadata("doc_nd13")
        assert m is not None and "72 giờ" in m["noi_dung"] and m["page_content"] == m["noi_dung"]

        # Cached _chu_ky_tap_ids() invalidates on mutation
        sig1 = writer._chu_ky_tap_ids()
        assert writer._cached_sig == sig1
        assert writer._chu_ky_tap_ids() == sig1
        writer.them_tai_lieu("doc_dn2020", "Luật Doanh nghiệp 2020 cấp Giấy chứng nhận trong 03 ngày làm việc.")
        assert writer._cached_sig is None
        sig2 = writer._chu_ky_tap_ids()
        assert sig2 != sig1
    finally:
        writer.dong()

    # Reopen in lazy mode -> _metadata stays empty while tim_kiem, tim_kiem_fts, tim_kiem_lai, bo_loc all work!
    reader = KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=64, encryption_key=key, tai_metadata_luoi=True)
    try:
        assert reader.so_luong() == 3
        assert len(reader._metadata) == 0

        vec_hits = reader.tim_kiem("thời giờ làm việc 08 giờ", top_k=2)
        assert vec_hits and vec_hits[0]["ma"] == "doc_ld2019"
        assert "Điều 105" in vec_hits[0]["metadata"]["noi_dung"]
        assert vec_hits[0]["metadata"]["page_content"] == vec_hits[0]["metadata"]["noi_dung"]

        fts_hits = reader.tim_kiem_fts("vi pham du lieu ca nhan 72 gio", top_k=2)
        assert fts_hits and fts_hits[0]["ma"] == "doc_nd13"
        assert fts_hits[0]["loai"] == "fts5_blind_index"
        assert "Bộ Công an" in fts_hits[0]["metadata"]["noi_dung"]

        hybrid_hits = reader.tim_kiem_lai("dữ liệu cá nhân 72 giờ", top_k=2, bo_loc={"linh_vuc": "du_lieu"})
        assert len(hybrid_hits) == 1 and hybrid_hits[0]["ma"] == "doc_nd13"
        assert len(reader._metadata) == 0
    finally:
        reader.dong()


# =============================================================================
# 4. REAL 100,000-Chunk Encrypted Scale Benchmark & Regression Test
# =============================================================================


@pytest.mark.skipif(not _has_cryptography(), reason="cryptography required for 100k encrypted scale test")
def test_real_100k_chunks_encrypted_scale_benchmark(tmp_path: Path) -> None:
    """Ingest 100,000 encrypted chunks (dim=128, lazy metadata) and enforce strict latency & security SLAs."""
    n_total = 100_000
    dim = 128
    batch_size = 10_000
    db_file = tmp_path / "scale_100k_encrypted.vaidb"
    key = "Phase2-100K-Scale-Encrypted-VAIDB-2026!"

    # Realistic Vietnamese legal clause templates (high-DF shared terms + domain diversity)
    templates = (
        "Điều {art} Bộ luật Lao động 2019 quy định hợp đồng lao động thời giờ làm việc nghỉ ngơi khoản {cl} mục {sec} hồ sơ {doc}.",
        "Điều {art} Luật Đất đai 2024 quy định quyền sử dụng đất giấy chứng nhận bảng giá đất khoản {cl} mục {sec} hồ sơ {doc}.",
        "Điều {art} Nghị định 13/2023/NĐ-CP quy định bảo vệ dữ liệu cá nhân thông báo vi phạm khoản {cl} mục {sec} hồ sơ {doc}.",
        "Điều {art} Luật Doanh nghiệp 2020 quy định đăng ký thành lập công ty cổ phần điều lệ khoản {cl} mục {sec} hồ sơ {doc}.",
        "Điều {art} Luật Thuế giá trị gia tăng quy định hóa đơn điện tử chứng từ khấu trừ thuế khoản {cl} mục {sec} hồ sơ {doc}.",
        "Điều {art} Luật Bảo hiểm xã hội 2024 quy định mức đóng chế độ hưu trí trợ cấp khoản {cl} mục {sec} hồ sơ {doc}.",
        "Điều {art} Bộ luật Dân sự 2015 quy định nghĩa vụ hợp đồng bồi thường thiệt hại lãi suất khoản {cl} mục {sec} hồ sơ {doc}.",
        "Điều {art} Luật Thương mại quy định phạt vi phạm giao hàng thanh toán tranh chấp khoản {cl} mục {sec} hồ sơ {doc}.",
    )

    needles = {
        12_345: (
            "Điều 888 Nghị định bảo mật Sao Mai Phượng Hoàng quy định chế độ kiểm toán lượng tử "
            "mật mã KQ991234 tại thành phố Đà Nẵng.",
            "Sao Mai Phượng Hoàng KQ991234 kiểm toán lượng tử",
            "sao mai phuong hoang kq991234 kiem toan luong tu",
        ),
        54_321: (
            "Điều 777 Thông tư hướng dẫn chuyển giao tài sản số xuyên biên giới mã định danh ZV884512 tại Hải Phòng.",
            "tài sản số xuyên biên giới ZV884512 Hải Phòng",
            "tai san so xuyen bien gioi zv884512 hai phong",
        ),
        88_888: (
            "Điều 666 Quyết định miễn trừ trách nhiệm hợp đồng điện gió ngoài khơi mã WX773109 tại Cần Thơ.",
            "điện gió ngoài khơi WX773109 Cần Thơ",
            "dien gio ngoai khoi wx773109 can tho",
        ),
        99_999: (
            "Điều 555 Quy chế bảo vệ dữ liệu sinh trắc học ngân hàng lõi mã YB662045 tại Thành phố Hồ Chí Minh.",
            "dữ liệu sinh trắc học ngân hàng lõi YB662045",
            "du lieu sinh trac hoc ngan hang loi yb662045",
        ),
    }

    rng = np.random.RandomState(42)
    needle_vecs: dict[int, np.ndarray] = {}

    store = KhoTriThucVAIDB(
        duong_dan=db_file,
        kich_thuoc=dim,
        tenant_id="enterprise_100k",
        encryption_key=key,
        tai_metadata_luoi=True,
    )
    try:
        t_ingest_start = time.perf_counter()
        for start in range(0, n_total, batch_size):
            end = min(start + batch_size, n_total)
            cnt = end - start
            vecs = rng.randn(cnt, dim).astype(np.float32)
            ma_batch: List[str] = []
            meta_batch: List[dict[str, Any]] = []
            for local_i in range(cnt):
                gid = start + local_i
                cid = f"chunk_{gid}"
                ma_batch.append(cid)
                if gid in needles:
                    # Distinct unit-normalized needle vector so vector recall is unambiguous
                    nv = np.zeros(dim, dtype=np.float32)
                    seed_slot = (gid % 32) * 3
                    nv[seed_slot : seed_slot + 4] = 5.0
                    nv += rng.randn(dim).astype(np.float32) * 0.05
                    vecs[local_i] = nv
                    needle_vecs[gid] = nv.copy()
                    txt = needles[gid][0]
                else:
                    tmpl = templates[gid & 7]
                    txt = tmpl.format(
                        art=(gid % 300) + 1,
                        cl=(gid % 12) + 1,
                        sec=(gid % 50) + 1,
                        doc=gid // 100,
                    )
                meta_batch.append({"tai_lieu_goc": f"legal_doc_{gid // 100}", "noi_dung": txt})
            store.chen_batch(ma_batch, vecs, meta_batch)
        ingest_sec = time.perf_counter() - t_ingest_start
        ingest_rate = n_total / max(ingest_sec, 1e-6)

        assert store.so_luong() == n_total
        assert len(store._metadata) == 0, "tai_metadata_luoi=True must keep _metadata empty at 100k scale"

        # Verify ZERO plaintext leak in BOTH .vaidb AND live .vaidb-wal!
        raw_disk_live = _read_db_and_wal_bytes(db_file)
        for canary in (
            b"KQ991234",
            b"ZV884512",
            b"WX773109",
            b"YB662045",
            b"Phuong Hoang",
            b"Sao Mai",
            b"sinh trac hoc",
            b"Lao \xc4\x91\xe1\xbb\x99ng",
        ):
            assert canary not in raw_disk_live, f"Plaintext leaked in .vaidb/.vaidb-wal at 100k scale: {canary!r}"

        # Benchmark 20 encrypted lexical FTS5 queries (both accented + unaccented, including high-DF words!)
        fts_queries = [
            ("Điều 888 " + needles[12_345][1], "chunk_12345"),
            ("dieu 888 " + needles[12_345][2], "chunk_12345"),
            ("Điều 777 " + needles[54_321][1], "chunk_54321"),
            ("dieu 777 " + needles[54_321][2], "chunk_54321"),
            ("Điều 666 " + needles[88_888][1], "chunk_88888"),
            ("dieu 666 " + needles[88_888][2], "chunk_88888"),
            ("Điều 555 " + needles[99_999][1], "chunk_99999"),
            ("dieu 555 " + needles[99_999][2], "chunk_99999"),
        ]
        # Warmup 1 query to populate SQLite OS page cache realistically
        _ = store.tim_kiem_fts(fts_queries[0][0], top_k=5)

        fts_latencies_ms: List[float] = []
        for rep in range(20):
            q_str, expected_id = fts_queries[rep % len(fts_queries)]
            t0 = time.perf_counter()
            res = store.tim_kiem_fts(q_str, top_k=5)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            fts_latencies_ms.append(dt_ms)
            assert len(res) >= 1, f"Expected match for {q_str!r}"
            assert res[0]["ma"] == expected_id, f"Expected {expected_id}, got {res[0]['ma']} for {q_str!r}"
            assert res[0]["loai"] == "fts5_blind_index"
            assert res[0]["metadata"]["noi_dung"] == needles[int(expected_id.split("_")[1])][0]

        fts_p50 = float(np.percentile(fts_latencies_ms, 50))
        fts_p95 = float(np.percentile(fts_latencies_ms, 95))

        # Benchmark 15 encrypted vector search queries at 100,000 chunks
        vec_queries = list(needle_vecs.items())
        _ = store.tim_kiem(vec_queries[0][1], top_k=5)  # Warmup BLAS
        vec_latencies_ms: List[float] = []
        for rep in range(15):
            gid, qv = vec_queries[rep % len(vec_queries)]
            t0 = time.perf_counter()
            vres = store.tim_kiem(qv, top_k=5)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            vec_latencies_ms.append(dt_ms)
            assert len(vres) == 5
            assert vres[0]["ma"] == f"chunk_{gid}"
            assert vres[0]["diem"] > 0.99
            assert vres[0]["metadata"]["noi_dung"] == needles[gid][0]

        vec_p50 = float(np.percentile(vec_latencies_ms, 50))
        vec_p95 = float(np.percentile(vec_latencies_ms, 95))

        # Benchmark incremental single-chunk delete (`xoa`) at 100,000 chunks (< 50 ms!)
        with patch.object(
            store,
            "_nap_bo_nho_dem_vector",
            side_effect=AssertionError("xoa() must NOT reload full table"),
        ):
            t_del = time.perf_counter()
            deleted_ok = store.xoa("chunk_54321")
            del_ms = (time.perf_counter() - t_del) * 1000.0
        assert deleted_ok is True
        assert store.so_luong() == n_total - 1
        assert store.tim_kiem_fts("ZV884512", top_k=5) == []
    finally:
        store.dong()

    db_size_mb = db_file.stat().st_size / (1024.0 * 1024.0)
    wal_path = Path(f"{db_file}-wal")
    wal_size_mb = (wal_path.stat().st_size / (1024.0 * 1024.0)) if wal_path.exists() else 0.0

    # Benchmark reopen from disk in lazy mode
    t_reopen = time.perf_counter()
    reopened = KhoTriThucVAIDB(
        duong_dan=db_file,
        kich_thuoc=dim,
        tenant_id="enterprise_100k",
        encryption_key=key,
        tai_metadata_luoi=True,
    )
    reopen_ms = (time.perf_counter() - t_reopen) * 1000.0
    try:
        assert reopened.so_luong() == n_total - 1
        assert len(reopened._metadata) == 0
        # Verify deleted chunk stays gone and surviving needles are still found in < 100ms
        assert reopened.tim_kiem_fts("ZV884512", top_k=5) == []
        re_fts = reopened.tim_kiem_fts("KQ991234 Phượng Hoàng", top_k=3)
        assert re_fts and re_fts[0]["ma"] == "chunk_12345" and re_fts[0]["loai"] == "fts5_blind_index"
        re_vec = reopened.tim_kiem(needle_vecs[12_345], top_k=3)
        assert re_vec and re_vec[0]["ma"] == "chunk_12345"
    finally:
        reopened.dong()

    print(
        "\n[100K ENCRYPTED .vaidb BENCHMARK]\n"
        f"  Chunks        : {n_total:,} (dim={dim}, AES-256-GCM, lazy_metadata=True)\n"
        f"  Ingest        : {ingest_sec:.2f} s ({ingest_rate:,.0f} chunks/s)\n"
        f"  DB Size       : {db_size_mb:.2f} MB (WAL: {wal_size_mb:.2f} MB)\n"
        f"  Encrypted FTS : p50={fts_p50:.2f} ms, p95={fts_p95:.2f} ms (SLA < 100 ms)\n"
        f"  Vector Search : p50={vec_p50:.2f} ms, p95={vec_p95:.2f} ms (SLA < 150 ms)\n"
        f"  Single Delete : {del_ms:.2f} ms (SLA < 50 ms)\n"
        f"  Reopen (lazy) : {reopen_ms:.1f} ms"
    )

    assert fts_p95 < 100.0, f"Encrypted FTS p95 exceeded 100 ms SLA: {fts_p95:.2f} ms"
    assert vec_p95 < 150.0, f"Encrypted vector search p95 exceeded 150 ms SLA: {vec_p95:.2f} ms"
    assert del_ms < 50.0, f"Incremental xoa() delete exceeded 50 ms SLA: {del_ms:.2f} ms"
