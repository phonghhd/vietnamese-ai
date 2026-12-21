"""P2 Tests: .vaidb AES-256-GCM encryption-at-rest, row-level multi-tenant isolation,
POSIX flock inter-process concurrency, contiguous vector bytes cache, and honest maturity transparency."""

from __future__ import annotations

import multiprocessing as mp
import sqlite3
from pathlib import Path
from typing import Any, Tuple

import numpy as np
import pytest

import vietnamese_ai.zkml as zkml_pkg
from vietnamese_ai.rag.rag_pipeline import RAGPipeline
from vietnamese_ai.rag.vaidb_store import KhoTriThucVAIDB
from vietnamese_ai.utils.feature_status import (
    TrangThaiTinhNang,
    bao_cao_ranh_gioi_he_thong,
    kiem_tra_san_sang_production,
)


def _has_cryptography() -> bool:
    try:
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM  # noqa: F401

        return True
    except ImportError:
        return False


def _mp_worker_write(args: Tuple[str, str, int, int, str]) -> int:
    """Real child process writing concurrently to a shared .vaidb file under POSIX flock."""
    db_path, tenant_id, worker_id, n_items, enc_key = args
    store = KhoTriThucVAIDB(
        duong_dan=db_path,
        kich_thuoc=16,
        tenant_id=tenant_id,
        encryption_key=enc_key or None,
    )
    try:
        rng = np.random.RandomState(1000 + worker_id)
        for i in range(n_items):
            cid = f"w{worker_id}_chunk_{i}"
            vec = rng.randn(16).astype(np.float32)
            store.chen(
                cid,
                vec,
                {
                    "tai_lieu_goc": f"doc_w{worker_id}.txt",
                    "noi_dung": f"Bản ghi đa tiến trình công nhân {worker_id} mục {i}",
                },
            )
        return n_items
    finally:
        store.dong()


@pytest.mark.skipif(not _has_cryptography(), reason="cryptography library required for AES-256-GCM .vaidb tests")
def test_vaidb_aes256_gcm_encryption_no_fts5_leak_and_tamper_fail_closed(tmp_path: Path) -> None:
    db_file = tmp_path / "vault_secret.vaidb"
    secret_key = "Enterprise-KMS-VAIDB-Master-2026!"
    secret_text = "Hợp đồng mật Dự án Sao Mai mã số 999888777 trị giá 999 tỷ đồng tại Hà Nội."

    store = KhoTriThucVAIDB(
        duong_dan=db_file,
        kich_thuoc=8,
        tenant_id="bank_hn",
        encryption_key=secret_key,
    )
    v1 = np.array([1.0, 0.2, 0.3, 0.4, 0.5, 0.1, 0.0, 0.8], dtype=np.float32)
    store.chen("sec_0", v1, {"tai_lieu_goc": "du_an_sao_mai.pdf", "noi_dung": secret_text, "page": 1})
    store.ghi_nhan_tai_lieu(
        ma_tai_lieu="du_an_sao_mai.pdf",
        sha256_noi_dung="abc123",
        so_chunks=1,
        duong_dan_nguon="/secure/vault/du_an_sao_mai.pdf",
        kich_thuoc_bytes=len(secret_text.encode("utf-8")),
        metadata={"classification": "TOP_SECRET_SAO_MAI"},
    )
    stats = store.thong_ke()
    assert stats["encrypted_at_rest"] is True
    assert stats["tenant_id"] == "bank_hn"
    store.dong()

    # 1. Raw disk bytes MUST NOT contain plaintext sensitive content or source path or metadata
    raw_bytes = db_file.read_bytes()
    for forbidden in (b"Sao Mai", b"sao mai", b"999888777", b"TOP_SECRET_SAO_MAI", b"/secure/vault/"):
        assert forbidden not in raw_bytes, f"Plaintext leaked on disk: {forbidden!r}"

    # 2. Unencrypted SQLite FTS5 virtual table MUST remain completely empty (0 rows)
    raw_conn = sqlite3.connect(str(db_file))
    try:
        fts_cnt = raw_conn.execute("SELECT COUNT(*) FROM vai_chunks_fts").fetchone()[0]
        assert fts_cnt == 0, f"Plaintext leaked into vai_chunks_fts ({fts_cnt} rows)!"
        chunk_row = raw_conn.execute("SELECT noi_dung, metadata_json, vector_blob FROM vai_chunks").fetchone()
        assert str(chunk_row[0]).startswith("enc:vaidb:v1:")
        assert str(chunk_row[1]).startswith("enc:vaidb:v1:")
        assert bytes(chunk_row[2]).startswith(b"EVOVEC1")
    finally:
        raw_conn.close()

    # 3. Opening WITHOUT key MUST fail closed
    with pytest.raises(ValueError, match="mã hóa AES-256-GCM"):
        KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=8, tenant_id="bank_hn")

    # 4. Opening WITH WRONG key MUST fail closed
    with pytest.raises(ValueError, match="Giải mã"):
        KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=8, tenant_id="bank_hn", encryption_key="Wrong-Key-999!")

    # 5. Opening WITH RIGHT key decrypts vector search, in-memory lexical search, hybrid search & doc list
    reopened = KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=8, tenant_id="bank_hn", encryption_key=secret_key)
    try:
        assert reopened.so_luong() == 1
        vec_hits = reopened.tim_kiem(v1, top_k=3)
        assert len(vec_hits) == 1
        assert vec_hits[0]["ma"] == "sec_0"
        assert "Sao Mai" in vec_hits[0]["metadata"]["noi_dung"]

        fts_hits = reopened.tim_kiem_fts("Dự án Sao Mai 999", top_k=3)
        assert len(fts_hits) == 1
        assert fts_hits[0]["ma"] == "sec_0"
        assert fts_hits[0]["loai"] == "fts_encrypted_memory"

        docs = reopened.danh_sach_tai_lieu()
        assert len(docs) == 1
        assert docs[0]["ma_tai_lieu"] == "du_an_sao_mai.pdf"
        assert docs[0]["duong_dan_nguon"] == "/secure/vault/du_an_sao_mai.pdf"
        assert docs[0]["metadata"]["classification"] == "TOP_SECRET_SAO_MAI"
    finally:
        reopened.dong()

    # 6. Tampering 1 byte of encrypted vector_blob MUST fail GCM authentication check!
    raw_conn2 = sqlite3.connect(str(db_file))
    try:
        orig_blob = bytearray(raw_conn2.execute("SELECT vector_blob FROM vai_chunks").fetchone()[0])
        orig_blob[-1] ^= 0xFF
        raw_conn2.execute("UPDATE vai_chunks SET vector_blob = ?", (bytes(orig_blob),))
        raw_conn2.commit()
    finally:
        raw_conn2.close()

    with pytest.raises(ValueError, match="Giải mã"):
        KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=8, tenant_id="bank_hn", encryption_key=secret_key)


def test_vaidb_shared_file_row_level_multi_tenant_isolation_and_legacy_migration(tmp_path: Path) -> None:
    # 1. Create a pre-P2 legacy .vaidb schema WITHOUT tenant_id column and verify automatic migration
    legacy_db = tmp_path / "legacy_shared.vaidb"
    conn = sqlite3.connect(str(legacy_db))
    conn.execute("CREATE TABLE vai_meta (khoa TEXT PRIMARY KEY, gia_tri TEXT NOT NULL)")
    conn.execute("INSERT INTO vai_meta VALUES ('kich_thuoc', '4'), ('khoang_cach', 'cosine')")
    conn.execute(
        """
        CREATE TABLE vai_documents (
            ma_tai_lieu TEXT PRIMARY KEY,
            sha256_noi_dung TEXT NOT NULL,
            duong_dan_nguon TEXT,
            kich_thuoc_bytes INTEGER DEFAULT 0,
            so_chunks INTEGER DEFAULT 0,
            metadata_json TEXT DEFAULT '{}',
            cap_nhat_luc TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE vai_chunks (
            ma_chunk TEXT PRIMARY KEY,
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
    legacy_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    conn.execute(
        "INSERT INTO vai_chunks VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
        (
            "legacy_chunk_0",
            "hop_dong_chung.pdf",
            "Tài liệu cũ toàn hệ thống",
            "tai lieu cu toan he thong",
            '{"noi_dung": "Tài liệu cũ toàn hệ thống", "tai_lieu_goc": "hop_dong_chung.pdf"}',
            legacy_vec.tobytes(),
            1.0,
            "2026-01-01T00:00:00Z",
        ),
    )
    conn.commit()
    conn.close()

    # Reopen as global -> legacy row preserved and tenant_id column added!
    store_global = KhoTriThucVAIDB(duong_dan=legacy_db, kich_thuoc=4, tenant_id="global")
    store_a = KhoTriThucVAIDB(duong_dan=legacy_db, kich_thuoc=4, tenant_id="bank_a")
    store_b = KhoTriThucVAIDB(duong_dan=legacy_db, kich_thuoc=4, tenant_id="bank_b")
    try:
        assert store_global.so_luong() == 1
        assert store_a.so_luong() == 0
        assert store_b.so_luong() == 0

        # Insert colliding doc_id AND colliding chunk_id into both bank_a and bank_b
        va = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
        vb = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        store_a.chen("chunk_0", va, {"tai_lieu_goc": "hop_dong_chung.pdf", "noi_dung": "Bí mật ngân hàng Alpha 111"})
        store_a.ghi_nhan_tai_lieu("hop_dong_chung.pdf", "hash_a", 1)

        store_b.chen("chunk_0", vb, {"tai_lieu_goc": "hop_dong_chung.pdf", "noi_dung": "Bí mật ngân hàng Beta 222"})
        store_b.ghi_nhan_tai_lieu("hop_dong_chung.pdf", "hash_b", 1)

        # Reload all 3 views to verify disk-backed isolation
        assert store_global.lam_moi() == 1
        assert store_a.lam_moi() == 1
        assert store_b.lam_moi() == 1

        # Vector search & FTS5 search MUST NEVER cross tenant boundaries
        assert store_a.tim_kiem_fts("Beta 222", top_k=5) == []
        assert store_b.tim_kiem_fts("Alpha 111", top_k=5) == []
        assert store_global.tim_kiem_fts("Alpha 111", top_k=5) == []
        assert store_global.tim_kiem_fts("Beta 222", top_k=5) == []

        hits_a = store_a.tim_kiem_fts("Alpha 111", top_k=5)
        assert len(hits_a) == 1 and hits_a[0]["ma"] == "chunk_0"
        hits_b = store_b.tim_kiem_fts("Beta 222", top_k=5)
        assert len(hits_b) == 1 and hits_b[0]["ma"] == "chunk_0"

        # Deleting colliding doc_id in bank_a MUST NOT touch bank_b or global!
        deleted_a = store_a.xoa_tai_lieu("hop_dong_chung.pdf")
        assert deleted_a == 1
        assert store_a.so_luong() == 0
        assert store_a.da_ton_tai_tai_lieu("hop_dong_chung.pdf") is False

        assert store_b.lam_moi() == 1
        assert store_b.da_ton_tai_tai_lieu("hop_dong_chung.pdf", "hash_b") is True
        assert len(store_b.tim_kiem_fts("Beta 222", top_k=5)) == 1
        assert store_global.lam_moi() == 1

        # xoa_tat_ca() on bank_b MUST NOT delete global rows!
        store_b.xoa_tat_ca()
        assert store_b.so_luong() == 0
        assert store_global.lam_moi() == 1
    finally:
        store_global.dong()
        store_a.dong()
        store_b.dong()


def test_vaidb_inter_process_concurrent_writes_with_flock(tmp_path: Path) -> None:
    db_file = tmp_path / "mp_concurrent.vaidb"
    # Pre-initialize schema once
    init_store = KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=16, tenant_id="shared_team")
    assert init_store.thong_ke()["inter_process_lock"] is True
    init_store.dong()

    enc_key = "MP-Concurrency-Key-2026" if _has_cryptography() else ""
    ctx = mp.get_context("spawn")
    jobs = [(str(db_file), "shared_team", wid, 10, enc_key) for wid in range(4)]
    with ctx.Pool(processes=4) as pool:
        counts = pool.map(_mp_worker_write, jobs)
    assert counts == [10, 10, 10, 10]

    reader = KhoTriThucVAIDB(
        duong_dan=db_file,
        kich_thuoc=16,
        tenant_id="shared_team",
        encryption_key=enc_key or None,
    )
    try:
        assert reader.so_luong() == 40
    finally:
        reader.dong()


def test_vaidb_vector_bytes_cache_invalidation_and_rag_pipeline_forwarding(tmp_path: Path) -> None:
    db_file = tmp_path / "cache_test.vaidb"
    store = KhoTriThucVAIDB(duong_dan=db_file, kich_thuoc=4, tenant_id="team_x")
    try:
        store.chen("c1", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), {"noi_dung": "A"})
        assert store._vec_bytes_cache is None
        # Prime cache and verify mutation invalidates it
        store._vec_bytes_cache = np.ascontiguousarray(store._vectors, dtype="<f4").tobytes()
        cached_ref = store._vec_bytes_cache
        assert cached_ref is not None
        store.chen("c2", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), {"noi_dung": "B"})
        assert store._vec_bytes_cache is None
    finally:
        store.dong()

    # RAGPipeline forwards tenant_id & vaidb_encryption_key
    enc = "Pipeline-Enc-Key-2026" if _has_cryptography() else None
    pipe = RAGPipeline(
        backend="vaidb",
        duong_dan_vaidb=tmp_path / "pipe.vaidb",
        che_do_nhung="hash",
        tenant_id="tenant_legal",
        vaidb_encryption_key=enc,
    )
    try:
        assert pipe.csdl_vector.tenant_id == "tenant_legal"
        assert (pipe.csdl_vector._aesgcm is not None) == (enc is not None)
    finally:
        pipe.csdl_vector.dong()


def test_honest_maturity_transparency_and_zkml_disclosure() -> None:
    # 1. zkml explicit honest disclosure (NOT ZK-SNARK/STARK)
    info = zkml_pkg.THONG_TIN_MINH_BACH
    assert info["la_zk_snark_stark"] is False
    assert "schnorr" in info["co_che_mat_ma"].lower()
    assert "merkle" in info["co_che_mat_ma"].lower()

    # 2. Boundary report categorizes all experimental/simulated modules transparently
    report = bao_cao_ranh_gioi_he_thong()
    exp_groups = {item["nhom"] for item in report["experimental_or_simulated"]}
    for required_exp in (
        "crypto_zkml",
        "distributed",
        "salm",
        "paged_attention",
        "ssm",
        "federated",
        "deep_research",
        "cskh",
        "sdks",
        "evonet_os",
        "web3",
    ):
        assert required_exp in exp_groups, f"Missing honest experimental classification for '{required_exp}'"

    # 3. kiem_tra_san_sang_production separates Production Core from Experimental/Simulated accurately
    for prod_mod in (
        "vietnamese_ai.rag.vaidb_store",
        "vietnamese_ai.rag.legal",
        "vietnamese_ai.crypto.pqc",
        "vietnamese_ai.security.llm_firewall",
    ):
        res: Any = kiem_tra_san_sang_production(prod_mod)
        assert res["san_sang_production"] is True, f"Expected {prod_mod} to be production-ready: {res}"

    for exp_mod in (
        "vietnamese_ai.zkml",
        "vietnamese_ai.distributed.ring_attention",
        "vietnamese_ai.salm",
        "vietnamese_ai.serving.paged_attention",
        "vietnamese_ai.ssm",
        "vietnamese_ai.evonet_os",
        "vietnamese_ai.solutions.cskh",
        "vietnamese_ai.agents.deep_research",
        "vietnamese_ai.sdks",
    ):
        res = kiem_tra_san_sang_production(exp_mod)
        assert res["san_sang_production"] is False, f"Expected {exp_mod} NOT to claim production readiness: {res}"
        assert res["trang_thai"] in (
            TrangThaiTinhNang.EXPERIMENTAL,
            TrangThaiTinhNang.SIMULATED,
            TrangThaiTinhNang.EXTERNAL_DEPENDENCY,
        )
        assert res["canh_bao"]
