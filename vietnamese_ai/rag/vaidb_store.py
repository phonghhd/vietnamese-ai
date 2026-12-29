"""KhoTriThucVAIDB (VAIDBStore) - Kho Tri Thức Bền Vững Một Tệp Duy Nhất `.vaidb` (SQLite + FTS5 + Vector Index)."""

from __future__ import annotations

import base64
import contextlib
import hashlib
import heapq
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import threading
import unicodedata
import uuid
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple, Union

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None  # type: ignore

import numpy as np

from vietnamese_ai.rag.vector_store import KetQuaTaiLieu
from vietnamese_ai.utils.feature_status import TrangThaiTinhNang, gan_nhan_tinh_nang

_VAIDB_ENC_TEXT_PREFIX = "enc:vaidb:v1:"
_VAIDB_ENC_VEC_MAGIC = b"EVOVEC1"
_VAIDB_ENC_BLOB_MAGIC = b"EVOENC1"
_VAIDB_BLIND_INDEX_DOMAIN = b"evonet-vaidb-blind-index-fts-v1"
_VAIDB_LEGACY_KDF_SALT = b"evonet-vaidb-aes256gcm-v1"
_VAIDB_LEGACY_KDF_ITERS = 100_000
_VAIDB_DEFAULT_KDF_ITERS = 600_000
_VAIDB_KDF_CACHE: Dict[Tuple[str, bytes, int], bytes] = {}
_VAIDB_KDF_LOCK = threading.Lock()
_RE_VIET_TOK = re.compile(r"[0-9A-Za-zÀ-ỹ_]+")
_RE_ASCII_TOK = re.compile(r"[0-9a-z_]+")
_VIET_COMBINING_TRANS = str.maketrans("", "", "".join(chr(c) for c in range(0x0300, 0x0370)))


def _derive_vaidb_aes_key(
    raw_key: Union[str, bytes],
    salt: bytes = _VAIDB_LEGACY_KDF_SALT,
    iterations: int = _VAIDB_LEGACY_KDF_ITERS,
) -> bytes:
    """Derive a 256-bit AES-GCM key via PBKDF2-HMAC-SHA256 (process-memoized by key, salt, iterations)."""
    raw_bytes = raw_key if isinstance(raw_key, (bytes, bytearray)) else str(raw_key).encode("utf-8")
    if len(raw_bytes) < 8:
        raise ValueError("Khóa mã hóa .vaidb phải có tối thiểu 8 byte.")
    salt_bytes = bytes(salt)
    iters = int(iterations)
    if len(salt_bytes) < 8 or iters < 100_000:
        raise ValueError("Tham số PBKDF2 salt/iterations không hợp lệ cho .vaidb.")
    fp = hashlib.sha256(bytes(raw_bytes)).hexdigest()
    cache_key = (fp, salt_bytes, iters)
    with _VAIDB_KDF_LOCK:
        cached = _VAIDB_KDF_CACHE.get(cache_key)
        if cached is not None:
            return cached
    derived = hashlib.pbkdf2_hmac("sha256", bytes(raw_bytes), salt_bytes, iters, dklen=32)
    with _VAIDB_KDF_LOCK:
        if len(_VAIDB_KDF_CACHE) > 128:
            _VAIDB_KDF_CACHE.clear()
        _VAIDB_KDF_CACHE[cache_key] = derived
    return derived

try:
    import vietnamese_ai_rust as _rust_core  # type: ignore
except ImportError:
    try:
        from vietnamese_ai import vietnamese_ai_rust as _rust_core  # type: ignore
    except ImportError:
        _rust_core = None


def _bo_dau_tieng_viet(van_ban: str) -> str:
    """Chuyển văn bản tiếng Việt sang dạng không dấu viết thường để hỗ trợ tìm kiếm FTS5 linh hoạt."""
    if not van_ban:
        return ""
    if van_ban.isascii():
        return van_ban.lower()
    thay_d = van_ban.replace("đ", "d").replace("Đ", "D")
    khong_dau = unicodedata.normalize("NFD", thay_d).translate(_VIET_COMBINING_TRANS)
    if khong_dau.isascii():
        return khong_dau.lower()
    khong_dau = "".join(ch for ch in khong_dau if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", khong_dau).lower()


def _tao_truy_van_fts5(cau_hoi: str) -> str:
    """Biến câu hỏi tự nhiên tiếng Việt thành biểu thức FTS5 an toàn (tránh lỗi cú pháp ký tự đặc biệt)."""
    tokens = _RE_VIET_TOK.findall(cau_hoi.lower())
    unaccent_tokens = _RE_ASCII_TOK.findall(_bo_dau_tieng_viet(cau_hoi))
    hop_tu: List[str] = []
    seen: Set[str] = set()
    for tok in tokens + unaccent_tokens:
        if len(tok) >= 2 and tok not in seen:
            seen.add(tok)
            hop_tu.append(tok)
    if not hop_tu:
        return ""
    return " OR ".join(f'"{tok}"' for tok in hop_tu[:24])


def _tinh_sha256_chuoi(noi_dung: str) -> str:
    """Tính mã băm SHA-256 cho chuỗi nội dung văn bản."""
    return hashlib.sha256(noi_dung.encode("utf-8")).hexdigest()


@gan_nhan_tinh_nang(
    trang_thai=TrangThaiTinhNang.CORE,
    mo_ta=(
        "Kho tri thức bền vững một tệp duy nhất `.vaidb` kết hợp SQLite WAL, chỉ mục toàn văn FTS5 BM25 "
        "(có dấu & không dấu tiếng Việt), lưu trữ vector float32 và đồng bộ tăng dần theo SHA-256."
    ),
    nhom_extra="core",
)
class KhoTriThucVAIDB:
    """
    Cơ sở dữ liệu tri thức bền vững một tệp duy nhất (`.vaidb`) cho RAG tiếng Việt.

    Tương thích giao diện `CSDLVector`, hỗ trợ mở lại tức thì (~5–15 ms), tìm kiếm vector cosine/L2/IP,
    tìm kiếm toàn văn SQLite FTS5 BM25 (cả tiếng Việt có dấu lẫn không dấu), và cập nhật tăng dần
    theo mã băm SHA-256 mà không cần dựng máy chủ Vector DB rời.
    """

    PHIEN_BAN_DINH_DANG = "vaidb_v1"

    def __init__(
        self,
        duong_dan: Union[str, Path] = "vietnamese_ai_knowledge.vaidb",
        kich_thuoc: int = 384,
        khoang_cach: str = "cosine",
        suc_chua_toi_da: int = 500000,
        tenant_id: str = "global",
        encryption_key: Optional[Union[str, bytes]] = None,
        tai_metadata_luoi: bool = False,
    ) -> None:
        if khoang_cach not in ("cosine", "l2", "inner_product"):
            raise ValueError("khoang_cach phải là: cosine, l2, inner_product")

        self.duong_dan_str = str(duong_dan)
        self.la_bo_nho_tam = self.duong_dan_str == ":memory:"
        self.duong_dan = Path(self.duong_dan_str) if not self.la_bo_nho_tam else Path(":memory:")
        if not self.la_bo_nho_tam:
            self.duong_dan.parent.mkdir(parents=True, exist_ok=True)

        self.kich_thuoc = int(kich_thuoc)
        self.khoang_cach = khoang_cach
        self.suc_chua_toi_da = int(suc_chua_toi_da)
        self._tai_metadata_luoi: bool = bool(tai_metadata_luoi)
        clean_tid = str(tenant_id or "global").strip() or "global"
        if "\x00" in clean_tid or "\x1f" in clean_tid or len(clean_tid) > 96:
            raise ValueError("tenant_id không hợp lệ cho KhoTriThucVAIDB.")
        self.tenant_id = clean_tid

        # Optional AES-256-GCM encryption-at-rest (explicit key or EVONET_VAIDB_ENCRYPTION_KEY)
        raw_enc_key: Optional[Union[str, bytes]] = encryption_key
        if raw_enc_key is None:
            env_key = os.environ.get("EVONET_VAIDB_ENCRYPTION_KEY", "").strip()
            raw_enc_key = env_key if env_key else None
        self._raw_enc_key: Optional[Union[str, bytes]] = raw_enc_key
        self._aesgcm_cls: Optional[Any] = None
        self._aesgcm: Optional[Any] = None
        self._blind_key: Optional[bytes] = None
        self._blind_hmac_prefix: bytes = f"{self.tenant_id}:".encode("utf-8")
        self._blind_token_cache: Dict[str, str] = {}
        self._blind_pair_cache: Dict[str, Tuple[str, Optional[str]]] = {}
        self._encrypted_at_rest: bool = False
        if raw_enc_key is not None:
            raw_bytes = raw_enc_key if isinstance(raw_enc_key, (bytes, bytearray)) else str(raw_enc_key).encode("utf-8")
            if len(raw_bytes) < 8:
                raise ValueError("Khóa mã hóa .vaidb phải có tối thiểu 8 byte.")
            try:
                from cryptography.hazmat.primitives.ciphers.aead import AESGCM
            except ImportError as exc:
                raise RuntimeError(
                    "Mã hóa .vaidb tại chỗ yêu cầu thư viện 'cryptography'. Cài: pip install 'cryptography>=42.0.0'"
                ) from exc
            self._aesgcm_cls = AESGCM

        self._lock = threading.RLock()
        self._ipc_local = threading.local()
        self._ipc_lock_path: Optional[Path] = None if self.la_bo_nho_tam else Path(f"{self.duong_dan_str}.lock")
        self._conn = sqlite3.connect(self.duong_dan_str, timeout=30.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._co_fts5 = False
        self._co_blind_fts = False
        self._blind_fts_ready: Optional[bool] = None

        self._ids: List[str] = []
        self._vectors: Optional[np.ndarray] = None
        self._vector_norms: Optional[np.ndarray] = None
        self._vectors_normed: Optional[np.ndarray] = None
        self._vec_bytes_cache: Optional[bytes] = None
        self._cached_sig: Optional[str] = None
        self._vec_storage: Optional[np.ndarray] = None
        self._norm_storage: Optional[np.ndarray] = None
        self._vec_capacity: int = 0
        self._metadata: List[Dict[str, Any]] = []
        self._id_to_idx: Dict[str, int] = {}
        self._bo_nhung_mac_dinh: Optional[Any] = None

        self._ivf_centroids: Optional[np.ndarray] = None
        self._ivf_buckets: Dict[int, np.ndarray] = {}
        self._ivf_nprobe: int = 3
        self._ivf_dirty: bool = True

        self._hnsw_layers: List[Dict[int, List[int]]] = []
        self._hnsw_entry_point: Optional[int] = None
        self._hnsw_max_level: int = -1
        self._hnsw_m: int = 12
        self._hnsw_ef_construction: int = 64
        self._hnsw_ef_search: int = 48
        self._hnsw_dirty: bool = True

        self._quant_index: Optional[Any] = None
        self._quant_dirty: bool = True

        try:
            self._khoi_tao_luoc_do()
            self._nap_bo_nho_dem_vector()
        except Exception:
            try:
                self._conn.close()
            except Exception:
                pass
            raise

    @contextlib.contextmanager
    def _ipc_write_guard(self) -> Iterator[None]:
        """Thread lock + re-entrant inter-process POSIX flock + SQLite write serialization."""
        with self._lock:
            depth = getattr(self._ipc_local, "depth", 0)
            lock_fp = None
            if depth == 0 and self._ipc_lock_path is not None and _fcntl is not None:
                self._ipc_lock_path.parent.mkdir(parents=True, exist_ok=True)
                lock_fp = open(self._ipc_lock_path, "a+b")
                try:
                    _fcntl.flock(lock_fp.fileno(), _fcntl.LOCK_EX)
                except Exception:
                    lock_fp.close()
                    raise
            self._ipc_local.depth = depth + 1
            try:
                yield
            finally:
                self._ipc_local.depth = depth
                if lock_fp is not None:
                    try:
                        _fcntl.flock(lock_fp.fileno(), _fcntl.LOCK_UN)
                    finally:
                        lock_fp.close()

    def _chunk_pk(self, ma: str) -> str:
        return ma if self.tenant_id == "global" else f"{self.tenant_id}\x1f{ma}"

    def _strip_chunk_pk(self, stored_pk: str) -> str:
        prefix = f"{self.tenant_id}\x1f"
        if self.tenant_id != "global" and stored_pk.startswith(prefix):
            return stored_pk[len(prefix) :]
        return stored_pk

    def _doc_pk(self, ma_tai_lieu: str) -> str:
        return ma_tai_lieu if self.tenant_id == "global" else f"{self.tenant_id}\x1f{ma_tai_lieu}"

    def _strip_doc_pk(self, stored_pk: str) -> str:
        prefix = f"{self.tenant_id}\x1f"
        if self.tenant_id != "global" and stored_pk.startswith(prefix):
            return stored_pk[len(prefix) :]
        return stored_pk

    def _mark_encrypted_at_rest_sql(self) -> None:
        """Ghi nhận cờ `encrypted_at_rest='1'` trong `vai_meta` khi có bản ghi mã hóa."""
        if self._aesgcm is not None and not self._encrypted_at_rest:
            self._conn.execute(
                "INSERT OR REPLACE INTO vai_meta(khoa, gia_tri) VALUES ('encrypted_at_rest', '1')"
            )
            self._encrypted_at_rest = True

    def _enc_text(self, value: str, aad: str) -> str:
        if self._aesgcm is None:
            return value
        nonce = secrets.token_bytes(12)
        ct = self._aesgcm.encrypt(nonce, value.encode("utf-8"), aad.encode("utf-8"))
        return _VAIDB_ENC_TEXT_PREFIX + base64.urlsafe_b64encode(nonce + ct).decode("ascii")

    def _dec_text(self, stored: str, aad: str) -> str:
        if not stored.startswith(_VAIDB_ENC_TEXT_PREFIX):
            if self._aesgcm is not None and self._encrypted_at_rest:
                raise ValueError(
                    "Phát hiện dữ liệu bản rõ (plaintext downgrade) trong tệp .vaidb đã bật mã hóa AES-256-GCM."
                )
            return stored
        if self._aesgcm is None:
            raise ValueError(
                "Tệp .vaidb này chứa dữ liệu mã hóa AES-256-GCM; cần cung cấp encryption_key hoặc EVONET_VAIDB_ENCRYPTION_KEY."
            )
        raw = base64.urlsafe_b64decode(stored[len(_VAIDB_ENC_TEXT_PREFIX) :].encode("ascii"))
        if len(raw) < 12 + 16:
            raise ValueError("Payload văn bản mã hóa trong .vaidb bị cắt cụt/hỏng.")
        nonce, ct = raw[:12], raw[12:]
        try:
            return self._aesgcm.decrypt(nonce, ct, aad.encode("utf-8")).decode("utf-8")
        except Exception as exc:
            raise ValueError(f"Giải mã bản ghi .vaidb thất bại (sai khóa hoặc dữ liệu bị giả mạo): {exc}") from exc

    def _enc_vec(self, vec: np.ndarray, aad: str) -> bytes:
        raw = np.ascontiguousarray(vec, dtype=np.float32).tobytes()
        if self._aesgcm is None:
            return raw
        nonce = secrets.token_bytes(12)
        ct = self._aesgcm.encrypt(nonce, raw, aad.encode("utf-8"))
        return _VAIDB_ENC_VEC_MAGIC + nonce + ct

    def _dec_vec_bytes(self, blob: bytes, aad: str) -> bytes:
        raw_b = bytes(blob)
        if not raw_b.startswith(_VAIDB_ENC_VEC_MAGIC):
            if self._aesgcm is not None and self._encrypted_at_rest:
                raise ValueError(
                    "Phát hiện vector bản rõ (plaintext downgrade) trong tệp .vaidb đã bật mã hóa AES-256-GCM."
                )
            return raw_b
        if self._aesgcm is None:
            raise ValueError(
                "Vector trong tệp .vaidb đã được mã hóa AES-256-GCM; cần cung cấp encryption_key hoặc EVONET_VAIDB_ENCRYPTION_KEY."
            )
        body = raw_b[len(_VAIDB_ENC_VEC_MAGIC) :]
        if len(body) < 12 + 16:
            raise ValueError("Vector mã hóa trong .vaidb bị hỏng.")
        nonce, ct = body[:12], body[12:]
        try:
            return self._aesgcm.decrypt(nonce, ct, aad.encode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Giải mã vector .vaidb thất bại (sai khóa hoặc bị giả mạo): {exc}") from exc

    def _dec_vec(self, blob: bytes, aad: str) -> np.ndarray:
        pt = self._dec_vec_bytes(blob, aad)
        return np.frombuffer(pt, dtype=np.float32).copy()

    def _enc_blob(self, raw: bytes, aad: str) -> bytes:
        raw_b = bytes(raw)
        if self._aesgcm is None:
            return raw_b
        nonce = secrets.token_bytes(12)
        ct = self._aesgcm.encrypt(nonce, raw_b, aad.encode("utf-8"))
        return _VAIDB_ENC_BLOB_MAGIC + nonce + ct

    def _dec_blob(self, blob: bytes, aad: str) -> bytes:
        raw_b = bytes(blob)
        if not raw_b.startswith(_VAIDB_ENC_BLOB_MAGIC):
            if self._aesgcm is not None and self._encrypted_at_rest:
                raise ValueError(
                    "Phát hiện blob chỉ mục bản rõ (plaintext downgrade) trong tệp .vaidb đã bật mã hóa AES-256-GCM."
                )
            return raw_b
        if self._aesgcm is None:
            raise ValueError(
                "Blob chỉ mục trong tệp .vaidb đã được mã hóa AES-256-GCM; cần cung cấp encryption_key hoặc EVONET_VAIDB_ENCRYPTION_KEY."
            )
        body = raw_b[len(_VAIDB_ENC_BLOB_MAGIC) :]
        if len(body) < 12 + 16:
            raise ValueError("Blob chỉ mục mã hóa trong .vaidb bị hỏng.")
        nonce, ct = body[:12], body[12:]
        try:
            return self._aesgcm.decrypt(nonce, ct, aad.encode("utf-8"))
        except Exception as exc:
            raise ValueError(f"Giải mã blob chỉ mục .vaidb thất bại (sai khóa hoặc bị giả mạo): {exc}") from exc

    def _blind_hash_token(self, tok: str) -> str:
        """Tính token mù HMAC-SHA256 gắn phạm vi tenant (`t<16-hex>`) có bộ nhớ đệm nội bộ."""
        assert self._blind_key is not None
        cached = self._blind_token_cache.get(tok)
        if cached is not None:
            return cached
        digest = hmac.new(
            self._blind_key,
            self._blind_hmac_prefix + tok.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()[:16]
        res = "t" + digest
        if len(self._blind_token_cache) < 65536:
            self._blind_token_cache[tok] = res
        return res

    def _tao_blind_tokens_list(self, van_ban: str, max_tokens: int = 512) -> List[str]:
        """Tách từ tiếng Việt có dấu + không dấu thành danh sách token mù HMAC-SHA256 duy nhất theo tenant."""
        if not van_ban or self._blind_key is None:
            return []
        limit = max(1, int(max_tokens))
        seen: Set[str] = set()
        out: List[str] = []
        pair_cache = self._blind_pair_cache
        for tok in _RE_VIET_TOK.findall(van_ban.lower()):
            if len(tok) < 2 and not tok.isdigit():
                continue
            pair = pair_cache.get(tok)
            if pair is None:
                h_acc = self._blind_hash_token(tok)
                h_unacc: Optional[str] = None
                if not tok.isascii():
                    unacc = _bo_dau_tieng_viet(tok)
                    if unacc and unacc != tok and (len(unacc) >= 2 or unacc.isdigit()):
                        h_unacc = self._blind_hash_token(unacc)
                pair = (h_acc, h_unacc)
                if len(pair_cache) < 65536:
                    pair_cache[tok] = pair
            h_acc, h_unacc = pair
            if h_acc not in seen:
                seen.add(h_acc)
                out.append(h_acc)
                if len(out) >= limit:
                    return out
            if h_unacc is not None and h_unacc not in seen:
                seen.add(h_unacc)
                out.append(h_unacc)
                if len(out) >= limit:
                    return out
        return out

    def _tao_blind_tokens(self, van_ban: str, max_tokens: int = 512) -> str:
        """Sinh chuỗi token mù HMAC-SHA256 phân tách bằng dấu cách cho bảng FTS5 `vai_chunks_blind_fts`."""
        toks = self._tao_blind_tokens_list(van_ban, max_tokens=max_tokens)
        return " ".join(toks) if toks else ""

    @staticmethod
    def _chuan_hoa_metadata_luu(meta: Dict[str, Any], tenant_id: str) -> Dict[str, Any]:
        """Tránh lưu trùng lặp toàn văn `noi_dung` và `page_content` khi cả hai giống hệt nhau."""
        out = dict(meta)
        out["tenant_id"] = tenant_id
        if "noi_dung" in out and "page_content" in out and out["page_content"] == out["noi_dung"]:
            del out["page_content"]
        return out

    @staticmethod
    def _hoan_thien_metadata_doc(meta: Dict[str, Any]) -> Dict[str, Any]:
        """Trả về bản sao metadata và tự điền `page_content` lười từ `noi_dung` để tương thích ngược 100%."""
        out = dict(meta)
        if "noi_dung" in out and "page_content" not in out:
            out["page_content"] = out["noi_dung"]
        return out

    def _lay_metadata_nhieu_ma(self, ma_list: List[str]) -> Dict[str, Dict[str, Any]]:
        """Nạp & giải mã metadata chỉ cho danh sách `ma_list` (top-K) khi ở chế độ `tai_metadata_luoi=True`."""
        if not ma_list:
            return {}
        if not self._tai_metadata_luoi:
            res: Dict[str, Dict[str, Any]] = {}
            for ma in ma_list:
                idx = self._id_to_idx.get(ma)
                if idx is not None:
                    res[ma] = self._hoan_thien_metadata_doc(self._metadata[idx])
            return res

        valid_mas = [ma for ma in dict.fromkeys(ma_list) if ma in self._id_to_idx]
        if not valid_mas:
            return {}
        res_lazy: Dict[str, Dict[str, Any]] = {}
        pk_to_ma = {self._chunk_pk(ma): ma for ma in valid_mas}
        pks = list(pk_to_ma.keys())
        for start in range(0, len(pks), 500):
            batch_pks = pks[start : start + 500]
            placeholders = ",".join("?" for _ in batch_pks)
            rows = self._conn.execute(
                f"SELECT ma_chunk, metadata_json FROM vai_chunks WHERE ma_chunk IN ({placeholders}) AND +tenant_id = ?",
                [*batch_pks, self.tenant_id],
            ).fetchall()
            for r in rows:
                stored_pk = str(r["ma_chunk"])
                ma_opt = pk_to_ma.get(stored_pk)
                if ma_opt is None:
                    continue
                aad_meta = f"vaidb-meta:{self.tenant_id}:{stored_pk}"
                meta_str = self._dec_text(str(r["metadata_json"]), aad_meta)
                res_lazy[ma_opt] = self._hoan_thien_metadata_doc(json.loads(meta_str))
        return res_lazy

    def _lay_metadata_theo_idx(self, idx: int) -> Dict[str, Any]:
        """Lấy metadata theo chỉ số nội bộ `idx` (hỗ trợ cả chế độ nạp lười)."""
        if not self._tai_metadata_luoi:
            return self._hoan_thien_metadata_doc(self._metadata[idx])
        ma = self._ids[idx]
        return self._lay_metadata_nhieu_ma([ma]).get(ma, {})

    def _vo_hieu_bo_nho_dem_chi_muc(self) -> None:
        """Vô hiệu hóa bộ nhớ đệm vector chuẩn hóa, chữ ký và cờ dirty của các chỉ mục phụ trợ sau đột biến."""
        self._vectors_normed = None
        self._vec_bytes_cache = None
        self._cached_sig = None
        self._ivf_dirty = True
        self._hnsw_dirty = True
        self._quant_dirty = True

    def _next_chunk_rowid(self) -> int:
        """Lấy `rowid` kế tiếp đồng bộ giữa `vai_chunks`, `vai_chunks_fts` và `vai_chunks_blind_fts`."""
        max_rid = int(self._conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM vai_chunks").fetchone()[0])
        if self._co_fts5:
            fts_rid = int(self._conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM vai_chunks_fts").fetchone()[0])
            if fts_rid > max_rid:
                max_rid = fts_rid
        if self._co_blind_fts:
            bf_rid = int(self._conn.execute("SELECT COALESCE(MAX(rowid), 0) FROM vai_chunks_blind_fts").fetchone()[0])
            if bf_rid > max_rid:
                max_rid = bf_rid
        return max_rid + 1

    def _xoa_fts_theo_rowids(self, rids_pks: List[Tuple[int, str]]) -> None:
        """Xóa các bản ghi FTS5 và Blind-Index FTS5 theo `rowid` trong O(K log N) (có dự phòng DB cũ)."""
        if not rids_pks:
            return
        if self._co_fts5:
            if self._aesgcm is None:
                missed_pks: List[Tuple[str, str]] = []
                for rid, pk in rids_pks:
                    cur = self._conn.execute(
                        "DELETE FROM vai_chunks_fts WHERE rowid = ? AND ma_chunk = ?",
                        (rid, pk),
                    )
                    if cur.rowcount == 0:
                        missed_pks.append((pk, self.tenant_id))
                if missed_pks:
                    self._conn.executemany(
                        "DELETE FROM vai_chunks_fts WHERE ma_chunk = ? AND tenant_id = ?",
                        missed_pks,
                    )
            else:
                self._conn.executemany(
                    "DELETE FROM vai_chunks_fts WHERE rowid = ? AND ma_chunk = ?",
                    rids_pks,
                )
        if self._co_blind_fts:
            self._conn.executemany(
                "DELETE FROM vai_chunks_blind_fts WHERE rowid = ? AND ma_chunk = ?",
                rids_pks,
            )

    def _cap_nhat_blind_df(self, token_counts: Dict[str, int]) -> None:
        """Cập nhật tần suất tài liệu (DF) cho các token mù thuộc `self.tenant_id` nhằm cắt tỉa truy vấn FTS5."""
        if not token_counts:
            return
        self._conn.executemany(
            """
            INSERT INTO vai_blind_df (tenant_id, blind_token, doc_freq)
            VALUES (?, ?, ?)
            ON CONFLICT(tenant_id, blind_token) DO UPDATE SET doc_freq = doc_freq + excluded.doc_freq
            """,
            [(self.tenant_id, tok, int(cnt)) for tok, cnt in token_counts.items()],
        )

    def _khoi_tao_luoc_do(self) -> None:
        """Khởi tạo cấu trúc bảng SQLite, WAL mode, cô lập tenant theo hàng, KDF per-DB salt và bảng ảo FTS5."""
        with self._ipc_write_guard():
            cur = self._conn.cursor()
            if not self.la_bo_nho_tam:
                cur.execute("PRAGMA journal_mode=WAL;")
                cur.execute("PRAGMA synchronous=NORMAL;")
                cur.execute("PRAGMA cache_size=-16000;")
            cur.execute("PRAGMA busy_timeout=10000;")
            cur.execute("PRAGMA temp_store=MEMORY;")

            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS vai_meta (
                    khoa TEXT PRIMARY KEY,
                    gia_tri TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS vai_documents (
                    ma_tai_lieu TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL DEFAULT 'global',
                    sha256_noi_dung TEXT NOT NULL,
                    duong_dan_nguon TEXT,
                    kich_thuoc_bytes INTEGER DEFAULT 0,
                    so_chunks INTEGER DEFAULT 0,
                    metadata_json TEXT DEFAULT '{}',
                    cap_nhat_luc TEXT NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS vai_chunks (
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
            # Safe idempotent migration for pre-P2 .vaidb files lacking tenant_id column
            for tbl in ("vai_documents", "vai_chunks"):
                cols = {str(r["name"]) for r in cur.execute(f"PRAGMA table_info({tbl})").fetchall()}
                if "tenant_id" not in cols:
                    cur.execute(f"ALTER TABLE {tbl} ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'global'")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_vai_chunks_doc ON vai_chunks(ma_tai_lieu)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_vai_chunks_tenant ON vai_chunks(tenant_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_vai_chunks_tenant_doc ON vai_chunks(tenant_id, ma_tai_lieu)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_vai_docs_tenant ON vai_documents(tenant_id, ma_tai_lieu)")
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS vai_blind_df (
                    tenant_id TEXT NOT NULL,
                    blind_token TEXT NOT NULL,
                    doc_freq INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (tenant_id, blind_token)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS vai_hnsw_meta (
                    tenant_id TEXT NOT NULL DEFAULT 'global',
                    khoa TEXT NOT NULL,
                    gia_tri TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, khoa)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS vai_hnsw_nodes (
                    tenant_id TEXT NOT NULL DEFAULT 'global',
                    nut_idx INTEGER NOT NULL,
                    tang INTEGER NOT NULL,
                    hang_xom_json TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, nut_idx, tang)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS vai_quant_index (
                    tenant_id TEXT NOT NULL DEFAULT 'global',
                    khoa TEXT NOT NULL,
                    gia_tri BLOB NOT NULL,
                    PRIMARY KEY (tenant_id, khoa)
                )
                """
            )

            # Backward-compatible migration for pre-v32 HNSW / Quantized index tables lacking tenant_id
            hnsw_meta_cols = {str(r["name"]) for r in cur.execute("PRAGMA table_info(vai_hnsw_meta)").fetchall()}
            if "tenant_id" not in hnsw_meta_cols:
                cur.execute("ALTER TABLE vai_hnsw_meta RENAME TO vai_hnsw_meta_legacy")
                cur.execute(
                    """
                    CREATE TABLE vai_hnsw_meta (
                        tenant_id TEXT NOT NULL DEFAULT 'global',
                        khoa TEXT NOT NULL,
                        gia_tri TEXT NOT NULL,
                        PRIMARY KEY (tenant_id, khoa)
                    )
                    """
                )
                cur.execute(
                    "INSERT INTO vai_hnsw_meta(tenant_id, khoa, gia_tri) SELECT 'global', khoa, gia_tri FROM vai_hnsw_meta_legacy"
                )
                cur.execute("DROP TABLE vai_hnsw_meta_legacy")

            hnsw_node_cols = {str(r["name"]) for r in cur.execute("PRAGMA table_info(vai_hnsw_nodes)").fetchall()}
            if "tenant_id" not in hnsw_node_cols:
                cur.execute("ALTER TABLE vai_hnsw_nodes RENAME TO vai_hnsw_nodes_legacy")
                cur.execute(
                    """
                    CREATE TABLE vai_hnsw_nodes (
                        tenant_id TEXT NOT NULL DEFAULT 'global',
                        nut_idx INTEGER NOT NULL,
                        tang INTEGER NOT NULL,
                        hang_xom_json TEXT NOT NULL,
                        PRIMARY KEY (tenant_id, nut_idx, tang)
                    )
                    """
                )
                cur.execute(
                    "INSERT INTO vai_hnsw_nodes(tenant_id, nut_idx, tang, hang_xom_json) SELECT 'global', nut_idx, tang, hang_xom_json FROM vai_hnsw_nodes_legacy"
                )
                cur.execute("DROP TABLE vai_hnsw_nodes_legacy")

            quant_cols = {str(r["name"]) for r in cur.execute("PRAGMA table_info(vai_quant_index)").fetchall()}
            if "tenant_id" not in quant_cols:
                cur.execute("ALTER TABLE vai_quant_index RENAME TO vai_quant_index_legacy")
                cur.execute(
                    """
                    CREATE TABLE vai_quant_index (
                        tenant_id TEXT NOT NULL DEFAULT 'global',
                        khoa TEXT NOT NULL,
                        gia_tri BLOB NOT NULL,
                        PRIMARY KEY (tenant_id, khoa)
                    )
                    """
                )
                cur.execute(
                    "INSERT INTO vai_quant_index(tenant_id, khoa, gia_tri) SELECT 'global', khoa, gia_tri FROM vai_quant_index_legacy"
                )
                cur.execute("DROP TABLE vai_quant_index_legacy")

            # Resolve encryption-at-rest state & per-DB PBKDF2 salt (600,000 iters for new DBs, legacy fallback for old)
            row_enc = cur.execute("SELECT gia_tri FROM vai_meta WHERE khoa='encrypted_at_rest'").fetchone()
            self._encrypted_at_rest = row_enc is not None and str(row_enc["gia_tri"]) == "1"

            if self._raw_enc_key is not None and self._aesgcm_cls is not None:
                row_salt = cur.execute("SELECT gia_tri FROM vai_meta WHERE khoa='enc_salt_b64'").fetchone()
                row_iters = cur.execute("SELECT gia_tri FROM vai_meta WHERE khoa='enc_kdf_iters'").fetchone()
                if row_salt is not None:
                    salt_bytes = base64.urlsafe_b64decode(str(row_salt["gia_tri"]).encode("ascii"))
                    kdf_iters = int(row_iters["gia_tri"]) if row_iters is not None else _VAIDB_DEFAULT_KDF_ITERS
                else:
                    has_chunks = cur.execute("SELECT 1 FROM vai_chunks LIMIT 1").fetchone() is not None
                    has_docs = cur.execute("SELECT 1 FROM vai_documents LIMIT 1").fetchone() is not None
                    if has_chunks or has_docs:
                        # Legacy encrypted .vaidb without enc_salt_b64 -> transparent fallback
                        salt_bytes = _VAIDB_LEGACY_KDF_SALT
                        kdf_iters = _VAIDB_LEGACY_KDF_ITERS
                    else:
                        salt_bytes = secrets.token_bytes(16)
                        kdf_iters = _VAIDB_DEFAULT_KDF_ITERS
                        cur.execute(
                            "INSERT OR REPLACE INTO vai_meta(khoa, gia_tri) VALUES (?, ?)",
                            ("enc_salt_b64", base64.urlsafe_b64encode(salt_bytes).decode("ascii")),
                        )
                        cur.execute(
                            "INSERT OR REPLACE INTO vai_meta(khoa, gia_tri) VALUES (?, ?)",
                            ("enc_kdf_iters", str(kdf_iters)),
                        )
                aes_key = _derive_vaidb_aes_key(self._raw_enc_key, salt=salt_bytes, iterations=kdf_iters)
                self._aesgcm = self._aesgcm_cls(aes_key)
                self._blind_key = hmac.new(aes_key, _VAIDB_BLIND_INDEX_DOMAIN, hashlib.sha256).digest()
                self._blind_token_cache.clear()
                self._blind_pair_cache.clear()
            elif self._encrypted_at_rest:
                raise ValueError(
                    "Tệp .vaidb này đã bật mã hóa AES-256-GCM tại chỗ; cần cung cấp encryption_key hoặc EVONET_VAIDB_ENCRYPTION_KEY."
                )

            try:
                fts_cols = {str(r["name"]) for r in cur.execute("PRAGMA table_info(vai_chunks_fts)").fetchall()}
                if fts_cols and "tenant_id" not in fts_cols:
                    cur.execute("DROP TABLE vai_chunks_fts")
                    cur.execute(
                        """
                        CREATE VIRTUAL TABLE vai_chunks_fts USING fts5(
                            ma_chunk UNINDEXED,
                            tenant_id UNINDEXED,
                            ma_tai_lieu UNINDEXED,
                            noi_dung,
                            noi_dung_khong_dau,
                            tokenize='unicode61'
                        )
                        """
                    )
                    if not self._encrypted_at_rest and self._aesgcm is None:
                        existing_chunks = cur.execute(
                            "SELECT rowid, ma_chunk, tenant_id, ma_tai_lieu, noi_dung, noi_dung_khong_dau FROM vai_chunks"
                        ).fetchall()
                        to_repop = [
                            (
                                int(r["rowid"]),
                                str(r["ma_chunk"]),
                                str(r["tenant_id"]),
                                str(r["ma_tai_lieu"]),
                                str(r["noi_dung"]),
                                str(r["noi_dung_khong_dau"]),
                            )
                            for r in existing_chunks
                            if not str(r["noi_dung"]).startswith(_VAIDB_ENC_TEXT_PREFIX)
                        ]
                        if to_repop:
                            cur.executemany(
                                """
                                INSERT INTO vai_chunks_fts (rowid, ma_chunk, tenant_id, ma_tai_lieu, noi_dung, noi_dung_khong_dau)
                                VALUES (?, ?, ?, ?, ?, ?)
                                """,
                                to_repop,
                            )
                else:
                    cur.execute(
                        """
                        CREATE VIRTUAL TABLE IF NOT EXISTS vai_chunks_fts USING fts5(
                            ma_chunk UNINDEXED,
                            tenant_id UNINDEXED,
                            ma_tai_lieu UNINDEXED,
                            noi_dung,
                            noi_dung_khong_dau,
                            tokenize='unicode61'
                        )
                        """
                    )
                cur.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS vai_chunks_blind_fts USING fts5(
                        ma_chunk UNINDEXED,
                        tenant_id UNINDEXED,
                        blind_tokens,
                        tokenize='ascii',
                        detail='none'
                    )
                    """
                )
                self._co_fts5 = True
                self._co_blind_fts = True
            except sqlite3.OperationalError:
                self._co_fts5 = False
                self._co_blind_fts = False

            row_dim = cur.execute("SELECT gia_tri FROM vai_meta WHERE khoa='kich_thuoc'").fetchone()
            if row_dim is not None:
                self.kich_thuoc = int(row_dim["gia_tri"])
            else:
                cur.execute(
                    "INSERT OR REPLACE INTO vai_meta(khoa, gia_tri) VALUES (?, ?)",
                    ("phien_ban", self.PHIEN_BAN_DINH_DANG),
                )
                cur.execute(
                    "INSERT OR REPLACE INTO vai_meta(khoa, gia_tri) VALUES (?, ?)",
                    ("kich_thuoc", str(self.kich_thuoc)),
                )
                cur.execute(
                    "INSERT OR REPLACE INTO vai_meta(khoa, gia_tri) VALUES (?, ?)",
                    ("khoang_cach", self.khoang_cach),
                )
                cur.execute(
                    "INSERT OR REPLACE INTO vai_meta(khoa, gia_tri) VALUES (?, ?)",
                    ("tao_luc", datetime.now(timezone.utc).isoformat()),
                )

            row_dist = cur.execute("SELECT gia_tri FROM vai_meta WHERE khoa='khoang_cach'").fetchone()
            if row_dist is not None:
                self.khoang_cach = str(row_dist["gia_tri"])

            self._conn.commit()

    def _nap_bo_nho_dem_vector(self) -> None:
        """Nạp ma trận vector float32 (và metadata nếu không bật `tai_metadata_luoi`) thuộc `self.tenant_id` từ SQLite lên RAM."""
        with self._lock:
            row_enc = self._conn.execute("SELECT gia_tri FROM vai_meta WHERE khoa='encrypted_at_rest'").fetchone()
            if row_enc is not None and str(row_enc["gia_tri"]) == "1":
                self._encrypted_at_rest = True
                if self._aesgcm is None:
                    raise ValueError(
                        "Tệp .vaidb này đã bật mã hóa AES-256-GCM tại chỗ; cần cung cấp encryption_key hoặc EVONET_VAIDB_ENCRYPTION_KEY."
                    )

            if self._tai_metadata_luoi:
                rows = self._conn.execute(
                    "SELECT ma_chunk, vector_blob, vector_norm FROM vai_chunks WHERE tenant_id = ? ORDER BY rowid ASC",
                    (self.tenant_id,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT ma_chunk, metadata_json, vector_blob, vector_norm FROM vai_chunks WHERE tenant_id = ? ORDER BY rowid ASC",
                    (self.tenant_id,),
                ).fetchall()

            self._ids.clear()
            self._metadata.clear()
            self._id_to_idx.clear()
            self._vo_hieu_bo_nho_dem_chi_muc()

            n_rows = len(rows)
            if n_rows == 0:
                self._vectors = None
                self._vector_norms = None
                self._vec_storage = None
                self._norm_storage = None
                self._vec_capacity = 0
                return

            first_pk = str(rows[0]["ma_chunk"])
            first_vec_bytes = self._dec_vec_bytes(rows[0]["vector_blob"], f"vaidb-vec:{self.tenant_id}:{first_pk}")
            first_vec = np.frombuffer(first_vec_bytes, dtype=np.float32)
            if first_vec.shape[0] != self.kich_thuoc:
                self.kich_thuoc = int(first_vec.shape[0])

            cap = max(16, n_rows)
            vec_storage = np.empty((cap, self.kich_thuoc), dtype=np.float32)
            norm_storage = np.empty(cap, dtype=np.float32)

            ids = self._ids
            id_to_idx = self._id_to_idx
            meta_list = self._metadata
            lazy = self._tai_metadata_luoi
            tid = self.tenant_id
            prefix = f"{tid}\x1f" if tid != "global" else ""
            prefix_len = len(prefix)

            for idx, row in enumerate(rows):
                stored_pk = str(row["ma_chunk"])
                ma = stored_pk[prefix_len:] if (prefix_len and stored_pk.startswith(prefix)) else stored_pk
                if idx == 0:
                    vec_storage[0] = first_vec
                else:
                    raw_f32 = self._dec_vec_bytes(row["vector_blob"], f"vaidb-vec:{tid}:{stored_pk}")
                    vec_storage[idx] = np.frombuffer(raw_f32, dtype=np.float32)
                norm_storage[idx] = float(row["vector_norm"])
                ids.append(ma)
                id_to_idx[ma] = idx
                if not lazy:
                    meta_str = self._dec_text(str(row["metadata_json"]), f"vaidb-meta:{tid}:{stored_pk}")
                    meta_list.append(json.loads(meta_str))

            self._vec_storage = vec_storage
            self._norm_storage = norm_storage
            self._vec_capacity = cap
            self._vectors = self._vec_storage[:n_rows]
            self._vector_norms = self._norm_storage[:n_rows]
            self._vectors_normed = None
            self._nap_hnsw_sql()
            self._nap_chi_muc_luong_tu_sql()

    def _cap_nhat_kich_thuoc_meta(self, kich_thuoc_moi: int) -> None:
        """Đồng bộ kích thước vector mới vào bảng `vai_meta` khi kho còn trống."""
        self.kich_thuoc = int(kich_thuoc_moi)
        self._conn.execute(
            "INSERT OR REPLACE INTO vai_meta(khoa, gia_tri) VALUES ('kich_thuoc', ?)",
            (str(self.kich_thuoc),),
        )

    def _luu_mot_ban_ghi_sql(
        self,
        ma: str,
        vector: np.ndarray,
        metadata: Dict[str, Any],
        now_iso: str,
    ) -> None:
        """Ghi một bản ghi chunk (kèm cô lập tenant, mã hóa AES-256-GCM và Blind-Index FTS5 nếu bật) trong giao dịch SQLite."""
        ma_tai_lieu = str(metadata.get("tai_lieu_goc") or ma.split("_chunk_")[0])
        noi_dung = str(metadata.get("noi_dung") or metadata.get("page_content") or metadata.get("text") or "")
        khong_dau = _bo_dau_tieng_viet(noi_dung)
        meta_store = self._chuan_hoa_metadata_luu(metadata, self.tenant_id)
        meta_json = json.dumps(meta_store, ensure_ascii=False, default=str)
        vec_norm = float(np.linalg.norm(vector))

        stored_pk = self._chunk_pk(ma)
        aad_text = f"vaidb-txt:{self.tenant_id}:{stored_pk}"
        aad_kd = f"vaidb-kd:{self.tenant_id}:{stored_pk}"
        aad_meta = f"vaidb-meta:{self.tenant_id}:{stored_pk}"
        aad_vec = f"vaidb-vec:{self.tenant_id}:{stored_pk}"

        stored_nd = self._enc_text(noi_dung, aad_text)
        stored_kd = self._enc_text(khong_dau, aad_kd)
        stored_meta = self._enc_text(meta_json, aad_meta)
        stored_vec = self._enc_vec(vector, aad_vec)

        old_row = self._conn.execute(
            "SELECT rowid FROM vai_chunks WHERE ma_chunk = ?",
            (stored_pk,),
        ).fetchone()
        if old_row is not None:
            self._xoa_fts_theo_rowids([(int(old_row["rowid"]), stored_pk)])

        new_rid = self._next_chunk_rowid()
        self._mark_encrypted_at_rest_sql()
        self._conn.execute(
            """
            INSERT OR REPLACE INTO vai_chunks (
                rowid, ma_chunk, tenant_id, ma_tai_lieu, noi_dung, noi_dung_khong_dau,
                metadata_json, vector_blob, vector_norm, cap_nhat_luc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_rid,
                stored_pk,
                self.tenant_id,
                ma_tai_lieu,
                stored_nd,
                stored_kd,
                stored_meta,
                stored_vec,
                vec_norm,
                now_iso,
            ),
        )
        if self._co_fts5:
            # NEVER leak plaintext chunks into unencrypted FTS5 table when AES-256-GCM encryption-at-rest is enabled!
            if self._aesgcm is None:
                self._conn.execute(
                    """
                    INSERT INTO vai_chunks_fts (rowid, ma_chunk, tenant_id, ma_tai_lieu, noi_dung, noi_dung_khong_dau)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (new_rid, stored_pk, self.tenant_id, ma_tai_lieu, noi_dung, khong_dau),
                )
            elif self._co_blind_fts and self._blind_key is not None:
                blind_toks = self._tao_blind_tokens_list(noi_dung)
                self._conn.execute(
                    """
                    INSERT INTO vai_chunks_blind_fts (rowid, ma_chunk, tenant_id, blind_tokens)
                    VALUES (?, ?, ?, ?)
                    """,
                    (new_rid, stored_pk, self.tenant_id, " ".join(blind_toks)),
                )
                if blind_toks:
                    self._cap_nhat_blind_df({tok: 1 for tok in blind_toks})
                self._blind_fts_ready = True

    def chen(
        self,
        ma: str,
        vector: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Chèn hoặc cập nhật bền vững một vector và metadata vào tệp `.vaidb`."""
        vec = np.asarray(vector, dtype=np.float32).flatten()
        meta = self._chuan_hoa_metadata_luu(dict(metadata) if metadata else {}, self.tenant_id)
        now_iso = datetime.now(timezone.utc).isoformat()

        with self._ipc_write_guard():
            if len(self._ids) == 0 and vec.shape[0] != self.kich_thuoc:
                self._cap_nhat_kich_thuoc_meta(int(vec.shape[0]))
                self._vectors = None
                self._vector_norms = None
                self._vo_hieu_bo_nho_dem_chi_muc()
                self._vec_storage = None
                self._norm_storage = None
                self._vec_capacity = 0
            if vec.shape[0] != self.kich_thuoc:
                raise ValueError(f"Vector phải có {self.kich_thuoc} chiều, nhận được {vec.shape[0]}")
            if ma not in self._id_to_idx and len(self._ids) >= self.suc_chua_toi_da:
                raise RuntimeError(
                    f"Đã đạt giới hạn {self.suc_chua_toi_da} vectors trong KhoTriThucVAIDB."
                )

            self._luu_mot_ban_ghi_sql(ma, vec, meta, now_iso)
            self._conn.commit()

            vec_norm = float(np.linalg.norm(vec))
            self._vo_hieu_bo_nho_dem_chi_muc()
            if ma in self._id_to_idx:
                idx = self._id_to_idx[ma]
                if self._vectors is not None:
                    self._vectors[idx] = vec
                if self._vector_norms is not None:
                    self._vector_norms[idx] = vec_norm
                if not self._tai_metadata_luoi:
                    self._metadata[idx] = meta
                return

            idx = len(self._ids)
            self._ids.append(ma)
            if not self._tai_metadata_luoi:
                self._metadata.append(meta)
            self._id_to_idx[ma] = idx

            n_new = idx + 1
            if self._vec_storage is None or self._norm_storage is None or n_new > self._vec_capacity:
                new_cap = max(16, self._vec_capacity * 2, n_new)
                new_vec_buf = np.empty((new_cap, self.kich_thuoc), dtype=np.float32)
                new_norm_buf = np.empty(new_cap, dtype=np.float32)
                if idx > 0 and self._vectors is not None and self._vector_norms is not None:
                    new_vec_buf[:idx] = self._vectors
                    new_norm_buf[:idx] = self._vector_norms
                self._vec_storage = new_vec_buf
                self._norm_storage = new_norm_buf
                self._vec_capacity = new_cap
            self._vec_storage[idx] = vec
            self._norm_storage[idx] = np.float32(vec_norm)
            self._vectors = self._vec_storage[:n_new]
            self._vector_norms = self._norm_storage[:n_new]

    def chen_batch(
        self,
        ma_list: List[str],
        vectors: np.ndarray,
        metadata_list: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Chèn hàng loạt nhiều vector trong một giao dịch SQLite nguyên tử với cập nhật delta RAM (không nạp lại toàn bảng)."""
        vecs = np.asarray(vectors, dtype=np.float32)
        if vecs.ndim == 1:
            vecs = vecs.reshape(1, -1)
        if metadata_list is None:
            metadata_list = [{}] * len(ma_list)
        n_raw = min(len(ma_list), int(vecs.shape[0]), len(metadata_list))
        if n_raw == 0:
            return

        now_iso = datetime.now(timezone.utc).isoformat()
        with self._ipc_write_guard():
            if len(self._ids) == 0 and vecs.shape[1] != self.kich_thuoc:
                self._cap_nhat_kich_thuoc_meta(int(vecs.shape[1]))
                self._vectors = None
                self._vector_norms = None
                self._vo_hieu_bo_nho_dem_chi_muc()
                self._vec_storage = None
                self._norm_storage = None
                self._vec_capacity = 0
            if vecs.shape[1] != self.kich_thuoc:
                raise ValueError(f"Vector phải có {self.kich_thuoc} chiều, nhận được {vecs.shape[1]}")

            # Khử trùng mã trong cùng một lô (giữ bản ghi cuối cùng theo đúng ngữ nghĩa INSERT OR REPLACE)
            last_pos: Dict[str, int] = {}
            for pos in range(n_raw):
                last_pos[ma_list[pos]] = pos
            eff_indices = sorted(last_pos.values())
            n_eff = len(eff_indices)
            eff_mas = [ma_list[pos] for pos in eff_indices]
            eff_vecs = (
                vecs[:n_raw]
                if n_eff == n_raw
                else vecs[eff_indices]
            )
            eff_vecs = np.ascontiguousarray(eff_vecs, dtype=np.float32)
            eff_metas = [
                self._chuan_hoa_metadata_luu(dict(metadata_list[pos] or {}), self.tenant_id)
                for pos in eff_indices
            ]

            new_count = sum(1 for ma in eff_mas if ma not in self._id_to_idx)
            if len(self._ids) + new_count > self.suc_chua_toi_da:
                raise RuntimeError(
                    f"Đã đạt giới hạn {self.suc_chua_toi_da} vectors trong KhoTriThucVAIDB."
                )

            batch_norms = np.linalg.norm(eff_vecs, axis=1).astype(np.float32)
            stored_pks = [self._chunk_pk(ma) for ma in eff_mas]

            # Xóa trước các hàng FTS/Blind-FTS cũ (theo rowid O(log N)) nếu ma đã tồn tại trên đĩa
            existing_rids: List[Tuple[int, str]] = []
            for start in range(0, n_eff, 500):
                pk_slice = stored_pks[start : start + 500]
                placeholders = ",".join("?" for _ in pk_slice)
                found = self._conn.execute(
                    f"SELECT rowid, ma_chunk FROM vai_chunks WHERE ma_chunk IN ({placeholders})",
                    pk_slice,
                ).fetchall()
                for r in found:
                    existing_rids.append((int(r["rowid"]), str(r["ma_chunk"])))
            if existing_rids:
                self._xoa_fts_theo_rowids(existing_rids)

            start_rid = self._next_chunk_rowid()
            self._mark_encrypted_at_rest_sql()

            raw_vec_bytes = eff_vecs.tobytes()
            vec_stride = int(self.kich_thuoc) * 4
            tid = self.tenant_id
            chunk_rows: List[Tuple[Any, ...]] = []
            fts_rows: List[Tuple[Any, ...]] = []
            blind_rows: List[Tuple[Any, ...]] = []
            df_counter: Counter[str] = Counter()

            if self._aesgcm is None:
                for i in range(n_eff):
                    rid = start_rid + i
                    ma = eff_mas[i]
                    stored_pk = stored_pks[i]
                    meta = eff_metas[i]
                    ma_tai_lieu = str(meta.get("tai_lieu_goc") or ma.split("_chunk_")[0])
                    noi_dung = str(meta.get("noi_dung") or meta.get("page_content") or meta.get("text") or "")
                    khong_dau = _bo_dau_tieng_viet(noi_dung)
                    meta_json = json.dumps(meta, ensure_ascii=False, default=str)
                    v_blob = raw_vec_bytes[i * vec_stride : (i + 1) * vec_stride]
                    chunk_rows.append(
                        (rid, stored_pk, tid, ma_tai_lieu, noi_dung, khong_dau, meta_json, v_blob, float(batch_norms[i]), now_iso)
                    )
                    if self._co_fts5:
                        fts_rows.append((rid, stored_pk, tid, ma_tai_lieu, noi_dung, khong_dau))
            else:
                nonces = secrets.token_bytes(48 * n_eff)
                enc_fn = self._aesgcm.encrypt
                b64_enc = base64.urlsafe_b64encode
                enc_prefix = _VAIDB_ENC_TEXT_PREFIX
                vec_magic = _VAIDB_ENC_VEC_MAGIC
                do_blind = bool(self._co_fts5 and self._co_blind_fts and self._blind_key is not None)
                for i in range(n_eff):
                    rid = start_rid + i
                    ma = eff_mas[i]
                    stored_pk = stored_pks[i]
                    meta = eff_metas[i]
                    ma_tai_lieu = str(meta.get("tai_lieu_goc") or ma.split("_chunk_")[0])
                    noi_dung = str(meta.get("noi_dung") or meta.get("page_content") or meta.get("text") or "")
                    khong_dau = _bo_dau_tieng_viet(noi_dung)
                    meta_json = json.dumps(meta, ensure_ascii=False, default=str)

                    off = i * 48
                    n1 = nonces[off : off + 12]
                    n2 = nonces[off + 12 : off + 24]
                    n3 = nonces[off + 24 : off + 36]
                    n4 = nonces[off + 36 : off + 48]

                    stored_nd = enc_prefix + b64_enc(
                        n1 + enc_fn(n1, noi_dung.encode("utf-8"), f"vaidb-txt:{tid}:{stored_pk}".encode("utf-8"))
                    ).decode("ascii")
                    stored_kd = enc_prefix + b64_enc(
                        n2 + enc_fn(n2, khong_dau.encode("utf-8"), f"vaidb-kd:{tid}:{stored_pk}".encode("utf-8"))
                    ).decode("ascii")
                    stored_meta = enc_prefix + b64_enc(
                        n3 + enc_fn(n3, meta_json.encode("utf-8"), f"vaidb-meta:{tid}:{stored_pk}".encode("utf-8"))
                    ).decode("ascii")
                    v_raw = raw_vec_bytes[i * vec_stride : (i + 1) * vec_stride]
                    stored_vec = vec_magic + n4 + enc_fn(
                        n4, v_raw, f"vaidb-vec:{tid}:{stored_pk}".encode("utf-8")
                    )

                    chunk_rows.append(
                        (rid, stored_pk, tid, ma_tai_lieu, stored_nd, stored_kd, stored_meta, stored_vec, float(batch_norms[i]), now_iso)
                    )
                    if do_blind:
                        blind_toks = self._tao_blind_tokens_list(noi_dung)
                        blind_rows.append((rid, stored_pk, tid, " ".join(blind_toks)))
                        if blind_toks:
                            df_counter.update(blind_toks)

            self._conn.executemany(
                """
                INSERT OR REPLACE INTO vai_chunks (
                    rowid, ma_chunk, tenant_id, ma_tai_lieu, noi_dung, noi_dung_khong_dau,
                    metadata_json, vector_blob, vector_norm, cap_nhat_luc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                chunk_rows,
            )
            if fts_rows:
                self._conn.executemany(
                    """
                    INSERT INTO vai_chunks_fts (rowid, ma_chunk, tenant_id, ma_tai_lieu, noi_dung, noi_dung_khong_dau)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    fts_rows,
                )
            if blind_rows:
                self._conn.executemany(
                    """
                    INSERT INTO vai_chunks_blind_fts (rowid, ma_chunk, tenant_id, blind_tokens)
                    VALUES (?, ?, ?, ?)
                    """,
                    blind_rows,
                )
                if df_counter:
                    self._cap_nhat_blind_df(df_counter)
                self._blind_fts_ready = True
            self._conn.commit()

            # Cập nhật tăng dần trực tiếp trên RAM (delta update, tuyệt đối KHÔNG nạp lại toàn bảng SQLite)
            append_positions: List[int] = []
            lazy = self._tai_metadata_luoi
            for i, ma in enumerate(eff_mas):
                existing_idx = self._id_to_idx.get(ma)
                if existing_idx is not None:
                    if self._vec_storage is not None:
                        self._vec_storage[existing_idx] = eff_vecs[i]
                    if self._norm_storage is not None:
                        self._norm_storage[existing_idx] = batch_norms[i]
                    if not lazy:
                        self._metadata[existing_idx] = eff_metas[i]
                else:
                    append_positions.append(i)

            if append_positions:
                n_old = len(self._ids)
                n_add = len(append_positions)
                n_final = n_old + n_add
                if self._vec_storage is None or self._norm_storage is None or n_final > self._vec_capacity:
                    new_cap = max(16, self._vec_capacity * 2, n_final)
                    new_vec_buf = np.empty((new_cap, self.kich_thuoc), dtype=np.float32)
                    new_norm_buf = np.empty(new_cap, dtype=np.float32)
                    if n_old > 0 and self._vectors is not None and self._vector_norms is not None:
                        new_vec_buf[:n_old] = self._vectors
                        new_norm_buf[:n_old] = self._vector_norms
                    self._vec_storage = new_vec_buf
                    self._norm_storage = new_norm_buf
                    self._vec_capacity = new_cap

                if n_add == n_eff:
                    self._vec_storage[n_old:n_final] = eff_vecs
                    self._norm_storage[n_old:n_final] = batch_norms
                    for offset, ma in enumerate(eff_mas):
                        self._id_to_idx[ma] = n_old + offset
                    self._ids.extend(eff_mas)
                    if not lazy:
                        self._metadata.extend(eff_metas)
                else:
                    pos_arr = np.asarray(append_positions, dtype=np.int64)
                    self._vec_storage[n_old:n_final] = eff_vecs[pos_arr]
                    self._norm_storage[n_old:n_final] = batch_norms[pos_arr]
                    for offset, i in enumerate(append_positions):
                        ma = eff_mas[i]
                        self._ids.append(ma)
                        self._id_to_idx[ma] = n_old + offset
                        if not lazy:
                            self._metadata.append(eff_metas[i])

                self._vectors = self._vec_storage[:n_final]
                self._vector_norms = self._norm_storage[:n_final]

            self._vo_hieu_bo_nho_dem_chi_muc()

    def lam_moi(self) -> int:
        """Nạp lại bộ nhớ đệm vector và metadata của tenant hiện tại từ đĩa (hữu ích khi đa tiến trình ghi)."""
        with self._ipc_write_guard():
            self._nap_bo_nho_dem_vector()
            return len(self._ids)

    reload = lam_moi

    def ghi_nhan_tai_lieu(
        self,
        ma_tai_lieu: str,
        sha256_noi_dung: str,
        so_chunks: int,
        duong_dan_nguon: Optional[str] = None,
        kich_thuoc_bytes: int = 0,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Ghi nhận hồ sơ tài liệu kèm mã băm SHA-256 (cô lập theo tenant & mã hóa nếu bật)."""
        now_iso = datetime.now(timezone.utc).isoformat()
        doc_pk = self._doc_pk(ma_tai_lieu)
        meta_payload = {**(metadata or {}), "tenant_id": self.tenant_id}
        stored_meta = self._enc_text(
            json.dumps(meta_payload, ensure_ascii=False, default=str),
            f"vaidb-docmeta:{self.tenant_id}:{doc_pk}",
        )
        stored_src = (
            self._enc_text(str(duong_dan_nguon), f"vaidb-docsrc:{self.tenant_id}:{doc_pk}")
            if duong_dan_nguon is not None
            else None
        )
        with self._ipc_write_guard():
            self._mark_encrypted_at_rest_sql()
            self._conn.execute(
                """
                INSERT OR REPLACE INTO vai_documents (
                    ma_tai_lieu, tenant_id, sha256_noi_dung, duong_dan_nguon,
                    kich_thuoc_bytes, so_chunks, metadata_json, cap_nhat_luc
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc_pk,
                    self.tenant_id,
                    sha256_noi_dung,
                    stored_src,
                    int(kich_thuoc_bytes),
                    int(so_chunks),
                    stored_meta,
                    now_iso,
                ),
            )
            self._conn.commit()

    def da_ton_tai_tai_lieu(self, ma_tai_lieu: str, sha256_noi_dung: Optional[str] = None) -> bool:
        """Kiểm tra một tài liệu đã được lập chỉ mục với đúng mã băm nội dung SHA-256 trong tenant hiện tại hay chưa."""
        with self._lock:
            row = self._conn.execute(
                "SELECT sha256_noi_dung FROM vai_documents WHERE ma_tai_lieu = ? AND tenant_id = ?",
                (self._doc_pk(ma_tai_lieu), self.tenant_id),
            ).fetchone()
            if row is None:
                return False
            if sha256_noi_dung is None:
                return True
            return str(row["sha256_noi_dung"]) == sha256_noi_dung

    def danh_sach_tai_lieu(self) -> List[Dict[str, Any]]:
        """Trả về danh sách các tài liệu đã lập chỉ mục thuộc `self.tenant_id` trong `.vaidb`."""
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT ma_tai_lieu, sha256_noi_dung, duong_dan_nguon,
                       kich_thuoc_bytes, so_chunks, metadata_json, cap_nhat_luc
                FROM vai_documents
                WHERE tenant_id = ?
                ORDER BY ma_tai_lieu ASC
                """,
                (self.tenant_id,),
            ).fetchall()
            if rows:
                out: List[Dict[str, Any]] = []
                for r in rows:
                    stored_pk = str(r["ma_tai_lieu"])
                    raw_src = r["duong_dan_nguon"]
                    src_val = (
                        self._dec_text(str(raw_src), f"vaidb-docsrc:{self.tenant_id}:{stored_pk}")
                        if raw_src is not None
                        else None
                    )
                    meta_raw = self._dec_text(
                        str(r["metadata_json"] or "{}"),
                        f"vaidb-docmeta:{self.tenant_id}:{stored_pk}",
                    )
                    out.append(
                        {
                            "ma_tai_lieu": self._strip_doc_pk(stored_pk),
                            "sha256_noi_dung": str(r["sha256_noi_dung"]),
                            "duong_dan_nguon": src_val,
                            "kich_thuoc_bytes": int(r["kich_thuoc_bytes"]),
                            "so_chunks": int(r["so_chunks"]),
                            "metadata": json.loads(meta_raw),
                            "cap_nhat_luc": str(r["cap_nhat_luc"]),
                        }
                    )
                return out
            fallback_rows = self._conn.execute(
                """
                SELECT ma_tai_lieu, COUNT(*) AS so_chunks, MAX(cap_nhat_luc) AS cap_nhat_luc
                FROM vai_chunks
                WHERE tenant_id = ?
                GROUP BY ma_tai_lieu
                ORDER BY ma_tai_lieu ASC
                """,
                (self.tenant_id,),
            ).fetchall()
            return [
                {
                    "ma_tai_lieu": str(r["ma_tai_lieu"]),
                    "sha256_noi_dung": "",
                    "duong_dan_nguon": None,
                    "kich_thuoc_bytes": 0,
                    "so_chunks": int(r["so_chunks"]),
                    "metadata": {},
                    "cap_nhat_luc": str(r["cap_nhat_luc"]),
                }
                for r in fallback_rows
            ]

    def _xoa_slot_ram_o1(self, ma: str) -> None:
        """Xóa một phần tử khỏi bộ nhớ đệm RAM bằng kỹ thuật hoán đổi phần tử cuối O(1) (không đọc lại SQLite)."""
        idx = self._id_to_idx.get(ma)
        if idx is None:
            return
        last_idx = len(self._ids) - 1
        if idx < last_idx:
            last_ma = self._ids[last_idx]
            self._ids[idx] = last_ma
            self._id_to_idx[last_ma] = idx
            if not self._tai_metadata_luoi:
                self._metadata[idx] = self._metadata[last_idx]
            if self._vec_storage is not None and self._norm_storage is not None:
                self._vec_storage[idx] = self._vec_storage[last_idx]
                self._norm_storage[idx] = self._norm_storage[last_idx]
        self._ids.pop()
        del self._id_to_idx[ma]
        if not self._tai_metadata_luoi:
            self._metadata.pop()
        n_new = len(self._ids)
        if n_new == 0:
            self._vectors = None
            self._vector_norms = None
        elif self._vec_storage is not None and self._norm_storage is not None:
            self._vectors = self._vec_storage[:n_new]
            self._vector_norms = self._norm_storage[:n_new]
        self._vo_hieu_bo_nho_dem_chi_muc()

    def xoa(self, ma: str) -> bool:
        """Xóa một chunk theo mã ID thuộc `self.tenant_id` (cập nhật delta RAM O(1), xóa FTS5 theo rowid O(log N))."""
        with self._ipc_write_guard():
            if ma not in self._id_to_idx:
                return False
            stored_pk = self._chunk_pk(ma)
            row = self._conn.execute(
                "SELECT rowid FROM vai_chunks WHERE ma_chunk = ? AND +tenant_id = ?",
                (stored_pk, self.tenant_id),
            ).fetchone()
            if row is not None:
                rid = int(row["rowid"])
                self._conn.execute("DELETE FROM vai_chunks WHERE rowid = ?", (rid,))
                self._xoa_fts_theo_rowids([(rid, stored_pk)])
            else:
                self._conn.execute(
                    "DELETE FROM vai_chunks WHERE ma_chunk = ? AND tenant_id = ?",
                    (stored_pk, self.tenant_id),
                )
            self._conn.commit()
            self._xoa_slot_ram_o1(ma)
            return True

    def xoa_tai_lieu(self, ma_tai_lieu: str) -> int:
        """Xóa toàn bộ chunks và hồ sơ của một tài liệu theo `ma_tai_lieu` chỉ trong `self.tenant_id` (nén RAM tăng dần)."""
        with self._ipc_write_guard():
            rows = self._conn.execute(
                "SELECT rowid, ma_chunk FROM vai_chunks WHERE ma_tai_lieu = ? AND tenant_id = ?",
                (ma_tai_lieu, self.tenant_id),
            ).fetchall()
            rids_pks = [(int(r["rowid"]), str(r["ma_chunk"])) for r in rows]
            cur = self._conn.execute(
                "DELETE FROM vai_chunks WHERE ma_tai_lieu = ? AND tenant_id = ?",
                (ma_tai_lieu, self.tenant_id),
            )
            da_xoa = int(cur.rowcount or 0)
            if rids_pks:
                self._xoa_fts_theo_rowids(rids_pks)
            self._conn.execute(
                "DELETE FROM vai_documents WHERE ma_tai_lieu = ? AND tenant_id = ?",
                (self._doc_pk(ma_tai_lieu), self.tenant_id),
            )
            self._conn.commit()

            if da_xoa > 0 and rids_pks:
                del_mas = [self._strip_chunk_pk(pk) for _, pk in rids_pks]
                del_indices = [self._id_to_idx[m] for m in del_mas if m in self._id_to_idx]
                if len(del_indices) == 1:
                    self._xoa_slot_ram_o1(self._ids[del_indices[0]])
                elif del_indices:
                    n_old = len(self._ids)
                    if len(del_indices) >= n_old:
                        self._ids.clear()
                        self._id_to_idx.clear()
                        self._metadata.clear()
                        self._vectors = None
                        self._vector_norms = None
                        self._vec_storage = None
                        self._norm_storage = None
                        self._vec_capacity = 0
                    else:
                        keep_mask = np.ones(n_old, dtype=bool)
                        keep_mask[del_indices] = False
                        n_new = int(np.count_nonzero(keep_mask))
                        if (
                            self._vec_storage is not None
                            and self._norm_storage is not None
                            and self._vectors is not None
                            and self._vector_norms is not None
                        ):
                            self._vec_storage[:n_new] = self._vectors[keep_mask]
                            self._norm_storage[:n_new] = self._vector_norms[keep_mask]
                            self._vectors = self._vec_storage[:n_new]
                            self._vector_norms = self._norm_storage[:n_new]
                        del_set = set(del_indices)
                        self._ids = [m for i, m in enumerate(self._ids) if i not in del_set]
                        if not self._tai_metadata_luoi:
                            self._metadata = [md for i, md in enumerate(self._metadata) if i not in del_set]
                        self._id_to_idx = {m: i for i, m in enumerate(self._ids)}
                    self._vo_hieu_bo_nho_dem_chi_muc()
            return da_xoa

    def xoa_tat_ca(self) -> None:
        """Xóa toàn bộ dữ liệu của `self.tenant_id` trong tệp `.vaidb` (không ảnh hưởng tenant khác)."""
        with self._ipc_write_guard():
            self._conn.execute("DELETE FROM vai_chunks WHERE tenant_id = ?", (self.tenant_id,))
            self._conn.execute("DELETE FROM vai_documents WHERE tenant_id = ?", (self.tenant_id,))
            self._conn.execute("DELETE FROM vai_hnsw_meta WHERE tenant_id = ?", (self.tenant_id,))
            self._conn.execute("DELETE FROM vai_hnsw_nodes WHERE tenant_id = ?", (self.tenant_id,))
            self._conn.execute("DELETE FROM vai_quant_index WHERE tenant_id = ?", (self.tenant_id,))
            self._conn.execute("DELETE FROM vai_blind_df WHERE tenant_id = ?", (self.tenant_id,))
            if self._co_fts5:
                self._conn.execute("DELETE FROM vai_chunks_fts WHERE tenant_id = ?", (self.tenant_id,))
            if self._co_blind_fts:
                self._conn.execute("DELETE FROM vai_chunks_blind_fts WHERE tenant_id = ?", (self.tenant_id,))
            self._conn.commit()
            self._ids.clear()
            self._vectors = None
            self._vector_norms = None
            self._vec_storage = None
            self._norm_storage = None
            self._vec_capacity = 0
            self._metadata.clear()
            self._id_to_idx.clear()
            self._ivf_centroids = None
            self._ivf_buckets.clear()
            self._hnsw_layers.clear()
            self._hnsw_entry_point = None
            self._hnsw_max_level = -1
            self._quant_index = None
            self._blind_fts_ready = None
            self._vo_hieu_bo_nho_dem_chi_muc()

    def xay_dung_lai_blind_index(self) -> int:
        """Tạo lại toàn bộ chỉ mục mù HMAC-SHA256 (`vai_chunks_blind_fts`) cho `self.tenant_id` từ các bản ghi đã mã hóa."""
        with self._ipc_write_guard():
            if self._aesgcm is None or not self._co_blind_fts or self._blind_key is None:
                return 0
            self._conn.execute("DELETE FROM vai_chunks_blind_fts WHERE tenant_id = ?", (self.tenant_id,))
            self._conn.execute("DELETE FROM vai_blind_df WHERE tenant_id = ?", (self.tenant_id,))
            rows = self._conn.execute(
                "SELECT rowid, ma_chunk, noi_dung, metadata_json FROM vai_chunks WHERE tenant_id = ? ORDER BY rowid ASC",
                (self.tenant_id,),
            ).fetchall()
            blind_rows: List[Tuple[int, str, str, str]] = []
            df_counter: Counter[str] = Counter()
            for r in rows:
                rid = int(r["rowid"])
                stored_pk = str(r["ma_chunk"])
                noi_dung = self._dec_text(str(r["noi_dung"]), f"vaidb-txt:{self.tenant_id}:{stored_pk}")
                if not noi_dung:
                    meta_str = self._dec_text(str(r["metadata_json"]), f"vaidb-meta:{self.tenant_id}:{stored_pk}")
                    meta_obj = json.loads(meta_str)
                    noi_dung = str(meta_obj.get("noi_dung") or meta_obj.get("page_content") or meta_obj.get("text") or "")
                blind_toks = self._tao_blind_tokens_list(noi_dung)
                blind_rows.append((rid, stored_pk, self.tenant_id, " ".join(blind_toks)))
                if blind_toks:
                    df_counter.update(blind_toks)
            if blind_rows:
                self._conn.executemany(
                    "INSERT INTO vai_chunks_blind_fts (rowid, ma_chunk, tenant_id, blind_tokens) VALUES (?, ?, ?, ?)",
                    blind_rows,
                )
                if df_counter:
                    self._cap_nhat_blind_df(df_counter)
                self._blind_fts_ready = True
            else:
                self._blind_fts_ready = None
            self._conn.commit()
            return len(blind_rows)

    def lay_metadata(self, ma: str) -> Optional[Dict[str, Any]]:
        """Lấy metadata của một chunk theo mã ID (hỗ trợ cả chế độ nạp lười `tai_metadata_luoi=True`)."""
        with self._lock:
            idx = self._id_to_idx.get(ma)
            if idx is None:
                return None
            if not self._tai_metadata_luoi:
                return self._hoan_thien_metadata_doc(self._metadata[idx])
            return self._lay_metadata_nhieu_ma([ma]).get(ma)

    def so_luong(self) -> int:
        """Tổng số chunks hiện có trong kho `.vaidb`."""
        with self._lock:
            return len(self._ids)

    def so_tai_lieu(self) -> int:
        """Tổng số tài liệu gốc riêng biệt hiện có trong kho `.vaidb` thuộc `self.tenant_id`."""
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM vai_documents WHERE tenant_id = ?",
                (self.tenant_id,),
            ).fetchone()
            if row is not None and int(row["n"]) > 0:
                return int(row["n"])
            row_c = self._conn.execute(
                "SELECT COUNT(DISTINCT ma_tai_lieu) AS n FROM vai_chunks WHERE tenant_id = ?",
                (self.tenant_id,),
            ).fetchone()
            return int(row_c["n"]) if row_c is not None else 0

    def danh_sach_ma(self) -> List[str]:
        """Danh sách tất cả mã chunk trong kho."""
        with self._lock:
            return self._ids.copy()

    def _nhung_chuoi(self, van_ban: str) -> np.ndarray:
        """Nhúng chuỗi văn bản khi gọi trực tiếp `them_tai_lieu` hoặc `tim_kiem(str)`."""
        from vietnamese_ai.rag.onnx_semantic import BoNhungONNXTiengViet

        if (
            self._bo_nhung_mac_dinh is None
            or getattr(self._bo_nhung_mac_dinh, "kich_thuoc", None) != self.kich_thuoc
        ):
            self._bo_nhung_mac_dinh = BoNhungONNXTiengViet(kich_thuoc=self.kich_thuoc)
        return self._bo_nhung_mac_dinh.nhung_mot(van_ban)

    def them_tai_lieu(
        self,
        id_tai_lieu: str,
        noi_dung: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Nhúng và lưu trực tiếp một văn bản vào kho `.vaidb` (lưu chuẩn hóa `noi_dung`, không nhân đôi `page_content`)."""
        meta = dict(metadata) if metadata else {}
        meta.setdefault("noi_dung", noi_dung)
        if meta.get("page_content") == meta.get("noi_dung"):
            meta.pop("page_content", None)
        meta.setdefault("tai_lieu_goc", id_tai_lieu)
        vec = self._nhung_chuoi(noi_dung)
        self.chen(id_tai_lieu, vec, meta)
        doc_meta = {k: v for k, v in meta.items() if k not in ("noi_dung", "page_content")}
        self.ghi_nhan_tai_lieu(
            ma_tai_lieu=id_tai_lieu,
            sha256_noi_dung=_tinh_sha256_chuoi(noi_dung),
            so_chunks=1,
            kich_thuoc_bytes=len(noi_dung.encode("utf-8")),
            metadata=doc_meta,
        )

    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        """Thêm danh sách văn bản vào kho `.vaidb`."""
        ids: List[str] = []
        for i, text in enumerate(texts):
            doc_id = f"doc_{len(self._ids) + 1}_{uuid.uuid4().hex[:6]}"
            meta = dict(metadatas[i]) if metadatas and i < len(metadatas) else {}
            self.them_tai_lieu(doc_id, text, meta)
            ids.append(doc_id)
        return ids

    def xay_dung_chi_muc_ivf(
        self,
        so_cum: int = 16,
        so_vong_lap: int = 8,
        nprobe: int = 3,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Xây dựng chỉ mục gần đúng IVF-Flat trên bộ nhớ đệm vector của `.vaidb`."""
        with self._lock:
            if self._vectors is None or len(self._ids) == 0:
                self._ivf_centroids = None
                self._ivf_buckets = {}
                self._ivf_dirty = False
                return {"da_xay_dung": False, "so_cum": 0, "so_vector": 0}

            n_vecs = len(self._ids)
            k = max(1, min(int(so_cum), n_vecs))
            norms = np.maximum(np.linalg.norm(self._vectors, axis=1, keepdims=True), 1e-10)
            vecs_norm = (self._vectors / norms).astype(np.float32)

            rng = np.random.RandomState(seed)
            init_idx = rng.choice(n_vecs, size=k, replace=False)
            centroids = vecs_norm[init_idx].copy()

            labels = np.zeros(n_vecs, dtype=np.int32)
            for _ in range(max(1, int(so_vong_lap))):
                sims = vecs_norm @ centroids.T
                labels = np.argmax(sims, axis=1).astype(np.int32)
                for c in range(k):
                    members = vecs_norm[labels == c]
                    if len(members) > 0:
                        mean_c = np.mean(members, axis=0)
                        n_c = float(np.linalg.norm(mean_c))
                        centroids[c] = (mean_c / n_c if n_c > 1e-10 else mean_c).astype(np.float32)

            buckets: Dict[int, np.ndarray] = {}
            for c in range(k):
                idx_c = np.where(labels == c)[0]
                if len(idx_c) > 0:
                    buckets[c] = idx_c.astype(np.int32)

            self._ivf_centroids = centroids
            self._ivf_buckets = buckets
            self._ivf_nprobe = max(1, min(int(nprobe), k))
            self._ivf_dirty = False
            return {
                "da_xay_dung": True,
                "so_cum": k,
                "nprobe": self._ivf_nprobe,
                "so_vector": n_vecs,
            }

    def _chu_ky_tap_ids(self) -> str:
        """Tính mã băm xác định danh sách IDs + toàn bộ ma trận vector (có cache, băm 1 lần ở tầng C không sao chép)."""
        if self._cached_sig is not None:
            return self._cached_sig
        h = hashlib.sha256()
        h.update(b"vaidb-sig-v2\x00")
        if self._ids:
            h.update("\x00".join(self._ids).encode("utf-8"))
        h.update(b"\x01")
        if self._vectors is not None and self._vectors.shape[0] > 0:
            arr = self._vectors
            if arr.dtype == np.dtype("<f4") and arr.flags["C_CONTIGUOUS"]:
                h.update(memoryview(arr.ravel().view(np.uint8)))
            else:
                h.update(np.ascontiguousarray(arr, dtype="<f4").tobytes())
        self._cached_sig = h.hexdigest()
        return self._cached_sig

    def _khoang_cach_hnsw(self, query_chuan: np.ndarray, idx: int) -> float:
        """Tính khoảng cách giảm dần theo độ tương đồng (nhỏ hơn là gần hơn) cho duyệt đồ thị HNSW."""
        assert self._vectors is not None
        v = self._vectors[idx]
        if self.khoang_cach == "cosine":
            v_norm = (
                float(self._vector_norms[idx])
                if self._vector_norms is not None
                else float(np.linalg.norm(v))
            )
            if v_norm < 1e-10:
                return 1.0
            return float(1.0 - float(np.dot(query_chuan, v)) / v_norm)
        if self.khoang_cach == "l2":
            diff = v - query_chuan
            return float(np.dot(diff, diff))
        return float(-np.dot(query_chuan, v))

    def _diem_tu_khoang_cach_hnsw(self, query: np.ndarray, idx: int) -> float:
        """Tính điểm tương đồng chính xác của phần tử `idx` nhất quán với tìm kiếm vét cạn."""
        assert self._vectors is not None
        v = self._vectors[idx]
        if self.khoang_cach == "cosine":
            q_norm = float(np.linalg.norm(query))
            v_norm = (
                float(self._vector_norms[idx])
                if self._vector_norms is not None
                else float(np.linalg.norm(v))
            )
            if q_norm < 1e-10 or v_norm < 1e-10:
                return 0.0
            return float(np.dot(v, query) / (q_norm * v_norm))
        if self.khoang_cach == "l2":
            return float(1.0 / (1.0 + float(np.linalg.norm(v - query))))
        return float(np.dot(v, query))

    def _dam_bao_vectors_normed(self) -> Optional[np.ndarray]:
        """Khởi tạo bộ đệm ma trận vector đã chuẩn hóa L2 cho truy vấn HNSW cosine dạng lô."""
        if self.khoang_cach != "cosine" or self._vectors is None:
            return None
        if self._vectors_normed is None or self._vectors_normed.shape != self._vectors.shape:
            norms = (
                self._vector_norms
                if self._vector_norms is not None and self._vector_norms.shape[0] == self._vectors.shape[0]
                else np.linalg.norm(self._vectors, axis=1)
            )
            safe_norms = np.where(norms >= 1e-10, norms, 1.0).astype(np.float32)
            normed = self._vectors / safe_norms[:, np.newaxis]
            zero_mask = norms < 1e-10
            if np.any(zero_mask):
                normed[zero_mask] = 0.0
            self._vectors_normed = np.ascontiguousarray(normed, dtype=np.float32)
        return self._vectors_normed

    def _khoang_cach_hnsw_batch(self, query_chuan: np.ndarray, indices: List[int]) -> np.ndarray:
        """Tính khoảng cách HNSW dạng lô BLAS cho tập hàng xóm `indices` trong một lệnh NumPy duy nhất."""
        assert self._vectors is not None
        if self.khoang_cach == "cosine":
            normed = self._dam_bao_vectors_normed()
            assert normed is not None
            return 1.0 - (normed[indices] @ query_chuan)
        sub = self._vectors[indices]
        if self.khoang_cach == "l2":
            diff = sub - query_chuan
            return np.sum(diff * diff, axis=1)
        return -(sub @ query_chuan)

    def _chuan_hoa_query_hnsw(self, query: np.ndarray) -> np.ndarray:
        """Chuẩn hóa vector truy vấn theo chuẩn khoảng cách của đồ thị HNSW."""
        if self.khoang_cach == "cosine":
            q_norm = float(np.linalg.norm(query))
            return (query / q_norm).astype(np.float32) if q_norm >= 1e-10 else query.astype(np.float32)
        return query.astype(np.float32)

    def _duyet_tang_hnsw(
        self,
        query_chuan: np.ndarray,
        ep: int,
        ef: int,
        tang: int,
    ) -> List[Tuple[float, int]]:
        """Tìm kiếm chùm (beam search) trên tầng `tang` của đồ thị HNSW với tính khoảng cách hàng xóm dạng lô."""
        da_tham: Set[int] = {ep}
        d_ep = self._khoang_cach_hnsw(query_chuan, ep)
        ung_vien: List[Tuple[float, int]] = [(d_ep, ep)]
        ket_qua: List[Tuple[float, int]] = [(-d_ep, ep)]
        layer_adj = self._hnsw_layers[tang]

        while ung_vien:
            c_dist, c_node = heapq.heappop(ung_vien)
            f_dist = -ket_qua[0][0]
            if c_dist > f_dist and len(ket_qua) >= ef:
                break
            chua_tham = [nb for nb in layer_adj.get(c_node, ()) if nb not in da_tham]
            if not chua_tham:
                continue
            da_tham.update(chua_tham)
            dists = self._khoang_cach_hnsw_batch(query_chuan, chua_tham)
            for nb, d_val in zip(chua_tham, dists.tolist()):
                d_nb = float(d_val)
                if len(ket_qua) < ef or d_nb < -ket_qua[0][0]:
                    heapq.heappush(ung_vien, (d_nb, nb))
                    heapq.heappush(ket_qua, (-d_nb, nb))
                    if len(ket_qua) > ef:
                        heapq.heappop(ket_qua)

        out = [(-neg_d, nid) for neg_d, nid in ket_qua]
        out.sort(key=lambda x: x[0])
        return out

    def _luu_hnsw_sql(self) -> None:
        """Lưu bền vững đồ thị HNSW theo tenant (mã hóa AES-256-GCM nếu bật) vào `.vaidb`."""
        with self._ipc_write_guard():
            self._conn.execute("DELETE FROM vai_hnsw_meta WHERE tenant_id = ?", (self.tenant_id,))
            self._conn.execute("DELETE FROM vai_hnsw_nodes WHERE tenant_id = ?", (self.tenant_id,))
            if self._hnsw_entry_point is None or not self._hnsw_layers:
                self._conn.commit()
                return
            self._mark_encrypted_at_rest_sql()
            aad_hnsw = f"vaidb_hnsw:{self.tenant_id}"
            meta_rows = [
                (self.tenant_id, k, self._enc_text(v, aad_hnsw))
                for k, v in (
                    ("entry_point", str(self._hnsw_entry_point)),
                    ("max_level", str(self._hnsw_max_level)),
                    ("m", str(self._hnsw_m)),
                    ("ef_construction", str(self._hnsw_ef_construction)),
                    ("ef_search", str(self._hnsw_ef_search)),
                    ("so_nut", str(len(self._ids))),
                    ("khoang_cach", self.khoang_cach),
                    ("chu_ky_du_lieu", self._chu_ky_tap_ids()),
                )
            ]
            self._conn.executemany(
                "INSERT OR REPLACE INTO vai_hnsw_meta(tenant_id, khoa, gia_tri) VALUES (?, ?, ?)",
                meta_rows,
            )
            node_rows: List[Tuple[str, int, int, str]] = []
            for tang, adj in enumerate(self._hnsw_layers):
                for nut_idx, hang_xom in adj.items():
                    enc_adj = self._enc_text(json.dumps(hang_xom), aad_hnsw)
                    node_rows.append((self.tenant_id, int(nut_idx), int(tang), enc_adj))
            if node_rows:
                self._conn.executemany(
                    "INSERT OR REPLACE INTO vai_hnsw_nodes(tenant_id, nut_idx, tang, hang_xom_json) VALUES (?, ?, ?, ?)",
                    node_rows,
                )
            self._conn.commit()

    def _nap_hnsw_sql(self) -> bool:
        """Tự động nạp lại đồ thị HNSW bền vững theo tenant từ `.vaidb` nếu chữ ký dữ liệu còn khớp."""
        self._hnsw_layers = []
        self._hnsw_entry_point = None
        self._hnsw_max_level = -1
        self._hnsw_dirty = True
        if not self._ids:
            return False
        try:
            meta_rows = self._conn.execute(
                "SELECT khoa, gia_tri FROM vai_hnsw_meta WHERE tenant_id = ?",
                (self.tenant_id,),
            ).fetchall()
        except sqlite3.OperationalError:
            return False
        if not meta_rows:
            return False
        aad_hnsw = f"vaidb_hnsw:{self.tenant_id}"
        meta = {str(r["khoa"]): self._dec_text(str(r["gia_tri"]), aad_hnsw) for r in meta_rows}
        if (
            meta.get("so_nut") != str(len(self._ids))
            or meta.get("khoang_cach") != self.khoang_cach
            or meta.get("chu_ky_du_lieu") != self._chu_ky_tap_ids()
        ):
            return False
        max_level = int(meta.get("max_level", "-1"))
        entry_point = int(meta.get("entry_point", "-1"))
        if max_level < 0 or not (0 <= entry_point < len(self._ids)):
            return False
        layers: List[Dict[int, List[int]]] = [{} for _ in range(max_level + 1)]
        rows = self._conn.execute(
            "SELECT nut_idx, tang, hang_xom_json FROM vai_hnsw_nodes WHERE tenant_id = ?",
            (self.tenant_id,),
        ).fetchall()
        for r in rows:
            t_idx = int(r["tang"])
            n_idx = int(r["nut_idx"])
            adj_raw = self._dec_text(str(r["hang_xom_json"]), aad_hnsw)
            if 0 <= t_idx <= max_level and 0 <= n_idx < len(self._ids):
                layers[t_idx][n_idx] = [int(x) for x in json.loads(adj_raw)]
        if not layers[0]:
            return False
        self._hnsw_layers = layers
        self._hnsw_entry_point = entry_point
        self._hnsw_max_level = max_level
        self._hnsw_m = int(meta.get("m", str(self._hnsw_m)))
        self._hnsw_ef_construction = int(meta.get("ef_construction", str(self._hnsw_ef_construction)))
        self._hnsw_ef_search = int(meta.get("ef_search", str(self._hnsw_ef_search)))
        self._hnsw_dirty = False
        return True

    def xay_dung_chi_muc_hnsw(
        self,
        m: int = 12,
        ef_construction: int = 64,
        ef_search: int = 48,
        seed: int = 42,
        luu_xuong_dia: bool = True,
    ) -> Dict[str, Any]:
        """Xây dựng đồ thị chỉ mục đa tầng HNSW (Hierarchical Navigable Small World) và lưu bền vững trực tiếp vào `.vaidb`."""
        with self._lock:
            if self._vectors is None or len(self._ids) == 0:
                self._hnsw_layers = []
                self._hnsw_entry_point = None
                self._hnsw_max_level = -1
                self._hnsw_dirty = False
                if luu_xuong_dia:
                    self._luu_hnsw_sql()
                return {"da_xay_dung": False, "so_nut": 0, "so_tang": 0}

            n_vecs = len(self._ids)
            m_val = max(4, int(m))
            max_m0 = m_val * 2
            ef_c = max(m_val * 2, int(ef_construction))
            ef_s = max(m_val, int(ef_search))
            m_l = 1.0 / math.log(float(m_val))
            rng = np.random.RandomState(seed)

            self._hnsw_m = m_val
            self._hnsw_ef_construction = ef_c
            self._hnsw_ef_search = ef_s
            self._hnsw_layers = [{0: []}]
            self._hnsw_entry_point = 0
            self._hnsw_max_level = 0

            for idx in range(1, n_vecs):
                u_val = max(float(rng.uniform()), 1e-12)
                level = int(-math.log(u_val) * m_l)
                while len(self._hnsw_layers) <= level:
                    self._hnsw_layers.append({})

                q_vec = self._chuan_hoa_query_hnsw(self._vectors[idx])
                ep = int(self._hnsw_entry_point)
                curr_d = self._khoang_cach_hnsw(q_vec, ep)

                for tang in range(self._hnsw_max_level, level, -1):
                    changed = True
                    while changed:
                        changed = False
                        for nb in self._hnsw_layers[tang].get(ep, ()):
                            d_nb = self._khoang_cach_hnsw(q_vec, nb)
                            if d_nb < curr_d:
                                curr_d = d_nb
                                ep = nb
                                changed = True

                for tang in range(min(level, self._hnsw_max_level), -1, -1):
                    cands = self._duyet_tang_hnsw(q_vec, ep, ef_c, tang)
                    if cands:
                        ep = cands[0][1]
                    cap = max_m0 if tang == 0 else m_val
                    neighbors = [nid for _, nid in cands[:cap] if nid != idx]
                    self._hnsw_layers[tang][idx] = neighbors
                    for nb in neighbors:
                        nb_list = self._hnsw_layers[tang].setdefault(nb, [])
                        if idx not in nb_list:
                            nb_list.append(idx)
                        if len(nb_list) > cap:
                            nb_q = self._chuan_hoa_query_hnsw(self._vectors[nb])
                            scored_nb = [(self._khoang_cach_hnsw(nb_q, x), x) for x in nb_list]
                            scored_nb.sort(key=lambda pair: pair[0])
                            self._hnsw_layers[tang][nb] = [x for _, x in scored_nb[:cap]]

                for tang in range(self._hnsw_max_level + 1, level + 1):
                    self._hnsw_layers[tang][idx] = []

                if level > self._hnsw_max_level:
                    self._hnsw_max_level = level
                    self._hnsw_entry_point = idx

            self._hnsw_dirty = False
            if luu_xuong_dia:
                self._luu_hnsw_sql()

            return {
                "da_xay_dung": True,
                "so_nut": n_vecs,
                "so_tang": self._hnsw_max_level + 1,
                "m": m_val,
                "ef_construction": ef_c,
                "ef_search": ef_s,
                "da_luu_ben_vung": bool(luu_xuong_dia),
            }

    def _luu_chi_muc_luong_tu_sql(self) -> None:
        """Lưu bền vững chỉ mục lượng tử hóa / Rust HNSW theo tenant (mã hóa AES-256-GCM nếu bật) trong `.vaidb`."""
        with self._ipc_write_guard():
            self._conn.execute("DELETE FROM vai_quant_index WHERE tenant_id = ?", (self.tenant_id,))
            if self._quant_index is None or self._quant_dirty:
                self._conn.commit()
                return
            self._mark_encrypted_at_rest_sql()
            aad_quant = f"vaidb_quant:{self.tenant_id}"
            blob = self._quant_index.luu_bytes()
            meta_json = json.dumps(
                {
                    "che_do": self._quant_index.che_do,
                    "so_nut": len(self._ids),
                    "khoang_cach": self.khoang_cach,
                    "chu_ky_du_lieu": self._chu_ky_tap_ids(),
                }
            ).encode("utf-8")
            stored_meta = self._enc_blob(meta_json, aad_quant)
            stored_blob = self._enc_blob(blob, aad_quant)
            self._conn.executemany(
                "INSERT OR REPLACE INTO vai_quant_index(tenant_id, khoa, gia_tri) VALUES (?, ?, ?)",
                [
                    (self.tenant_id, "meta", sqlite3.Binary(stored_meta)),
                    (self.tenant_id, "blob", sqlite3.Binary(stored_blob)),
                ],
            )
            self._conn.commit()

    def _nap_chi_muc_luong_tu_sql(self) -> bool:
        """Khôi phục tự động chỉ mục lượng tử hóa / Rust HNSW theo tenant từ `.vaidb` nếu dữ liệu chưa đổi."""
        self._quant_index = None
        self._quant_dirty = True
        if not self._ids:
            return False
        try:
            rows = self._conn.execute(
                "SELECT khoa, gia_tri FROM vai_quant_index WHERE tenant_id = ?",
                (self.tenant_id,),
            ).fetchall()
        except sqlite3.OperationalError:
            return False
        if not rows:
            return False
        data_map = {str(r["khoa"]): bytes(r["gia_tri"]) for r in rows}
        if "meta" not in data_map or "blob" not in data_map:
            return False
        aad_quant = f"vaidb_quant:{self.tenant_id}"
        meta_pt = self._dec_blob(data_map["meta"], aad_quant)
        blob_pt = self._dec_blob(data_map["blob"], aad_quant)
        try:
            meta = json.loads(meta_pt.decode("utf-8"))
        except Exception:
            return False
        if (
            int(meta.get("so_nut", -1)) != len(self._ids)
            or meta.get("khoang_cach") != self.khoang_cach
            or meta.get("chu_ky_du_lieu") != self._chu_ky_tap_ids()
        ):
            return False
        try:
            from vietnamese_ai.rag.quantized_index import ChiMucVectorLuongTu

            self._quant_index = ChiMucVectorLuongTu.tai_bytes(blob_pt)
            self._quant_dirty = False
            return True
        except Exception:
            self._quant_index = None
            self._quant_dirty = True
            return False

    def xay_dung_chi_muc_luong_tu(
        self,
        che_do: str = "hnsw_sq8",
        m: int = 16,
        ef_construction: int = 100,
        ef_search: int = 64,
        oversample: int = 8,
        seed: int = 42,
        luu_xuong_dia: bool = True,
    ) -> Dict[str, Any]:
        """Xây dựng chỉ mục vector lượng tử hóa (`sq8`, `binary`, `binary_rescore`, `hnsw_sq8`, `hnsw_fp32`) và lưu vào `.vaidb`."""
        from vietnamese_ai.rag.quantized_index import ChiMucVectorLuongTu

        with self._lock:
            if self._vectors is None or len(self._ids) == 0:
                self._quant_index = None
                self._quant_dirty = True
                if luu_xuong_dia:
                    self._luu_chi_muc_luong_tu_sql()
                return {"da_xay_dung": False, "che_do": che_do, "so_vector": 0}

            idx = ChiMucVectorLuongTu(
                che_do=che_do,
                m=m,
                ef_construction=ef_construction,
                ef_search=ef_search,
                oversample=oversample,
                seed=seed,
            )
            stats = idx.xay_dung(self._vectors)
            self._quant_index = idx
            self._quant_dirty = False
            if luu_xuong_dia:
                self._luu_chi_muc_luong_tu_sql()
            return {"da_xay_dung": True, "da_luu_ben_vung": bool(luu_xuong_dia), **stats}

    def _tim_kiem_hnsw(
        self,
        query: np.ndarray,
        top_k: int,
        bo_loc: Optional[Dict[str, Any]] = None,
    ) -> Optional[List[Tuple[int, float]]]:
        """Truy vấn trên đồ thị HNSW, hỗ trợ duyệt có nhận thức bộ lọc metadata (Pre-Filtered Search)."""
        if (
            self._hnsw_dirty
            or self._hnsw_entry_point is None
            or not self._hnsw_layers
            or self._vectors is None
        ):
            return None

        q_chuan = self._chuan_hoa_query_hnsw(query)
        ep = int(self._hnsw_entry_point)
        curr_d = self._khoang_cach_hnsw(q_chuan, ep)
        for tang in range(self._hnsw_max_level, 0, -1):
            changed = True
            while changed:
                changed = False
                for nb in self._hnsw_layers[tang].get(ep, ()):
                    d_nb = self._khoang_cach_hnsw(q_chuan, nb)
                    if d_nb < curr_d:
                        curr_d = d_nb
                        ep = nb
                        changed = True

        ef = (
            max(self._hnsw_ef_search * 2, top_k * 6)
            if bo_loc is not None
            else max(self._hnsw_ef_search, top_k * 2)
        )
        cands = self._duyet_tang_hnsw(q_chuan, ep, min(ef, len(self._ids)), 0)
        scored: List[Tuple[int, float]] = []
        for _, nid in cands:
            if bo_loc is not None and not self._khop_bo_loc(self._lay_metadata_theo_idx(nid), bo_loc):
                continue
            scored.append((nid, self._diem_tu_khoang_cach_hnsw(query, nid)))

        if bo_loc is not None and len(scored) < top_k:
            return None
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored

    @staticmethod
    def _khop_bo_loc(meta: Dict[str, Any], bo_loc: Optional[Dict[str, Any]]) -> bool:
        """Kiểm tra metadata có thỏa điều kiện lọc key-value hay không."""
        if not bo_loc:
            return True
        return all(meta.get(k) == v for k, v in bo_loc.items())

    def tim_kiem(
        self,
        query_vector: Union[np.ndarray, str],
        top_k: int = 5,
        nguong: Optional[float] = None,
        bo_loc: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Tìm kiếm vector gần nhất trên kho `.vaidb` (hỗ trợ tăng tốc Rust Core, BLAS argpartition & nạp metadata lười)."""
        with self._lock:
            if self._vectors is None or len(self._ids) == 0:
                return []

            if isinstance(query_vector, str):
                query = self._nhung_chuoi(query_vector).astype(np.float32).flatten()
            else:
                query = np.asarray(query_vector, dtype=np.float32).flatten()

            if query.shape[0] != self.kich_thuoc:
                raise ValueError(f"Query vector phải có {self.kich_thuoc} chiều, nhận được {query.shape[0]}")

            k_top = max(int(top_k), 1)
            ranked_pairs: List[Tuple[int, float]] = []
            if (
                self._quant_index is not None
                and not self._quant_dirty
                and bo_loc is None
                and self.khoang_cach == "cosine"
            ):
                ranked_pairs = self._quant_index.tim_kiem(query, top_k=k_top)
            elif (hnsw_res := self._tim_kiem_hnsw(query, top_k=k_top, bo_loc=bo_loc)) is not None:
                ranked_pairs = hnsw_res
            else:
                cand_indices: Optional[np.ndarray] = None
                if (
                    not self._ivf_dirty
                    and self._ivf_centroids is not None
                    and self._ivf_buckets
                    and bo_loc is None
                    and self.khoang_cach == "cosine"
                ):
                    q_norm = float(np.linalg.norm(query))
                    q_unit = query / q_norm if q_norm > 1e-10 else query
                    c_sims = self._ivf_centroids @ q_unit
                    top_c = np.argsort(c_sims)[::-1][: self._ivf_nprobe]
                    picked = [self._ivf_buckets[int(c)] for c in top_c if int(c) in self._ivf_buckets]
                    if picked:
                        cand_indices = np.concatenate(picked)

                if cand_indices is not None and len(cand_indices) > 0:
                    sub_vecs = self._vectors[cand_indices]
                    q_norm = float(np.linalg.norm(query))
                    if q_norm < 1e-10:
                        sub_scores = np.zeros(len(cand_indices), dtype=np.float32)
                    else:
                        sub_norms = (
                            self._vector_norms[cand_indices]
                            if self._vector_norms is not None
                            else np.linalg.norm(sub_vecs, axis=1)
                        )
                        sub_norms = np.maximum(sub_norms, 1e-10)
                        sub_scores = (sub_vecs @ query) / (sub_norms * q_norm)
                    if bo_loc is None and len(sub_scores) > k_top:
                        part = np.argpartition(sub_scores, -k_top)[-k_top:]
                        order = part[np.argsort(sub_scores[part])[::-1]]
                    else:
                        order = np.argsort(sub_scores)[::-1]
                    ranked_pairs = [(int(cand_indices[i]), float(sub_scores[i])) for i in order]
                else:
                    if self.khoang_cach == "cosine":
                        q_norm = float(np.linalg.norm(query))
                        if (
                            bo_loc is None
                            and not self._tai_metadata_luoi
                            and q_norm >= 1e-10
                            and _rust_core is not None
                            and hasattr(_rust_core, "fast_top_k_cosine_bytes")
                        ):
                            try:
                                q_bytes = np.ascontiguousarray(query, dtype="<f4").tobytes()
                                if self._vec_bytes_cache is None:
                                    self._vec_bytes_cache = np.ascontiguousarray(
                                        self._vectors, dtype="<f4"
                                    ).tobytes()
                                mat_bytes = self._vec_bytes_cache
                                k_fetch = min(len(self._ids), k_top)
                                rust_res = _rust_core.fast_top_k_cosine_bytes(
                                    q_bytes,
                                    mat_bytes,
                                    len(self._ids),
                                    int(self._vectors.shape[1]),
                                    k_fetch,
                                )
                                ranked_pairs = [(int(idx), float(sc)) for idx, sc in rust_res]
                            except Exception:
                                ranked_pairs = self._tinh_diem_toan_bo(query, top_k=k_top)
                        else:
                            ranked_pairs = self._tinh_diem_toan_bo(query, top_k=k_top if bo_loc is None else None)
                    else:
                        ranked_pairs = self._tinh_diem_toan_bo(query, top_k=k_top if bo_loc is None else None)

            if top_k <= 0:
                return []

            if bo_loc is None:
                selected: List[Tuple[str, float]] = []
                for idx, score in ranked_pairs:
                    if nguong is not None and score < nguong:
                        continue
                    selected.append((self._ids[idx], float(score)))
                    if len(selected) >= top_k:
                        break
                if not selected:
                    return []
                meta_map = self._lay_metadata_nhieu_ma([ma for ma, _ in selected])
                return [
                    {
                        "ma": ma,
                        "diem": score,
                        "metadata": meta_map.get(ma, {}),
                    }
                    for ma, score in selected
                ]

            ket_qua: List[Dict[str, Any]] = []
            for idx, score in ranked_pairs:
                if nguong is not None and score < nguong:
                    continue
                meta = self._lay_metadata_theo_idx(idx)
                if not self._khop_bo_loc(meta, bo_loc):
                    continue
                ket_qua.append(
                    {
                        "ma": self._ids[idx],
                        "diem": float(score),
                        "metadata": meta,
                    }
                )
                if len(ket_qua) >= top_k:
                    break
            return ket_qua

    def _tinh_diem_toan_bo(
        self,
        query: np.ndarray,
        top_k: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        """Tính điểm tương đồng vector bằng NumPy BLAS (dùng `argpartition` O(N) khi chỉ cần top-K)."""
        assert self._vectors is not None
        if self.khoang_cach == "cosine":
            q_norm = float(np.linalg.norm(query))
            if q_norm < 1e-10:
                scores = np.zeros(len(self._ids), dtype=np.float32)
            else:
                norms = (
                    self._vector_norms
                    if self._vector_norms is not None
                    else np.linalg.norm(self._vectors, axis=1)
                )
                norms = np.maximum(norms, 1e-10)
                scores = (self._vectors @ query) / (norms * q_norm)
        elif self.khoang_cach == "l2":
            diffs = self._vectors - query.reshape(1, -1)
            scores = 1.0 / (1.0 + np.linalg.norm(diffs, axis=1))
        else:
            scores = self._vectors @ query

        n_scores = len(scores)
        if top_k is not None and 0 < top_k < n_scores:
            k_sel = int(top_k)
            part = np.argpartition(scores, -k_sel)[-k_sel:]
            order = part[np.argsort(scores[part])[::-1]]
        else:
            order = np.argsort(scores)[::-1]
        return [(int(i), float(scores[i])) for i in order]

    def _tao_ke_hoach_truy_van_blind(self, cau_hoi: str) -> Tuple[List[str], bool]:
        """Lập kế hoạch truy vấn Blind-Index FTS5 có cắt tỉa theo tần suất tài liệu (DF) cho quy mô 100k+ chunks."""
        q_toks = self._tao_blind_tokens_list(cau_hoi, max_tokens=32)
        if not q_toks:
            return ([], True)
        if len(self._ids) <= 2000:
            return ([" OR ".join(q_toks)], False)

        placeholders = ",".join("?" for _ in q_toks)
        df_rows = self._conn.execute(
            f"SELECT blind_token, doc_freq FROM vai_blind_df WHERE tenant_id = ? AND blind_token IN ({placeholders})",
            [self.tenant_id, *q_toks],
        ).fetchall()
        df_map = {str(r["blind_token"]): int(r["doc_freq"]) for r in df_rows}
        if not df_map:
            has_df = (
                self._conn.execute(
                    "SELECT 1 FROM vai_blind_df WHERE tenant_id = ? LIMIT 1",
                    (self.tenant_id,),
                ).fetchone()
                is not None
            )
            if has_df:
                return ([], True)
            return ([" OR ".join(q_toks)], False)

        present = sorted((df, tok) for tok, df in df_map.items() if df > 0)
        if not present:
            return ([], True)

        rare_cap = max(1000, int(len(self._ids) * 0.05))
        selective = [tok for df, tok in present if df <= rare_cap]
        plans: List[str] = []
        if selective:
            plans.append(" OR ".join(selective[:12]))
            sel_set = set(selective)
            remaining = [tok for _, tok in present if tok not in sel_set]
            if remaining:
                plans.append(" AND ".join(remaining[:4]))
        else:
            plans.append(" AND ".join(tok for _, tok in present[:4]))
            if len(present) > 1:
                plans.append(" OR ".join(tok for _, tok in present[:2]))
        return (plans, False)

    def _kiem_tra_co_blind_fts(self) -> bool:
        """Kiểm tra (có cache) xem `vai_chunks_blind_fts` đã có dữ liệu cho `self.tenant_id` chưa."""
        if self._blind_fts_ready is not None:
            return self._blind_fts_ready
        has_row = (
            self._conn.execute(
                "SELECT 1 FROM vai_chunks_blind_fts WHERE tenant_id = ? LIMIT 1",
                (self.tenant_id,),
            ).fetchone()
            is not None
        )
        self._blind_fts_ready = has_row
        return has_row

    def _ket_qua_fts_tu_rows(
        self,
        rows: List[sqlite3.Row],
        top_k: int,
        nguong: Optional[float],
        bo_loc: Optional[Dict[str, Any]],
        loai_tag: str,
    ) -> List[Dict[str, Any]]:
        """Chuẩn hóa điểm BM25 và chỉ giải mã/nạp metadata cho đúng `top_k` bản ghi khớp của `self.tenant_id`."""
        if not rows or top_k <= 0:
            return []
        prefix = f"{self.tenant_id}\x1f"
        filtered_pks: List[Tuple[str, float]] = []
        for row in rows:
            stored_pk = str(row["ma_chunk"])
            if self.tenant_id == "global":
                if "\x1f" in stored_pk:
                    continue
                ma = stored_pk
            else:
                if not stored_pk.startswith(prefix):
                    continue
                ma = stored_pk[len(prefix) :]
            if ma not in self._id_to_idx:
                continue
            filtered_pks.append((ma, max(0.0, -float(row["rank_bm25"]))))
            if bo_loc is None and len(filtered_pks) >= top_k:
                break

        if not filtered_pks:
            return []

        meta_map = self._lay_metadata_nhieu_ma([ma for ma, _ in filtered_pks])
        tenant_matches: List[Tuple[str, Dict[str, Any], float]] = []
        for ma, raw_s in filtered_pks:
            meta = meta_map.get(ma)
            if meta is None or not self._khop_bo_loc(meta, bo_loc):
                continue
            tenant_matches.append((ma, meta, raw_s))
            if len(tenant_matches) >= top_k:
                break

        if not tenant_matches:
            return []

        max_raw = max(item[2] for item in tenant_matches)
        ket_qua: List[Dict[str, Any]] = []
        for ma, meta, raw_s in tenant_matches:
            diem_chuan = float(raw_s / max_raw) if max_raw > 0.0 else 1.0
            if nguong is not None and diem_chuan < nguong:
                continue
            ket_qua.append(
                {
                    "ma": ma,
                    "diem": diem_chuan,
                    "metadata": meta,
                    "loai": loai_tag,
                }
            )
            if len(ket_qua) >= top_k:
                break
        return ket_qua

    def tim_kiem_fts(
        self,
        cau_hoi: str,
        top_k: int = 5,
        nguong: Optional[float] = None,
        bo_loc: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Tìm kiếm toàn văn bằng SQLite FTS5 BM25 (hoặc Blind-Index FTS5 HMAC-SHA256 O(log N) khi bật mã hóa)."""
        if not cau_hoi or not cau_hoi.strip():
            return []

        with self._lock:
            if not self._ids or top_k <= 0:
                return []

            if self._co_fts5 and self._aesgcm is None:
                expr = _tao_truy_van_fts5(cau_hoi)
                if not expr:
                    return []
                try:
                    rows = self._conn.execute(
                        """
                        SELECT ma_chunk, bm25(vai_chunks_fts) AS rank_bm25
                        FROM vai_chunks_fts
                        WHERE vai_chunks_fts MATCH ? AND tenant_id = ?
                        ORDER BY rank_bm25 ASC
                        LIMIT ?
                        """,
                        (expr, self.tenant_id, max(top_k * 8, 50)),
                    ).fetchall()
                except sqlite3.OperationalError:
                    rows = []
                return self._ket_qua_fts_tu_rows(rows, top_k, nguong, bo_loc, "fts5_bm25")

            # Encrypted O(log N) HMAC-SHA256 Blind-Index FTS5 path (ZERO plaintext in SQLite/WAL)
            if self._aesgcm is not None and self._co_fts5 and self._co_blind_fts and self._blind_key is not None:
                plans, definite_miss = self._tao_ke_hoach_truy_van_blind(cau_hoi)
                if definite_miss:
                    if self._kiem_tra_co_blind_fts():
                        return []
                else:
                    fetch_limit = max(top_k * 16, 100) if bo_loc is not None else max(top_k * 2, 20)
                    rows = []
                    for expr in plans:
                        try:
                            rows = self._conn.execute(
                                """
                                SELECT ma_chunk, bm25(vai_chunks_blind_fts) AS rank_bm25
                                FROM vai_chunks_blind_fts
                                WHERE vai_chunks_blind_fts MATCH ? AND tenant_id = ?
                                ORDER BY rank_bm25 ASC
                                LIMIT ?
                                """,
                                (expr, self.tenant_id, fetch_limit),
                            ).fetchall()
                        except sqlite3.OperationalError:
                            rows = []
                        if rows:
                            break
                    if rows:
                        self._blind_fts_ready = True
                        return self._ket_qua_fts_tu_rows(rows, top_k, nguong, bo_loc, "fts5_blind_index")
                    if self._kiem_tra_co_blind_fts():
                        return []
                    # Legacy pre-Phase2 encrypted .vaidb with empty vai_chunks_blind_fts -> transparent scan fallback

            q_tokens = set(_RE_ASCII_TOK.findall(_bo_dau_tieng_viet(cau_hoi)))
            if not q_tokens:
                return []
            loai_tag = "fts_encrypted_memory" if self._aesgcm is not None else "fts_fallback"
            scored_items: List[Tuple[float, str, Dict[str, Any]]] = []
            if not self._tai_metadata_luoi:
                for idx, meta in enumerate(self._metadata):
                    if not self._khop_bo_loc(meta, bo_loc):
                        continue
                    nd_raw = str(meta.get("noi_dung") or meta.get("page_content") or meta.get("text") or "")
                    d_tokens = set(_RE_ASCII_TOK.findall(_bo_dau_tieng_viet(nd_raw)))
                    if not d_tokens:
                        continue
                    ov = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
                    if ov > 0:
                        scored_items.append((ov, self._ids[idx], self._hoan_thien_metadata_doc(meta)))
            else:
                scan_rows = self._conn.execute(
                    "SELECT ma_chunk, metadata_json FROM vai_chunks WHERE tenant_id = ? ORDER BY rowid ASC",
                    (self.tenant_id,),
                ).fetchall()
                for r in scan_rows:
                    stored_pk = str(r["ma_chunk"])
                    ma = self._strip_chunk_pk(stored_pk)
                    meta_str = self._dec_text(str(r["metadata_json"]), f"vaidb-meta:{self.tenant_id}:{stored_pk}")
                    meta = self._hoan_thien_metadata_doc(json.loads(meta_str))
                    if not self._khop_bo_loc(meta, bo_loc):
                        continue
                    nd_raw = str(meta.get("noi_dung") or meta.get("page_content") or meta.get("text") or "")
                    d_tokens = set(_RE_ASCII_TOK.findall(_bo_dau_tieng_viet(nd_raw)))
                    if not d_tokens:
                        continue
                    ov = len(q_tokens & d_tokens) / max(len(q_tokens), 1)
                    if ov > 0:
                        scored_items.append((ov, ma, meta))

            scored_items.sort(key=lambda x: x[0], reverse=True)
            out: List[Dict[str, Any]] = []
            for sc, ma, meta in scored_items[:top_k]:
                if nguong is not None and sc < nguong:
                    continue
                out.append(
                    {
                        "ma": ma,
                        "diem": float(sc),
                        "metadata": meta,
                        "loai": loai_tag,
                    }
                )
            return out

    def tim_kiem_lai(
        self,
        cau_hoi: str,
        query_vector: Optional[np.ndarray] = None,
        top_k: int = 5,
        trong_so_semantic: float = 0.65,
        nguong: Optional[float] = None,
        bo_loc: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Tìm kiếm lai trực tiếp trên `.vaidb` (kết hợp Vector Cosine và SQLite FTS5 BM25)."""
        q_vec = query_vector if query_vector is not None else self._nhung_chuoi(cau_hoi)
        sem_res = self.tim_kiem(q_vec, top_k=top_k * 2, nguong=None, bo_loc=bo_loc)
        fts_res = self.tim_kiem_fts(cau_hoi, top_k=top_k * 2, nguong=None, bo_loc=bo_loc)

        hop: Dict[str, Dict[str, Any]] = {}
        for item in sem_res:
            hop[item["ma"]] = {
                "ma": item["ma"],
                "diem_semantic": float(item["diem"]),
                "diem_fts": 0.0,
                "metadata": item["metadata"],
            }
        for item in fts_res:
            ma = item["ma"]
            if ma in hop:
                hop[ma]["diem_fts"] = float(item["diem"])
            else:
                hop[ma] = {
                    "ma": ma,
                    "diem_semantic": 0.0,
                    "diem_fts": float(item["diem"]),
                    "metadata": item["metadata"],
                }

        w_sem = float(np.clip(trong_so_semantic, 0.0, 1.0))
        ket_qua: List[Dict[str, Any]] = []
        for info in hop.values():
            diem = w_sem * info["diem_semantic"] + (1.0 - w_sem) * info["diem_fts"]
            if nguong is not None and diem < nguong:
                continue
            ket_qua.append(
                {
                    "ma": info["ma"],
                    "diem": float(diem),
                    "metadata": info["metadata"],
                    "loai": "vaidb_hybrid",
                }
            )
        ket_qua.sort(key=lambda x: x["diem"], reverse=True)
        return ket_qua[:top_k]

    def similarity_search(
        self,
        query: str,
        top_k: int = 3,
        bo_loc: Optional[Dict[str, Any]] = None,
    ) -> List[KetQuaTaiLieu]:
        """Tìm kiếm tài liệu tương đồng trả về `KetQuaTaiLieu`."""
        kq = self.tim_kiem_lai(query, top_k=top_k, bo_loc=bo_loc)
        docs: List[KetQuaTaiLieu] = []
        for item in kq:
            meta = item.get("metadata", {})
            nd = str(meta.get("page_content") or meta.get("noi_dung") or meta.get("text") or "")
            docs.append(
                KetQuaTaiLieu(
                    page_content=nd,
                    metadata=meta,
                    diem=float(item.get("diem", 0.0)),
                    ma=str(item.get("ma", "")),
                )
            )
        return docs

    def thong_ke(self) -> Dict[str, Any]:
        """Trả về thống kê đầy đủ về tệp tri thức `.vaidb`."""
        with self._lock:
            kich_thuoc_tep = (
                self.duong_dan.stat().st_size
                if not self.la_bo_nho_tam and self.duong_dan.exists()
                else 0
            )
            return {
                "dinh_dang": self.PHIEN_BAN_DINH_DANG,
                "duong_dan": self.duong_dan_str,
                "tenant_id": self.tenant_id,
                "encrypted_at_rest": self._aesgcm is not None,
                "inter_process_lock": bool(self._ipc_lock_path is not None and _fcntl is not None),
                "so_tai_lieu": self.so_tai_lieu(),
                "so_luong": len(self._ids),
                "kich_thuoc": self.kich_thuoc,
                "khoang_cach": self.khoang_cach,
                "co_fts5": self._co_fts5,
                "co_blind_fts": bool(self._co_blind_fts and self._aesgcm is not None),
                "tai_metadata_luoi": self._tai_metadata_luoi,
                "chi_muc_ivf": self._ivf_centroids is not None and not self._ivf_dirty,
                "chi_muc_hnsw": self._hnsw_entry_point is not None and not self._hnsw_dirty,
                "so_nut_hnsw": len(self._hnsw_layers[0]) if (self._hnsw_layers and not self._hnsw_dirty) else 0,
                "chi_muc_luong_tu": (
                    self._quant_index.thong_ke_bo_nho()
                    if (self._quant_index is not None and not self._quant_dirty)
                    else None
                ),
                "kich_thuoc_tep_bytes": int(kich_thuoc_tep),
            }

    def dong(self) -> None:
        """Đóng kết nối SQLite an toàn."""
        with self._lock:
            try:
                self._conn.commit()
                self._conn.close()
            except Exception:
                pass

    def close(self) -> None:
        """Alias tiếng Anh cho `dong()`."""
        self.dong()

    def __enter__(self) -> "KhoTriThucVAIDB":
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.dong()

    def __repr__(self) -> str:
        return (
            f"KhoTriThucVAIDB(duong_dan='{self.duong_dan_str}', "
            f"so_tai_lieu={self.so_tai_lieu()}, so_chunks={self.so_luong()}, "
            f"fts5={self._co_fts5})"
        )


VAIDBStore = KhoTriThucVAIDB
SQLiteVectorStore = KhoTriThucVAIDB

__all__ = [
    "KhoTriThucVAIDB",
    "VAIDBStore",
    "SQLiteVectorStore",
]
