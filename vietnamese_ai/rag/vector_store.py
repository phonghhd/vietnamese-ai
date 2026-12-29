"""CSDL Vector - lưu trữ và tìm kiếm vector embeddings."""

import pickle
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np

try:
    import vietnamese_ai_rust as _rust_core  # type: ignore
except ImportError:
    try:
        from vietnamese_ai import vietnamese_ai_rust as _rust_core  # type: ignore
    except ImportError:
        _rust_core = None


class KetQuaTaiLieu:
    """Đối tượng tài liệu trả về từ similarity_search (tương thích cả thuộc tính và dict)."""

    def __init__(self, page_content: str, metadata: Dict[str, Any], diem: float = 0.0, ma: str = ""):
        self.page_content = page_content
        self.noi_dung = page_content
        self.metadata = metadata
        self.diem = diem
        self.ma = ma

    def __getitem__(self, key: str) -> Any:
        if key == "page_content" or key == "noi_dung":
            return self.page_content
        if key == "metadata":
            return self.metadata
        if key == "diem":
            return self.diem
        if key == "ma":
            return self.ma
        return self.metadata.get(key)


class CSDLVector:
    """
    Cơ sở dữ liệu vector in-memory cho RAG.

    Hỗ trợ cosine similarity, L2 distance và inner product.
    Có thể lưu/tải từ file JSON hoặc pickle.

    Sử dụng:
        >>> csdl = CSDLVector(kich_thuoc=128, khoang_cach="cosine")
        >>> csdl.chen("doc_1", vector_1, {"noi_dung": "Hello world"})
        >>> csdl.chen("doc_2", vector_2, {"noi_dung": "Xin chao"})
        >>> ket_qua = csdl.tim_kiem(query_vector, top_k=5)
    """

    def __init__(
        self,
        kich_thuoc: int = 128,
        khoang_cach: str = "cosine",
        suc_chua_toi_da: int = 100000,
    ):
        if khoang_cach not in ("cosine", "l2", "inner_product"):
            raise ValueError("khoang_cach phải là: cosine, l2, inner_product")

        self.kich_thuoc = kich_thuoc
        self.khoang_cach = khoang_cach
        self.suc_chua_toi_da = suc_chua_toi_da

        self._ids: List[str] = []
        self._vectors: Optional[np.ndarray] = None
        self._metadata: List[Dict[str, Any]] = []
        self._id_to_idx: Dict[str, int] = {}
        self._bo_nhung_mac_dinh: Optional[Any] = None
        self._ivf_centroids: Optional[np.ndarray] = None
        self._ivf_buckets: Dict[int, np.ndarray] = {}
        self._ivf_nprobe: int = 3
        self._ivf_dirty: bool = True

    def chen(
        self,
        ma: str,
        vector: np.ndarray,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Chen một vector vào CSDL."""
        vector = np.asarray(vector, dtype=np.float32).flatten()
        if len(self._ids) == 0 and vector.shape[0] != self.kich_thuoc:
            self.kich_thuoc = int(vector.shape[0])
            self._vectors = None
        if vector.shape[0] != self.kich_thuoc:
            raise ValueError(f"Vector phải có {self.kich_thuoc} chiều, nhận được {vector.shape[0]}")

        if len(self._ids) >= self.suc_chua_toi_da:
            raise RuntimeError(
                f"Đã đạt giới hạn {self.suc_chua_toi_da} vectors. "
                "Tăng suc_chua_toi_da hoặc xóa bớt."
            )

        if ma in self._id_to_idx:
            idx = self._id_to_idx[ma]
            if self._vectors is not None:
                self._vectors[idx] = vector
            self._metadata[idx] = metadata or {}
            self._ivf_dirty = True
            return

        idx = len(self._ids)
        self._ids.append(ma)
        self._metadata.append(metadata or {})
        self._id_to_idx[ma] = idx
        self._ivf_dirty = True

        if self._vectors is None:
            self._vectors = vector.reshape(1, -1)
        else:
            self._vectors = np.vstack([self._vectors, vector.reshape(1, -1)])

    def chen_batch(
        self,
        ma_list: List[str],
        vectors: np.ndarray,
        metadata_list: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Chen nhiều vector cùng lúc."""
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if len(self._ids) == 0 and vectors.shape[1] != self.kich_thuoc:
            self.kich_thuoc = int(vectors.shape[1])
            self._vectors = None
        if vectors.shape[1] != self.kich_thuoc:
            raise ValueError(
                f"Vector phải có {self.kich_thuoc} chiều, nhận được {vectors.shape[1]}"
            )
        if metadata_list is None:
            metadata_list = [{}] * len(ma_list)

        for ma, vec, meta in zip(ma_list, vectors, metadata_list):
            self.chen(ma, vec, meta)

    def xoa(self, ma: str) -> bool:
        """Xóa một vector theo ID."""
        if ma not in self._id_to_idx:
            return False

        idx = self._id_to_idx[ma]
        del self._id_to_idx[ma]
        self._ids.pop(idx)
        self._metadata.pop(idx)

        if self._vectors is not None:
            self._vectors = np.delete(self._vectors, idx, axis=0)
            if len(self._ids) == 0:
                self._vectors = None

        self._id_to_idx = {ma: i for i, ma in enumerate(self._ids)}
        self._ivf_dirty = True
        return True

    def xay_dung_chi_muc_ivf(
        self,
        so_cum: int = 16,
        so_vong_lap: int = 8,
        nprobe: int = 3,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Xây dựng chỉ mục gần đúng IVF-Flat (K-Means trên vector chuẩn hóa L2) giúp tìm kiếm dưới 5 ms ở quy mô lớn."""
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

    def _nhung_chuoi(self, van_ban: str) -> np.ndarray:
        """Nhúng chuỗi văn bản sang vector có kích thước bằng kich_thuoc của CSDL."""
        from vietnamese_ai.rag.embedder import BoNhungVanBan

        if (
            not hasattr(self, "_bo_nhung_mac_dinh")
            or self._bo_nhung_mac_dinh is None
            or getattr(self._bo_nhung_mac_dinh, "kich_thuoc", None) != self.kich_thuoc
        ):
            self._bo_nhung_mac_dinh = BoNhungVanBan(
                kich_thuoc=self.kich_thuoc, phuong_phap="hash"
            )
        return self._bo_nhung_mac_dinh.nhung_mot(van_ban)

    def them_tai_lieu(
        self,
        id_tai_lieu: str,
        noi_dung: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Nhúng và chèn trực tiếp một tài liệu văn bản vào CSDLVector."""
        meta = dict(metadata) if metadata else {}
        meta.setdefault("noi_dung", noi_dung)
        meta.setdefault("page_content", noi_dung)
        vector = self._nhung_chuoi(noi_dung)
        self.chen(id_tai_lieu, vector, meta)

    def add_documents(
        self,
        texts: List[str],
        metadatas: Optional[List[Dict[str, Any]]] = None,
    ) -> List[str]:
        """Thêm danh sách văn bản vào CSDLVector (tương thích MemGPT / LangChain API)."""
        ids: List[str] = []
        for i, text in enumerate(texts):
            doc_id = f"doc_{len(self._ids) + 1}_{uuid.uuid4().hex[:6]}"
            meta = dict(metadatas[i]) if metadatas and i < len(metadatas) else {}
            self.them_tai_lieu(doc_id, text, meta)
            ids.append(doc_id)
        return ids

    def similarity_search(
        self,
        query: str,
        top_k: int = 3,
        bo_loc: Optional[Dict[str, Any]] = None,
    ) -> List[KetQuaTaiLieu]:
        """Tìm kiếm tài liệu tương đồng theo truy vấn văn bản."""
        ket_qua = self.tim_kiem(query, top_k=top_k, bo_loc=bo_loc)
        docs: List[KetQuaTaiLieu] = []
        for item in ket_qua:
            meta = item.get("metadata", {})
            noi_dung = meta.get("page_content") or meta.get("noi_dung") or meta.get("text") or ""
            docs.append(
                KetQuaTaiLieu(
                    page_content=noi_dung,
                    metadata=meta,
                    diem=float(item.get("diem", 0.0)),
                    ma=str(item.get("ma", "")),
                )
            )
        return docs

    def tim_kiem(
        self,
        query_vector: Union[np.ndarray, str],
        top_k: int = 5,
        nguong: Optional[float] = None,
        bo_loc: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """
        Tìm kiếm vector gần nhất.

        Args:
            query_vector: Vector truy vấn hoặc chuỗi văn bản truy vấn
            top_k: Số kết quả trả về
            nguong: Ngưỡng điểm tối thiểu
            bo_loc: Metadata filter (key-value match)

        Returns:
            Danh sách kết quả [{ma, diem, metadata}, ...]
        """
        if self._vectors is None or len(self._ids) == 0:
            return []

        if isinstance(query_vector, str):
            query = self._nhung_chuoi(query_vector).astype(np.float32).flatten()
        else:
            query = np.asarray(query_vector, dtype=np.float32).flatten()
        if query.shape[0] != self.kich_thuoc:
            raise ValueError(f"Query vector phải có {self.kich_thuoc} chiều")

        if (
            self.khoang_cach == "cosine"
            and bo_loc is None
            and self._ivf_centroids is not None
            and not self._ivf_dirty
            and len(self._ids) > top_k
        ):
            q_norm = float(np.linalg.norm(query))
            if q_norm > 1e-10:
                q_unit = (query / q_norm).astype(np.float32)
                c_scores = self._ivf_centroids @ q_unit
                k_probe = min(self._ivf_nprobe, len(c_scores))
                top_clusters = np.argpartition(c_scores, -k_probe)[-k_probe:]
                cand_lists = [self._ivf_buckets[int(c)] for c in top_clusters if int(c) in self._ivf_buckets]
                if cand_lists:
                    cands = np.concatenate(cand_lists)
                    cand_vecs = self._vectors[cands]
                    cand_norms = np.maximum(np.linalg.norm(cand_vecs, axis=1), 1e-10)
                    cand_scores = (cand_vecs @ q_unit) / cand_norms
                    k_take = min(top_k, len(cands))
                    order_loc = np.argsort(cand_scores)[::-1][:k_take]
                    kq_ivf: List[Dict[str, Any]] = []
                    for loc in order_loc:
                        g_idx = int(cands[int(loc)])
                        diem = float(cand_scores[int(loc)])
                        if nguong is not None and diem < nguong:
                            break
                        kq_ivf.append(
                            {
                                "ma": self._ids[g_idx],
                                "diem": diem,
                                "metadata": self._metadata[g_idx],
                            }
                        )
                    return kq_ivf

        if (
            self.khoang_cach == "cosine"
            and bo_loc is None
            and _rust_core is not None
            and hasattr(_rust_core, "fast_top_k_cosine_bytes")
            and len(self._ids) >= 64
        ):
            try:
                q_bytes = np.ascontiguousarray(query, dtype="<f4").tobytes()
                m_bytes = np.ascontiguousarray(self._vectors, dtype="<f4").tobytes()
                top_pairs = _rust_core.fast_top_k_cosine_bytes(
                    q_bytes, m_bytes, len(self._ids), self.kich_thuoc, top_k
                )
                kq_rs: List[Dict[str, Any]] = []
                for idx_r, diem_r in top_pairs:
                    if nguong is not None and float(diem_r) < nguong:
                        break
                    kq_rs.append(
                        {
                            "ma": self._ids[int(idx_r)],
                            "diem": float(diem_r),
                            "metadata": self._metadata[int(idx_r)],
                        }
                    )
                return kq_rs
            except Exception:
                pass

        if self.khoang_cach == "cosine":
            scores = self._cosine_scores(query)
        elif self.khoang_cach == "l2":
            scores = self._l2_scores(query)
        else:
            scores = self._vectors @ query

        # Sắp xếp giảm dần (tối ưu hóa top-k bằng argpartition khi không có bộ lọc)
        if bo_loc is None and len(scores) > top_k * 2:
            partition_idx = np.argpartition(scores, -top_k)[-top_k:]
            chi_so = partition_idx[np.argsort(scores[partition_idx])[::-1]]
        else:
            chi_so = np.argsort(scores)[::-1]

        ket_qua: List[Dict[str, Any]] = []
        for idx in chi_so:
            if len(ket_qua) >= top_k:
                break
            idx = int(idx)
            diem = float(scores[idx])

            if nguong is not None and diem < nguong:
                break

            if bo_loc is not None:
                meta = self._metadata[idx]
                if not all(meta.get(k) == v for k, v in bo_loc.items()):
                    continue

            ket_qua.append(
                {
                    "ma": self._ids[idx],
                    "diem": diem,
                    "metadata": self._metadata[idx],
                }
            )

        return ket_qua

    def lay_vector(self, ma: str) -> Optional[np.ndarray]:
        """Lấy vector theo ID."""
        if ma not in self._id_to_idx or self._vectors is None:
            return None
        return self._vectors[self._id_to_idx[ma]].copy()

    def lay_metadata(self, ma: str) -> Optional[Dict[str, Any]]:
        """Lấy metadata theo ID."""
        if ma not in self._id_to_idx:
            return None
        return self._metadata[self._id_to_idx[ma]].copy()

    def so_luong(self) -> int:
        """Số lượng vector trong CSDL."""
        return len(self._ids)

    def danh_sach_ma(self) -> List[str]:
        """Danh sách tất cả ID."""
        return self._ids.copy()

    def _cosine_scores(self, query: np.ndarray) -> np.ndarray:
        """Tính cosine similarity scores."""
        vecs = self._vectors
        if vecs is None or len(self._ids) == 0:
            return np.zeros(len(self._ids))

        query_norm = np.linalg.norm(query)
        if query_norm < 1e-10:
            return np.zeros(len(self._ids))

        vec_norms = np.linalg.norm(vecs, axis=1)
        vec_norms = np.maximum(vec_norms, 1e-10)

        return (vecs @ query) / (vec_norms * query_norm)

    def _l2_scores(self, query: np.ndarray) -> np.ndarray:
        """Tính L2 distance scores (chuyển thành similarity)."""
        vecs = self._vectors
        if vecs is None or len(self._ids) == 0:
            return np.zeros(len(self._ids))

        diffs = vecs - query.reshape(1, -1)
        distances = np.linalg.norm(diffs, axis=1)
        return 1.0 / (1.0 + distances)

    def xoa_tat_ca(self) -> None:
        """Xóa toàn bộ vector."""
        self._ids.clear()
        self._vectors = None
        self._ivf_centroids = None
        self._ivf_buckets.clear()
        self._ivf_dirty = True
        self._metadata.clear()
        self._id_to_idx.clear()

    def luu(self, duong_dan: str) -> None:
        """Lưu CSDL vector ra file pickle."""
        duong_dan_path = Path(duong_dan)
        duong_dan_path.parent.mkdir(parents=True, exist_ok=True)

        # v27.0.1: Lưu file numpy rời để hỗ trợ mmap (Zero-Copy)
        npy_path = duong_dan_path.with_suffix(".npy")
        if self._vectors is not None:
            np.save(npy_path, self._vectors)

        data = {
            "kich_thuoc": self.kich_thuoc,
            "khoang_cach": self.khoang_cach,
            "ids": self._ids,
            "vectors": self._vectors if self._vectors is None else "mmap", # Xóa data thô
            "metadata": self._metadata,
            "npy_file": npy_path.name if self._vectors is not None else None
        }
        with open(duong_dan_path, "wb") as f:
            pickle.dump(data, f)

    @classmethod
    def tai(cls, duong_dan: str, use_mmap: bool = True) -> "CSDLVector":
        """Tải CSDL vector từ file an toàn qua RestrictedUnpickler + kiểm tra path traversal của tệp .npy."""
        from vietnamese_ai.utils.io_utils import tai_an_toan

        try:
            data = tai_an_toan(duong_dan, cho_phep_mo_hinh=False)
        except FileNotFoundError:
            raise FileNotFoundError(f"Không tìm thấy file: {duong_dan}")
        except pickle.UnpicklingError as e:
            raise pickle.UnpicklingError(f"Lỗi đọc file pickle an toàn: {e}")

        csdl = cls(
            kich_thuoc=data["kich_thuoc"],
            khoang_cach=data["khoang_cach"],
        )
        csdl._ids = data["ids"]
        csdl._metadata = data["metadata"]
        csdl._id_to_idx = {ma: i for i, ma in enumerate(csdl._ids)}

        if data.get("npy_file"):
            raw_npy_name = str(data["npy_file"])
            if (
                "/" in raw_npy_name
                or "\\" in raw_npy_name
                or ".." in raw_npy_name
                or Path(raw_npy_name).name != raw_npy_name
            ):
                raise ValueError(f"Tên tệp npy_file không hợp lệ (chặn path traversal): {raw_npy_name!r}")
            parent_dir = Path(duong_dan).resolve().parent
            npy_path = (parent_dir / raw_npy_name).resolve()
            if npy_path.parent != parent_dir:
                raise ValueError("Đường dẫn tệp npy_file vượt ra ngoài thư mục CSDL vector.")
            if use_mmap:
                # Trỏ thẳng memory-map vào ổ cứng, RAM = 0MB
                csdl._vectors = np.load(npy_path, mmap_mode='r', allow_pickle=False)
            else:
                csdl._vectors = np.load(npy_path, allow_pickle=False)
        elif isinstance(data.get("vectors"), np.ndarray):
            # Tương thích ngược
            csdl._vectors = data["vectors"]
        else:
            csdl._vectors = None

        return csdl

    def thong_ke(self) -> Dict[str, Any]:
        """Thống kê CSDL vector."""
        stats = {
            "so_luong": len(self._ids),
            "kich_thuoc": self.kich_thuoc,
            "khoang_cach": self.khoang_cach,
            "suc_chua_toi_da": self.suc_chua_toi_da,
        }
        if self._vectors is not None and len(self._ids) > 0:
            norms = np.linalg.norm(self._vectors, axis=1)
            stats["vector_norm_tb"] = float(np.mean(norms))
            stats["vector_norm_min"] = float(np.min(norms))
            stats["vector_norm_max"] = float(np.max(norms))
        return stats

    def __repr__(self) -> str:
        return (
            f"CSDLVector(so_luong={len(self._ids)}, "
            f"kich_thuoc={self.kich_thuoc}, "
            f"khoang_cach='{self.khoang_cach}')"
        )
