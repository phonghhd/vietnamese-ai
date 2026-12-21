"""Mô-đun Xác Thực & Kết Nối An Toàn Cụm Swarm CPU (Swarm Zero-Trust Auth & Tailscale Integration).

Cung cấp các cơ chế:
1. Tự động nhận diện dải IP Tailscale WireGuard Mesh (100.64.0.0/10).
2. Xác thực bắt tay Thách thức - Phản hồi (HMAC-SHA256 Challenge-Response) bằng Mã PIN 6 số.
3. Chống tấn công vét cạn (Anti-Brute-Force Rate Limiting).
4. Cơ chế Phê duyệt 1 chạm (One-Click Approval Queue) cho Web UI EvoNet OS và CLI.
5. Quản lý phiên suy luận được ký số (Session Token Management).
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import ipaddress
import os
import secrets
import shutil
import socket
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional


def phat_hien_ip_tailscale() -> Optional[str]:
    """
    Tự động phát hiện địa chỉ IP của thiết bị trong mạng Tailscale.

    Tailscale sử dụng dải địa chỉ Carrier-Grade NAT (CGNAT) chính thức:
    100.64.0.0/10 (từ 100.64.0.0 đến 100.127.255.255).

    Trả về:
        Địa chỉ IPv4 Tailscale nếu tìm thấy (vd: '100.85.12.1'), ngược lại trả về None.
    """
    # Cách 1: Thử gọi lệnh CLI của Tailscale nếu được cài đặt trên máy
    if shutil.which("tailscale"):
        try:
            res = subprocess.run(
                ["tailscale", "ip", "-4"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            ip_ts = res.stdout.strip()
            if ip_ts and _la_ip_tailscale_hop_le(ip_ts):
                return ip_ts
        except Exception:
            pass

    # Cách 2: Quét qua các card mạng nội bộ qua 'ip -4 addr' trên Linux/Unix
    if shutil.which("ip"):
        try:
            res = subprocess.run(
                ["ip", "-4", "-o", "addr", "show"],
                capture_output=True,
                text=True,
                timeout=1.5,
                check=False,
            )
            for line in res.stdout.splitlines():
                parts = line.split()
                for p in parts:
                    if "/" in p:
                        raw_ip = p.split("/")[0]
                        if _la_ip_tailscale_hop_le(raw_ip):
                            return raw_ip
        except Exception:
            pass

    # Cách 3: Quét qua socket getaddrinfo và hostname
    try:
        ten_host = socket.gethostname()
        thong_tin_ip = socket.getaddrinfo(ten_host, None)
        for muc in thong_tin_ip:
            ip = muc[4][0]
            if isinstance(ip, str) and _la_ip_tailscale_hop_le(ip):
                return ip
    except Exception:
        pass

    # Kiểm tra biến môi trường dự phòng (dành cho container/môi trường kiểm thử)
    env_ip = os.environ.get("TAILSCALE_IP")
    if env_ip and _la_ip_tailscale_hop_le(env_ip):
        return env_ip

    return None


_TAILSCALE_NET = ipaddress.IPv4Network("100.64.0.0/10")


def _la_ip_tailscale_hop_le(ip: str) -> bool:
    """Kiểm tra một chuỗi IPv4 hợp lệ có thuộc dải Tailscale CGNAT (100.64.0.0/10) hay không."""
    try:
        addr = ipaddress.IPv4Address(str(ip or "").strip())
        return addr in _TAILSCALE_NET
    except ValueError:
        return False


def tao_ma_pin_ngau_nhien(do_dai: int = 6) -> str:
    """Sinh mã PIN ngẫu nhiên an toàn mật mã học (mặc định 6 chữ số)."""
    gioi_han = 10**do_dai
    so_ngau_nhien = secrets.randbelow(gioi_han)
    return f"{so_ngau_nhien:0{do_dai}d}"


def ky_thach_thuc_pin(nonce: str, pin: str) -> str:
    """
    Tạo chữ ký số phản hồi thách thức bằng PBKDF2-HMAC-SHA256 giãn khóa + HMAC-SHA256
    (làm chậm tấn công brute-force offline mã PIN 6 số lên 100.000 lần).
    """
    salt = b"evonet-swarm-pin-v2:" + nonce.encode("utf-8")
    stretched_key = hashlib.pbkdf2_hmac("sha256", str(pin).encode("utf-8"), salt, 100_000)
    return hmac.new(stretched_key, nonce.encode("utf-8"), hashlib.sha256).hexdigest()


class XacThucCumSwarm:
    """
    Bộ Quản Lý Xác Thực Zero-Trust Cho Cụm Swarm CPU:
    - Bắt tay Thách thức - Phản hồi (HMAC-SHA256 Challenge-Response).
    - Bảo vệ chống tấn công vét cạn (Brute-Force Rate Limiting).
    - Quản lý phiên suy luận và hàng đợi phê duyệt 1 chạm.
    """

    def __init__(
        self,
        ma_pin: Optional[str] = None,
        yeu_cau_phe_duyet: bool = False,
        so_lan_sai_toi_da: int = 5,
        thoi_gian_khoa_giay: float = 900.0,
        thoi_gian_song_session_giay: float = 3600.0,
    ):
        self.ma_pin = str(ma_pin) if ma_pin is not None else tao_ma_pin_ngau_nhien(6)
        self.yeu_cau_phe_duyet = yeu_cau_phe_duyet
        self.so_lan_sai_toi_da = so_lan_sai_toi_da
        self.thoi_gian_khoa_giay = thoi_gian_khoa_giay
        self.thoi_gian_song_session_giay = float(thoi_gian_song_session_giay)

        self._lock = threading.RLock()
        self._ip_bi_khoa: Dict[str, float] = {}
        self._lich_su_that_bai: Dict[str, List[float]] = {}
        self._phien_hoat_dong: Dict[str, Dict[str, Any]] = {}
        self._hang_doi_phe_duyet: Dict[str, Dict[str, Any]] = {}
        self._nonces_da_cap: Dict[str, float] = {}
        self.thoi_gian_song_nonce_giay: float = 120.0

    def kiem_tra_ip_bi_khoa(self, ip: str) -> bool:
        """Kiểm tra xem địa chỉ IP này có đang nằm trong danh sách đen tạm thời hay không."""
        with self._lock:
            bay_gio = time.time()
            het_han = self._ip_bi_khoa.get(ip)
            if het_han is not None:
                if bay_gio < het_han:
                    return True
                del self._ip_bi_khoa[ip]
                self._lich_su_that_bai.pop(ip, None)
            return False

    def ghi_nhan_that_bai(self, ip: str) -> bool:
        """
        Ghi nhận một lần xác thực thất bại từ IP.
        Trả về True nếu IP này đã bị khóa do vượt ngưỡng cho phép.
        """
        with self._lock:
            bay_gio = time.time()
            # Bound IP failure & lockout dictionaries to prevent unbounded memory DoS under IP spoofing
            if len(self._lich_su_that_bai) >= 4096:
                stale_ips = [k for k, vals in self._lich_su_that_bai.items() if not vals or (bay_gio - vals[-1]) > 60.0]
                for k in stale_ips[:1024]:
                    self._lich_su_that_bai.pop(k, None)
                if len(self._lich_su_that_bai) >= 4096:
                    for k in list(self._lich_su_that_bai.keys())[:512]:
                        self._lich_su_that_bai.pop(k, None)
            if len(self._ip_bi_khoa) >= 4096:
                expired_locks = [k for k, exp in self._ip_bi_khoa.items() if bay_gio >= exp]
                for k in expired_locks[:1024]:
                    self._ip_bi_khoa.pop(k, None)
            ds = self._lich_su_that_bai.setdefault(ip, [])
            ds = [t for t in ds if bay_gio - t <= 60.0]
            ds.append(bay_gio)
            self._lich_su_that_bai[ip] = ds

            if len(ds) >= self.so_lan_sai_toi_da:
                self._ip_bi_khoa[ip] = bay_gio + self.thoi_gian_khoa_giay
                return True
            return False

    def xoa_lich_su_that_bai(self, ip: str) -> None:
        """Xóa lịch sử thất bại của IP khi xác thực thành công."""
        with self._lock:
            self._lich_su_that_bai.pop(ip, None)
            self._ip_bi_khoa.pop(ip, None)

    def _don_dep_nonces_het_han(self, bay_gio: float) -> None:
        het_han = [
            n
            for n, ts in self._nonces_da_cap.items()
            if (bay_gio - ts) > self.thoi_gian_song_nonce_giay
        ]
        for n in het_han:
            self._nonces_da_cap.pop(n, None)

    def tao_thach_thuc(self) -> str:
        """Tạo một chuỗi Nonce dùng một lần kèm thời hạn sống chống tấn công phát lại (Replay Attack)."""
        with self._lock:
            bay_gio = time.time()
            self._don_dep_nonces_het_han(bay_gio)
            if len(self._nonces_da_cap) >= 4096:
                cu_nhat = sorted(self._nonces_da_cap.items(), key=lambda x: x[1])[:512]
                for n, _ in cu_nhat:
                    self._nonces_da_cap.pop(n, None)
            nonce = secrets.token_hex(16)
            self._nonces_da_cap[nonce] = bay_gio
            return nonce

    def ky_thach_thuc(self, nonce: str, pin: Optional[str] = None) -> str:
        """
        Tạo chữ ký số phản hồi thách thức bằng PBKDF2-HMAC-SHA256 giãn khóa + HMAC-SHA256
        (làm chậm tấn công brute-force offline mã PIN 6 số lên 100.000 lần).
        """
        pin_dung = pin if pin is not None else self.ma_pin
        return ky_thach_thuc_pin(nonce, pin_dung)

    def xac_minh_thach_thuc(self, nonce: str, chu_ky_nhan_duoc: str, pin: Optional[str] = None) -> bool:
        """
        Xác minh chữ ký thách thức dùng một lần từ máy đối tác qua hmac.compare_digest chống timing & replay attack.
        """
        with self._lock:
            bay_gio = time.time()
            self._don_dep_nonces_het_han(bay_gio)
            ts = self._nonces_da_cap.pop(nonce, None)
            if ts is None or (bay_gio - ts) > self.thoi_gian_song_nonce_giay:
                return False
            chu_ky_mong_doi = self.ky_thach_thuc(nonce, pin=pin)
            return hmac.compare_digest(chu_ky_mong_doi, chu_ky_nhan_duoc)

    def tao_session_token(self, nut_id: str, ip: str = "", ttl_giay: Optional[float] = None) -> str:
        """Cấp Session Token ủy quyền phiên suy luận kèm thời hạn sống (TTL) và địa chỉ IP gắn kết."""
        with self._lock:
            token = secrets.token_hex(24)
            bay_gio = time.time()
            ttl = float(ttl_giay) if ttl_giay is not None else self.thoi_gian_song_session_giay
            self._phien_hoat_dong[token] = {
                "nut_id": nut_id,
                "ip": ip,
                "tao_luc": bay_gio,
                "het_han_luc": bay_gio + max(0.0, ttl),
            }
            return token

    def xac_minh_session_token(self, token: str, ip: Optional[str] = None) -> bool:
        """Kiểm tra tính hợp lệ, hạn sử dụng (TTL) và khớp IP của token phiên suy luận."""
        with self._lock:
            info = self._phien_hoat_dong.get(token)
            if info is None:
                return False
            bay_gio = time.time()
            het_han = float(info.get("het_han_luc", float(info.get("tao_luc", 0.0)) + self.thoi_gian_song_session_giay))
            if bay_gio > het_han:
                self._phien_hoat_dong.pop(token, None)
                return False
            ip_dang_ky = str(info.get("ip", "") or "")
            if ip is not None and ip_dang_ky and ip != ip_dang_ky:
                return False
            return True

    def thu_hoi_session_token(self, token: str) -> None:
        """Thu hồi session token khi ngắt kết nối."""
        with self._lock:
            self._phien_hoat_dong.pop(token, None)

    def dang_ky_cho_duyet(
        self,
        nut_id: str,
        ip: str,
        thong_tin: Dict[str, Any],
        loop: Optional[asyncio.AbstractEventLoop] = None,
    ) -> asyncio.Future:
        """Đưa thiết bị mới vào hàng đợi phê duyệt 1 chạm của chủ máy."""
        vong_lap = loop or asyncio.get_event_loop()
        future: asyncio.Future = vong_lap.create_future()
        with self._lock:
            self._hang_doi_phe_duyet[nut_id] = {
                "nut_id": nut_id,
                "ip": ip,
                "thong_tin": thong_tin,
                "thoi_gian": time.time(),
                "future": future,
            }
        return future

    def phe_duyet_nut(self, nut_id: str, cho_phep: bool) -> bool:
        """Chủ máy phê duyệt (True) hoặc từ chối (False) yêu cầu gia nhập an toàn đa luồng."""
        with self._lock:
            muc = self._hang_doi_phe_duyet.pop(nut_id, None)
        if not muc:
            return False
        fut: asyncio.Future = muc["future"]
        if fut.done():
            return True
        loop = fut.get_loop()
        if loop.is_running():
            def _hoan_tat() -> None:
                if not fut.done():
                    fut.set_result(cho_phep)
            loop.call_soon_threadsafe(_hoan_tat)
        else:
            fut.set_result(cho_phep)
        return True

    def lay_danh_sach_cho_duyet(self) -> List[Dict[str, Any]]:
        """Lấy danh sách các thiết bị đang đợi phê duyệt trên giao diện Web."""
        with self._lock:
            return [
                {
                    "nut_id": k,
                    "ip": v["ip"],
                    "thong_tin": v["thong_tin"],
                    "thoi_gian": v["thoi_gian"],
                }
                for k, v in self._hang_doi_phe_duyet.items()
            ]
