"""Vòng lặp Suy luận Tinh chỉnh & Biểu quyết Đa số cho Tác tử (`vietnamese_ai.agents.refinement`).

Bao gồm hai chiến lược suy luận thuần Python ở thời điểm thực thi (inference-time):
- `SelfRefine`: Sinh -> Đánh giá -> Phản hồi -> Tinh chỉnh lặp lại.
- `SelfConsistency`: Lấy mẫu nhiều chuỗi suy luận và biểu quyết đa số.
"""

from __future__ import annotations

import time
from collections import Counter
from typing import Any, Callable, Dict, List, Optional

import numpy as np

from vietnamese_ai.utils.logger import Logger


class SelfRefine:
    """
    Self-Refinement: model tự đánh giá và cải thiện output qua nhiều vòng.

    Flow: Generate -> Evaluate -> Feedback -> Refine -> Repeat

    Dựa trên paper "Self-Refine: Iterative Refinement with Self-Feedback" (2023).
    """

    def __init__(
        self,
        ham_sinh: Callable[[str], str],
        ham_danh_gia: Optional[Callable[[str, str], Dict[str, Any]]] = None,
        ham_feedback: Optional[Callable[[str], str]] = None,
        ham_refine: Optional[Callable[[str], str]] = None,
        so_vong_toi_da: int = 3,
        nguong_chat_luong: float = 0.8,
        giam_diem_dung: float = 0.01,
    ):
        self.ham_sinh = ham_sinh
        self.ham_danh_gia = ham_danh_gia
        self.ham_feedback: Callable[[str], str] = ham_feedback or ham_sinh
        self.ham_refine: Callable[[str], str] = ham_refine or ham_sinh
        self.so_vong_toi_da = so_vong_toi_da
        self.nguong_chat_luong = nguong_chat_luong
        self.giam_diem_dung = giam_diem_dung
        self.logger = Logger("SelfRefine")
        self._lich_su: List[Dict[str, Any]] = []

    def chay(
        self,
        prompt: str,
        nhiet_do: float = 0.7,
        output_ban_dau: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Chạy self-refinement loop."""
        bat_dau = time.time()
        lich_su_vong = []

        if output_ban_dau is not None:
            output_hien_tai = str(output_ban_dau)
        else:
            output_hien_tai = self._sinh_ban_dau(prompt)
        diem_hien_tai = 0.0

        for vong in range(self.so_vong_toi_da):
            danh_gia = self._danh_gia(prompt, output_hien_tai)
            diem_moi = danh_gia.get("diem", 0.0)

            lich_su_vong.append(
                {
                    "vong": vong,
                    "output": output_hien_tai,
                    "diem": diem_moi,
                    "danh_gia": danh_gia,
                }
            )

            if diem_moi >= self.nguong_chat_luong:
                self.logger.info(
                    f"Vòng {vong}: đạt ngưỡng {diem_moi:.3f} >= {self.nguong_chat_luong}"
                )
                break

            if vong > 0 and abs(diem_moi - diem_hien_tai) < self.giam_diem_dung:
                self.logger.info(
                    f"Vòng {vong}: điểm không cải thiện ({diem_moi:.3f} ≈ {diem_hien_tai:.3f})"
                )
                break

            diem_hien_tai = diem_moi
            feedback = self._tao_feedback(prompt, output_hien_tai, danh_gia)
            output_moi = self._refine(prompt, output_hien_tai, feedback)

            if output_moi == output_hien_tai:
                self.logger.info(f"Vòng {vong}: output không thay đổi, dừng")
                break

            output_hien_tai = output_moi

        thoi_gian = time.time() - bat_dau
        ket_qua = {
            "output_cuoi": output_hien_tai,
            "lich_su_vong": lich_su_vong,
            "diem_cuoi": lich_su_vong[-1]["diem"] if lich_su_vong else 0.0,
            "so_vong": len(lich_su_vong),
            "tong_thoi_gian": round(thoi_gian, 3),
            "dat_nguong": lich_su_vong[-1]["diem"] >= self.nguong_chat_luong
            if lich_su_vong
            else False,
        }
        self._lich_su.append(ket_qua)
        return ket_qua

    def chay_nhieu(
        self,
        prompts: List[str],
        nhiet_do: float = 0.7,
    ) -> List[Dict[str, Any]]:
        """Chạy self-refinement cho nhiều prompts."""
        return [self.chay(p, nhiet_do) for p in prompts]

    def _sinh_ban_dau(self, prompt: str) -> str:
        """Sinh output ban đầu."""
        return self.ham_sinh(prompt)

    def _danh_gia(self, prompt: str, output: str) -> Dict[str, Any]:
        """Đánh giá output."""
        if self.ham_danh_gia:
            return self.ham_danh_gia(prompt, output)

        diem = 0.5
        so_tu = len(output.split())
        if 20 <= so_tu <= 500:
            diem += 0.1
        elif so_tu < 10:
            diem -= 0.2

        if "\n" in output:
            diem += 0.1

        cac_tu = output.split()
        if len(set(cac_tu)) / max(len(cac_tu), 1) > 0.5:
            diem += 0.1

        prompt_words = set(prompt.lower().split())
        output_words = set(output.lower().split())
        overlap = len(prompt_words & output_words) / max(len(prompt_words), 1)
        diem += overlap * 0.2

        return {"diem": min(diem, 1.0), "chi_tiet": {"so_tu": so_tu}}

    def _tao_feedback(
        self,
        prompt: str,
        output: str,
        danh_gia: Dict[str, Any],
    ) -> str:
        """Tạo feedback để cải thiện."""
        diem = danh_gia.get("diem", 0.0)
        chi_tiet = danh_gia.get("chi_tiet", {})

        feedback_parts = []
        if diem < 0.3:
            feedback_parts.append("Output chưa đủ chất lượng, cần cải thiện đáng kể.")
        elif diem < 0.6:
            feedback_parts.append("Output ở mức trung bình, cần cải thiện.")
        else:
            feedback_parts.append("Output khá tốt, cần tinh chỉnh thêm.")

        so_tu = chi_tiet.get("so_tu", 0)
        if so_tu < 20:
            feedback_parts.append("Output quá ngắn, cần mở rộng thêm.")
        elif so_tu > 500:
            feedback_parts.append("Output quá dài, cần ngắn gọn hơn.")

        feedback_parts.append(f"Yêu cầu gốc: {prompt}")
        feedback_parts.append(f"Điểm hiện tại: {diem:.2f}/1.0")
        return " ".join(feedback_parts)

    def _refine(
        self,
        prompt: str,
        output_cu: str,
        feedback: str,
    ) -> str:
        """Refine output dựa trên feedback."""
        refine_prompt = (
            f"Yêu cầu: {prompt}\n\n"
            f"Output hiện tại:\n{output_cu}\n\n"
            f"Feedback: {feedback}\n\n"
            f"Hãy cải thiện output dựa trên feedback. "
            f"Trả về output đã cải thiện:"
        )
        return self.ham_refine(refine_prompt)

    def lay_lich_su(self) -> List[Dict[str, Any]]:
        """Lấy lịch sử refinement."""
        return self._lich_su.copy()

    def thong_ke(self) -> Dict[str, Any]:
        if not self._lich_su:
            return {"so_lan_chay": 0}

        so_vong_tb = sum(r["so_vong"] for r in self._lich_su) / len(self._lich_su)
        diem_tb = sum(r["diem_cuoi"] for r in self._lich_su) / len(self._lich_su)
        ty_le_dat = sum(1 for r in self._lich_su if r["dat_nguong"]) / len(self._lich_su)

        return {
            "so_lan_chay": len(self._lich_su),
            "so_vong_tb": round(so_vong_tb, 2),
            "diem_tb": round(diem_tb, 3),
            "ty_le_dat_nguong": round(ty_le_dat, 3),
            "so_vong_toi_da": self.so_vong_toi_da,
            "nguong_chat_luong": self.nguong_chat_luong,
        }

    def __repr__(self) -> str:
        return f"SelfRefine(so_vong_toi_da={self.so_vong_toi_da}, nguong={self.nguong_chat_luong})"


class SelfConsistency:
    """
    Self-Consistency: tạo nhiều reasoning paths rồi majority vote.

    Dựa trên paper "Self-Consistency Improves Chain of Thought Reasoning" (2022).
    """

    def __init__(
        self,
        ham_sinh: Callable[[str], str],
        so_luong: int = 5,
        ham_trich_xuat: Optional[Callable[[str], str]] = None,
        ham_danh_gia: Optional[Callable[[str, str, str], float]] = None,
    ):
        self.ham_sinh = ham_sinh
        self.so_luong = so_luong
        self.ham_trich_xuat = ham_trich_xuat
        self.ham_danh_gia = ham_danh_gia
        self.logger = Logger("SelfConsistency")
        self._lich_su: List[Dict[str, Any]] = []

    def chay(
        self,
        prompt: str,
        che_do: str = "truc_tiep",
        nhiet_do: float = 0.7,
    ) -> Dict[str, Any]:
        """Chạy self-consistency."""
        bat_dau = time.time()
        cac_paths: List[Dict[str, Any]] = []

        for i in range(self.so_luong):
            if che_do == "cot":
                full_prompt = f"Câu hỏi: {prompt}\n\nHãy suy nghĩ từng bước rồi trả lời:\nBước 1:"
            else:
                full_prompt = prompt

            try:
                output = self.ham_sinh(full_prompt)
            except Exception as e:
                self.logger.warning(f"Path {i} lỗi: {e}")
                continue

            dap_an = self._trich_xuat_dap_an(output)
            cac_paths.append(
                {
                    "stt": i,
                    "output_day_du": output,
                    "dap_an": dap_an,
                }
            )

        if not cac_paths:
            return {
                "dap_an": None,
                "so_luong_paths": 0,
                "ty_le_dong_nhat": 0.0,
                "cac_paths": [],
                "diem": 0.0,
            }

        dap_an_list = [p["dap_an"] for p in cac_paths if p["dap_an"]]
        dem = Counter(dap_an_list)

        if dem:
            dap_an_tot_nhat, so_lan_chon = dem.most_common(1)[0]
            ty_le_dong_nhat = so_lan_chon / len(dap_an_list)
        else:
            dap_an_tot_nhat = cac_paths[0]["dap_an"]
            ty_le_dong_nhat = 1.0 / len(cac_paths)

        output_tot_nhat = ""
        for p in cac_paths:
            if p["dap_an"] == dap_an_tot_nhat:
                output_tot_nhat = p["output_day_du"]
                break
        if not output_tot_nhat and cac_paths:
            output_tot_nhat = cac_paths[0]["output_day_du"]

        diem = ty_le_dong_nhat
        if self.ham_danh_gia and dap_an_tot_nhat:
            scores = []
            for p in cac_paths:
                try:
                    s = self.ham_danh_gia(prompt, p["output_day_du"], dap_an_tot_nhat)
                    scores.append(s)
                except Exception:
                    pass
            if scores:
                diem = (ty_le_dong_nhat + float(np.mean(scores))) / 2.0

        thoi_gian = time.time() - bat_dau
        ket_qua = {
            "dap_an": dap_an_tot_nhat,
            "output_tot_nhat": output_tot_nhat,
            "so_luong_paths": len(cac_paths),
            "ty_le_dong_nhat": round(ty_le_dong_nhat, 3),
            "cac_paths": cac_paths,
            "phan_phoi": dict(dem.most_common()),
            "diem": round(diem, 3),
            "thoi_gian": round(thoi_gian, 3),
            "che_do": che_do,
        }
        self._lich_su.append(ket_qua)
        return ket_qua

    def chay_nhieu(
        self,
        prompts: List[str],
        che_do: str = "truc_tiep",
    ) -> List[Dict[str, Any]]:
        """Chạy self-consistency cho nhiều câu hỏi."""
        return [self.chay(p, che_do) for p in prompts]

    def _trich_xuat_dap_an(self, output: str) -> str:
        """Trích xuất câu trả lời cuối cùng từ output."""
        if self.ham_trich_xuat:
            return self.ham_trich_xuat(output)

        lines = output.strip().split("\n")
        for line in reversed(lines):
            line = line.strip()
            if line:
                for prefix in ["trả lời:", "answer:", "kết quả:", "đáp án:"]:
                    if line.lower().startswith(prefix):
                        return line[len(prefix) :].strip()
                return line

        return output.strip()

    def lay_lich_su(self) -> List[Dict[str, Any]]:
        """Lấy lịch sử."""
        return self._lich_su.copy()

    def thong_ke(self) -> Dict[str, Any]:
        if not self._lich_su:
            return {"so_lan_chay": 0}

        dong_nhat_tb = sum(r["ty_le_dong_nhat"] for r in self._lich_su) / len(self._lich_su)
        diem_tb = sum(r["diem"] for r in self._lich_su) / len(self._lich_su)

        return {
            "so_lan_chay": len(self._lich_su),
            "dong_nhat_tb": round(dong_nhat_tb, 3),
            "diem_tb": round(diem_tb, 3),
            "so_luong_paths": self.so_luong,
        }

    def __repr__(self) -> str:
        return f"SelfConsistency(so_luong={self.so_luong})"


__all__ = ["SelfRefine", "SelfConsistency"]
