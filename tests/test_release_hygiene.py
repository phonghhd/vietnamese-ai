"""Kiểm tra vệ sinh release v30: version, export, packaging."""

from pathlib import Path

import vietnamese_ai


class TestVersionDongBo:
    def test_package_version(self):
        assert vietnamese_ai.__version__ in ("31.0.0", "31.0.2", "31.0.3", "31.0.4", "31.1.0", "31.2.0", "31.3.0")

    def test_pyproject_version(self):
        text = Path("pyproject.toml").read_text(encoding="utf-8")
        assert any(f'version = "{v}"' in text for v in ("31.0.0", "31.0.2", "31.0.3", "31.0.4", "31.1.0", "31.2.0", "31.3.0"))

    def test_setup_version(self):
        import importlib.util

        setup_path = Path("setup.py").resolve()
        text = setup_path.read_text(encoding="utf-8")
        assert "pyproject.toml" in text
        assert f'version="{vietnamese_ai.__version__}"' not in text
        spec = importlib.util.spec_from_file_location("_vai_setup_check", setup_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert mod._doc_phien_ban_tu_pyproject(Path("pyproject.toml").resolve()) == vietnamese_ai.__version__


class TestDieuPhoiCum:
    def test_import_dieu_phoi_cum(self):
        from vietnamese_ai import DieuPhoiCum
        from vietnamese_ai.orchestrator import NutChinh

        assert DieuPhoiCum is NutChinh

    def test_khoi_tao(self):
        from vietnamese_ai import DieuPhoiCum

        cum = DieuPhoiCum(port=18080)
        assert cum.port == 18080


class TestModuleExports:
    def test_core_exports(self):
        from vietnamese_ai.core import Engine, KiemDinhCheo, Pipeline, TimKiemThamSo

        assert Engine is not None
        assert Pipeline is not None
        assert KiemDinhCheo is not None
        assert TimKiemThamSo is not None

    def test_nlp_exports(self):
        from vietnamese_ai.nlp import PhanTichCamXuc, PhoBERTWrapper

        assert PhanTichCamXuc is not None
        assert PhoBERTWrapper is not None

    def test_serving_exports(self):
        from vietnamese_ai.serving import BlockManager, SpeculativeEngine

        assert SpeculativeEngine is not None
        assert BlockManager is not None

    def test_enterprise_exports(self):
        from vietnamese_ai.enterprise import NenTangDichVu

        assert NenTangDichVu is not None

    def test_extreme_package(self):
        from vietnamese_ai.extreme import EvoJITCompiler

        assert EvoJITCompiler is not None

    def test_agents_memgpt(self):
        from vietnamese_ai.agents import HethongNhoMemGPT

        assert HethongNhoMemGPT is not None


class TestPyprojectExtras:
    def test_extras_llm_api_rag(self):
        text = Path("pyproject.toml").read_text(encoding="utf-8")
        assert "llm =" in text or "llm=" in text
        assert "api =" in text or "api=" in text
        assert "rag =" in text or "rag=" in text
        assert "chromadb" in text
        assert "fastapi" in text
