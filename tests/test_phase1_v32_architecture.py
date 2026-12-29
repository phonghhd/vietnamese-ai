"""Phase 1 — Wave 4 Regression Tests: v32 Core Slimming, Packaging Cleanup & Modular CLI Architecture."""

from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib  # type: ignore[no-redef]

import vietnamese_ai
from vietnamese_ai.utils.feature_status import (
    DANH_MUC_LOI_THOI_V32,
    bao_cao_don_dep_v32,
    kiem_tra_san_sang_production,
)
from vietnamese_ai.utils.versioning import QuanLyPhatHanhGoi

ROOT_DIR = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT_DIR / "vietnamese_ai"


def test_all_54_subpackages_classified_zero_unknown() -> None:
    """100% of subpackages under vietnamese_ai/ MUST be classified with ZERO 'unknown'."""
    subpackages = sorted(
        p.name for p in PKG_DIR.iterdir() if p.is_dir() and p.name != "__pycache__"
    )
    assert len(subpackages) == 54, f"Expected 54 subpackages, found {len(subpackages)}"

    unknowns = []
    valid_tiers = {"core_production", "optional_extension", "experimental_or_simulated"}
    for pkg in subpackages:
        status = kiem_tra_san_sang_production(f"vietnamese_ai.{pkg}")
        if status["tang"] == "unknown" or status["trang_thai"] == "unknown":
            unknowns.append((pkg, status))
        assert status["tang"] in valid_tiers, f"Invalid tier for {pkg}: {status}"

    assert unknowns == [], f"Found unclassified subpackages: {unknowns}"

    # Verify edge core vs simulated edge submodules are accurately distinguished
    assert kiem_tra_san_sang_production("vietnamese_ai.edge")["tang"] == "core_production"
    assert kiem_tra_san_sang_production("vietnamese_ai.edge.model_hub")["tang"] == "core_production"
    assert kiem_tra_san_sang_production("vietnamese_ai.edge.native_inference")["tang"] == "core_production"
    for sim_edge in (
        "vietnamese_ai.edge.p2p_network",
        "vietnamese_ai.edge.wasm_node",
        "vietnamese_ai.edge.webxr_node",
        "vietnamese_ai.edge.tee_zkp_node",
    ):
        st = kiem_tra_san_sang_production(sim_edge)
        assert st["tang"] == "experimental_or_simulated", f"{sim_edge} should be experimental_or_simulated: {st}"
        assert st["san_sang_production"] is False


def test_cli_monolith_decomposed_and_end_to_end_subcommands_work() -> None:
    """vietnamese_ai/cli/main.py < 500 LOC, all command modules < 550 LOC & CLI commands run cleanly."""
    main_path = PKG_DIR / "cli" / "main.py"
    main_loc = len(main_path.read_text(encoding="utf-8").splitlines())
    assert main_loc < 500, f"cli/main.py must be < 500 LOC, got {main_loc}"

    cmd_dir = PKG_DIR / "cli" / "commands"
    assert cmd_dir.is_dir()
    expected_modules = (
        "cmd_core",
        "cmd_rag",
        "cmd_edge",
        "cmd_vision",
        "cmd_security",
        "cmd_studio",
        "cmd_mcp",
    )
    for mod_name in expected_modules:
        mod_file = cmd_dir / f"{mod_name}.py"
        assert mod_file.is_file(), f"Missing modular CLI file: {mod_file}"
        mod_loc = len(mod_file.read_text(encoding="utf-8").splitlines())
        assert mod_loc < 550, f"{mod_name}.py must be < 550 LOC, got {mod_loc}"
        imported = importlib.import_module(f"vietnamese_ai.cli.commands.{mod_name}")
        assert imported is not None

    # Verify subprocess CLI invocations: --help, info, audit-v32 --json, release-check --json
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT_DIR)

    p_help = subprocess.run(
        [sys.executable, "-m", "vietnamese_ai.cli.main", "--help"],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Vietnamese AI Framework" in p_help.stdout
    for cmd_token in ("audit-v32", "release-check", "info", "rag", "pull", "benchmark-vision"):
        assert cmd_token in p_help.stdout

    p_info = subprocess.run(
        [sys.executable, "-m", "vietnamese_ai.cli.main", "info"],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert vietnamese_ai.__version__ in p_info.stdout

    p_v32 = subprocess.run(
        [sys.executable, "-m", "vietnamese_ai.cli.main", "audit-v32", "--json"],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    v32_data = json.loads(p_v32.stdout)
    assert v32_data["core_sach_khong_phu_thuoc_deprecated"] is True
    assert v32_data["so_tep_core_da_quet_ast"] >= 100
    assert isinstance(v32_data["lazy_exports_can_don_dep"], list)

    p_rel = subprocess.run(
        [sys.executable, "-m", "vietnamese_ai.cli.main", "release-check", "--json"],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    rel_data = json.loads(p_rel.stdout)
    assert rel_data["san_sang_phat_hanh"] is True


def test_zero_byte_identical_duplicate_root_plugins() -> None:
    """No byte-identical duplicate plugins/plugin_*.py files remain at repo root."""
    root_plugins = ROOT_DIR / "plugins"
    pkg_plugins = PKG_DIR / "plugins"
    assert (root_plugins / "README.md").is_file()
    assert not (root_plugins / "plugin_taichinh.py").exists()
    assert not (root_plugins / "plugin_yte.py").exists()

    for root_file in sorted(root_plugins.glob("plugin_*.py")):
        pkg_match = pkg_plugins / root_file.name
        if pkg_match.is_file():
            h_root = hashlib.sha256(root_file.read_bytes()).hexdigest()
            h_pkg = hashlib.sha256(pkg_match.read_bytes()).hexdigest()
            assert h_root != h_pkg, f"Byte-identical duplicate plugin still exists at root: {root_file}"

    # Verify root plugins package re-exports cleanly without broken relative imports
    from plugins import PluginTaiChinh as RootTC
    from plugins import PluginYTe as RootYT
    from vietnamese_ai.plugins.plugin_taichinh import PluginTaiChinh as PkgTC
    from vietnamese_ai.plugins.plugin_yte import PluginYTe as PkgYT

    assert RootTC is PkgTC
    assert RootYT is PkgYT


def test_packages_zero_file_ownership_collisions_and_labs_manifest() -> None:
    """All packages/vietnamese-ai-* are zero-collision meta-packages and vietnamese-ai-labs is valid TOML."""
    packages_dir = ROOT_DIR / "packages"
    meta_expected = {
        "vietnamese-ai-classic-ml": "classic-ml",
        "vietnamese-ai-edge": "edge",
        "vietnamese-ai-legal": "legal-rag",
        "vietnamese-ai-nlp": "nlp",
        "vietnamese-ai-zkml": "zkml",
    }

    root_pyproject = tomllib.loads((ROOT_DIR / "pyproject.toml").read_text(encoding="utf-8"))
    root_extras = set(root_pyproject["project"]["optional-dependencies"].keys())

    for pkg_name, extra in meta_expected.items():
        assert extra in root_extras, f"Missing extra '{extra}' in root pyproject.toml"
        toml_path = packages_dir / pkg_name / "pyproject.toml"
        assert toml_path.is_file()
        raw_txt = toml_path.read_text(encoding="utf-8")
        data = tomllib.loads(raw_txt)

        assert data["project"]["name"] == pkg_name
        assert data["project"]["version"] == vietnamese_ai.__version__
        deps = data["project"]["dependencies"]
        assert any(
            d.startswith(f"vietnamese-ai[{extra}]>=31.3.0,<32.0.0") for d in deps
        ), f"{pkg_name} must depend on vietnamese-ai[{extra}]>=31.3.0,<32.0.0, got {deps}"

        # ZERO overlapping vietnamese_ai.* package ownership!
        setuptools_cfg = data.get("tool", {}).get("setuptools", {})
        assert setuptools_cfg.get("packages") == [], f"{pkg_name} must declare packages = []"
        assert "find" not in str(setuptools_cfg), f"{pkg_name} must not use packages.find"
        assert 'where = ["../.."]' not in raw_txt
        assert "vietnamese_ai." not in raw_txt

    # Staging package vietnamese-ai-labs
    labs_toml = packages_dir / "vietnamese-ai-labs" / "pyproject.toml"
    labs_readme = packages_dir / "vietnamese-ai-labs" / "README.md"
    assert labs_toml.is_file()
    assert labs_readme.is_file()
    labs_data = tomllib.loads(labs_toml.read_text(encoding="utf-8"))
    assert labs_data["project"]["name"] == "vietnamese-ai-labs"
    assert labs_data["project"]["version"] == vietnamese_ai.__version__
    assert labs_data.get("tool", {}).get("setuptools", {}).get("packages") == []

    readme_txt = labs_readme.read_text(encoding="utf-8")
    for expected_mod in (
        "mobile",
        "federated",
        "salm",
        "distributed",
        "ssm",
        "evonet_os",
        "web3",
        "paged_attention",
        "deep_research",
    ):
        assert expected_mod in readme_txt, f"Missing migration doc for '{expected_mod}' in labs README"

    # SemVer check across entire monorepo stays synchronized
    semver = QuanLyPhatHanhGoi.kiem_tra_tuan_thu_semver(ROOT_DIR)
    assert semver["hop_le_semver"] is True
    assert semver["dong_bo_phien_ban"] is True
    assert "packages/vietnamese-ai-labs/pyproject.toml" in semver["cac_nguon"]


def test_setup_py_dynamic_version_no_hardcoded_literal() -> None:
    """setup.py MUST NOT hardcode '31.3.0' and MUST dynamically read version from pyproject.toml."""
    setup_path = ROOT_DIR / "setup.py"
    raw = setup_path.read_text(encoding="utf-8")
    assert "31.3.0" not in raw, "setup.py must not hardcode '31.3.0'"
    assert "pyproject.toml" in raw

    spec = importlib.util.spec_from_file_location("_vai_setup_dynamic", setup_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod._doc_phien_ban_tu_pyproject(ROOT_DIR / "pyproject.toml") == vietnamese_ai.__version__


def test_bao_cao_don_dep_v32_scans_all_production_dirs_and_valid_replacements() -> None:
    """bao_cao_don_dep_v32() scans all 16 production dirs, reports lazy exports & has 0 broken replacement paths."""
    report = bao_cao_don_dep_v32()
    expected_prod_dirs = {
        "agents",
        "api",
        "cli",
        "connectors",
        "core",
        "crypto",
        "edge",
        "legal",
        "nlp",
        "rag",
        "sandbox",
        "security",
        "serving",
        "ui",
        "utils",
        "vision",
    }
    assert expected_prod_dirs.issubset(set(report["thu_muc_core_da_quet"]))
    assert report["so_tep_core_da_quet_ast"] >= 100
    assert report["core_sach_khong_phu_thuoc_deprecated"] is True, report["vi_pham_import_trong_core"]
    assert report["so_lazy_exports_can_don_dep"] == len(report["lazy_exports_can_don_dep"])
    assert report["so_lazy_exports_can_don_dep"] > 0

    # Key labs-bound modules must appear in DANH_MUC_LOI_THOI_V32
    deprecated_mods = {item["module"] for item in DANH_MUC_LOI_THOI_V32}
    for req_mod in (
        "vietnamese_ai.federated",
        "vietnamese_ai.salm",
        "vietnamese_ai.distributed",
        "vietnamese_ai.ssm",
        "vietnamese_ai.mobile.deployment",
        "vietnamese_ai.serving.paged_attention",
        "vietnamese_ai.extensions.web3",
    ):
        assert req_mod in deprecated_mods, f"Missing {req_mod} in DANH_MUC_LOI_THOI_V32"

    # Every vietnamese_ai.* replacement path MUST resolve to a real file/package on disk
    for item in DANH_MUC_LOI_THOI_V32:
        for mod_ref in re.findall(r"vietnamese_ai(?:\.[a-zA-Z0-9_]+)+", item["thay_the"]):
            rel = mod_ref.replace(".", "/")
            exists = (ROOT_DIR / f"{rel}.py").is_file() or (ROOT_DIR / rel / "__init__.py").is_file()
            assert exists, f"Non-existent replacement path '{mod_ref}' for {item['module']}"

    # Verify SelfRefine/SelfConsistency promotion preserves exact class identity
    from vietnamese_ai.agents.refinement import SelfConsistency as CoreSC
    from vietnamese_ai.agents.refinement import SelfRefine as CoreSR
    from vietnamese_ai.salm import SelfConsistency as SalmSC
    from vietnamese_ai.salm import SelfRefine as SalmSR

    assert SalmSR is CoreSR
    assert SalmSC is CoreSC


def test_top_level_init_parity_and_fast_cold_start() -> None:
    """vietnamese_ai/__init__.py keeps _LAZY_IMPORTS == __all__ == __init__.pyi and fast cold start."""
    assert len(vietnamese_ai._LAZY_IMPORTS) == len(vietnamese_ai.__all__) == 349
    assert set(vietnamese_ai._LAZY_IMPORTS.keys()) == set(vietnamese_ai.__all__)
    pyi_txt = (PKG_DIR / "__init__.pyi").read_text(encoding="utf-8")
    for sym in vietnamese_ai.__all__:
        assert f"as {sym}" in pyi_txt or f"{sym}:" in pyi_txt

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT_DIR)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import time; t0=time.perf_counter(); import vietnamese_ai; print(f'{(time.perf_counter()-t0)*1000:.2f}')",
        ],
        cwd=str(ROOT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    elapsed_ms = float(proc.stdout.strip())
    assert elapsed_ms < 250.0, f"Cold start too slow: {elapsed_ms} ms"
