"""CLI chính cho Vietnamese AI Framework — Bộ điều phối gọn nhẹ theo kiến trúc module lệnh."""

from __future__ import annotations

import argparse

from vietnamese_ai.cli.commands import (
    _doc_du_lieu_csv,
    _doc_ma_tran_csv,
    _luu_ket_qua_csv,
    _tai_mo_hinh_an_toan,
    cmd_agent,
    cmd_audit_v32,
    cmd_benchmark,
    cmd_benchmark_vision,
    cmd_chat,
    cmd_connector,
    cmd_contract_review,
    cmd_demo,
    cmd_doctor,
    cmd_eval_gate,
    cmd_evaluate,
    cmd_export,
    cmd_export_dpo,
    cmd_finetune,
    cmd_info,
    cmd_install,
    cmd_legal_ask,
    cmd_legal_graph,
    cmd_legal_ingest,
    cmd_mcp_config,
    cmd_mcp_server,
    cmd_pack,
    cmd_plugin,
    cmd_predict,
    cmd_pull,
    cmd_pull_kb,
    cmd_rag,
    cmd_release_check,
    cmd_run,
    cmd_scan,
    cmd_serve,
    cmd_setup,
    cmd_solution,
    cmd_status_map,
    cmd_studio,
    cmd_swarm,
    cmd_tokenize,
    cmd_train,
    cmd_train_cloud,
    cmd_verify,
    cmd_voice,
    cmd_web,
    register_core_parsers,
    register_edge_parsers,
    register_mcp_parsers,
    register_rag_parsers,
    register_security_parsers,
    register_studio_parsers,
    register_vision_parsers,
)


def _tao_parser() -> argparse.ArgumentParser:
    """Tạo argument parser tổng hợp cho toàn bộ lệnh `vai`."""
    parser = argparse.ArgumentParser(
        prog="vai",
        description="Vietnamese AI Framework - Command Line Interface",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ví dụ sử dụng:
  vai doctor
  vai install ml --dry-run
  vai train --data data.csv --model logistic --output model.pkl
  vai predict --model model.pkl --input new_data.csv --output results.csv
  vai chat --model vgpt2 --prompt "Trí tuệ nhân tạo là gì?"
  vai benchmark
  vai serve --model model.pkl --port 8080
  vai info
        """,
    )
    subparsers = parser.add_subparsers(dest="command", help="Lệnh cần thực hiện")
    register_core_parsers(subparsers)
    register_rag_parsers(subparsers)
    register_edge_parsers(subparsers)
    register_vision_parsers(subparsers)
    register_security_parsers(subparsers)
    register_studio_parsers(subparsers)
    register_mcp_parsers(subparsers)
    return parser


tao_parser = _tao_parser


def main() -> None:
    """Entry point chính cho CLI `vai`."""
    parser = _tao_parser()
    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        return

    bang_lenh = {
        "info": lambda: cmd_info(),
        "doctor": lambda: cmd_doctor(),
        "install": lambda: cmd_install(args),
        "setup": lambda: cmd_setup(args),
        "train": lambda: cmd_train(args),
        "predict": lambda: cmd_predict(args),
        "serve": lambda: cmd_serve(args),
        "evaluate": lambda: cmd_evaluate(args),
        "web": lambda: cmd_web(args),
        "finetune": lambda: cmd_finetune(args),
        "train-cloud": lambda: cmd_train_cloud(args),
        "rag": lambda: cmd_rag(args),
        "chat": lambda: cmd_chat(args),
        "benchmark": lambda: cmd_benchmark(args),
        "tokenize": lambda: cmd_tokenize(args),
        "scan": lambda: cmd_scan(args),
        "export": lambda: cmd_export(args),
        "studio": lambda: cmd_studio(args),
        "solution": lambda: cmd_solution(args),
        "agent": lambda: cmd_agent(args),
        "pull": lambda: cmd_pull(args),
        "pull-kb": lambda: cmd_pull_kb(args),
        "run": lambda: cmd_run(args),
        "pack": lambda: cmd_pack(args),
        "swarm": lambda: cmd_swarm(args),
        "voice": lambda: cmd_voice(args),
        "verify": lambda: cmd_verify(args),
        "plugin": lambda: cmd_plugin(args),
        "demo": lambda: cmd_demo(args),
        "release-check": lambda: cmd_release_check(args),
        "legal-graph": lambda: cmd_legal_graph(args),
        "legal-ingest": lambda: cmd_legal_ingest(args),
        "legal-ask": lambda: cmd_legal_ask(args),
        "contract-review": lambda: cmd_contract_review(args),
        "mcp-config": lambda: cmd_mcp_config(args),
        "mcp-server": lambda: cmd_mcp_server(args),
        "connector": lambda: cmd_connector(args),
        "export-dpo": lambda: cmd_export_dpo(args),
        "eval-gate": lambda: cmd_eval_gate(args),
        "status-map": lambda: cmd_status_map(args),
        "benchmark-vision": lambda: cmd_benchmark_vision(args),
        "audit-v32": lambda: cmd_audit_v32(args),
    }
    ham = bang_lenh.get(args.command)
    if ham is not None:
        ham()
    else:
        parser.print_help()


__all__ = [
    "_tao_parser",
    "tao_parser",
    "main",
    "_doc_du_lieu_csv",
    "_doc_ma_tran_csv",
    "_luu_ket_qua_csv",
    "_tai_mo_hinh_an_toan",
    "cmd_agent",
    "cmd_audit_v32",
    "cmd_benchmark",
    "cmd_benchmark_vision",
    "cmd_chat",
    "cmd_connector",
    "cmd_contract_review",
    "cmd_demo",
    "cmd_doctor",
    "cmd_eval_gate",
    "cmd_evaluate",
    "cmd_export",
    "cmd_export_dpo",
    "cmd_finetune",
    "cmd_info",
    "cmd_install",
    "cmd_legal_ask",
    "cmd_legal_graph",
    "cmd_legal_ingest",
    "cmd_mcp_config",
    "cmd_mcp_server",
    "cmd_pack",
    "cmd_plugin",
    "cmd_predict",
    "cmd_pull",
    "cmd_pull_kb",
    "cmd_rag",
    "cmd_release_check",
    "cmd_run",
    "cmd_scan",
    "cmd_serve",
    "cmd_setup",
    "cmd_solution",
    "cmd_status_map",
    "cmd_studio",
    "cmd_swarm",
    "cmd_tokenize",
    "cmd_train",
    "cmd_train_cloud",
    "cmd_verify",
    "cmd_voice",
    "cmd_web",
]


if __name__ == "__main__":
    main()
