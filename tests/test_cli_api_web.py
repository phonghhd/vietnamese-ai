"""Test suite cho CLI, API Server, Web UI."""

import csv
import io

import numpy as np

from vietnamese_ai.datalake.sample_data import DuLieuMau
from vietnamese_ai.models.classifier import PhanLoai


def _tao_csv_bytes(cot_du_lieu: dict) -> bytes:
    """Tạo nội dung CSV chuẩn bằng thư viện chuẩn Python (không yêu cầu pandas)."""
    headers = list(cot_du_lieu.keys())
    n_rows = len(cot_du_lieu[headers[0]])
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(headers)
    for i in range(n_rows):
        writer.writerow([cot_du_lieu[h][i] for h in headers])
    return buf.getvalue().encode("utf-8")

# ============================================================
# CLI Tests
# ============================================================


class TestCLI:
    def test_info(self):
        from vietnamese_ai.cli.main import cmd_info

        cmd_info()

    def test_parser(self):
        from vietnamese_ai.cli.main import _tao_parser

        parser = _tao_parser()
        args = parser.parse_args(["info"])
        assert args.command == "info"

    def test_parser_train(self):
        from vietnamese_ai.cli.main import _tao_parser

        parser = _tao_parser()
        args = parser.parse_args(["train", "--data", "test.csv", "--model", "logistic"])
        assert args.command == "train"
        assert args.data == "test.csv"
        assert args.model == "logistic"

    def test_parser_predict(self):
        from vietnamese_ai.cli.main import _tao_parser

        parser = _tao_parser()
        args = parser.parse_args(["predict", "--model", "m.pkl", "--input", "d.csv"])
        assert args.command == "predict"

    def test_parser_serve(self):
        from vietnamese_ai.cli.main import _tao_parser

        parser = _tao_parser()
        args = parser.parse_args(["serve", "--model", "m.pkl", "--port", "9090"])
        assert args.command == "serve"
        assert args.port == 9090

    def test_parser_evaluate(self):
        from vietnamese_ai.cli.main import _tao_parser

        parser = _tao_parser()
        args = parser.parse_args(["evaluate", "--model", "m.pkl", "--data", "test.csv"])
        assert args.command == "evaluate"

    def test_parser_web(self):
        from vietnamese_ai.cli.main import _tao_parser

        parser = _tao_parser()
        args = parser.parse_args(["web", "--port", "3000"])
        assert args.command == "web"
        assert args.port == 3000

    def test_parser_no_command(self):
        from vietnamese_ai.cli.main import _tao_parser

        parser = _tao_parser()
        args = parser.parse_args([])
        assert args.command is None

    def test_cmd_train(self, tmp_path):
        from vietnamese_ai.cli.main import cmd_train

        X, y = DuLieuMau.phan_loai_don_gian(so_mau=50, so_dac_trung=3)
        csv_path = tmp_path / "data.csv"
        cols = {f"f{i}": X[:, i].tolist() for i in range(X.shape[1])}
        cols["label"] = y.tolist()
        csv_path.write_bytes(_tao_csv_bytes(cols))

        class Args:
            data = str(csv_path)
            model = "logistic"
            output = str(tmp_path / "model.pkl")
            test_size = 0.2
            target = None

        cmd_train(Args())
        assert (tmp_path / "model.pkl").exists()

    def test_doc_du_lieu_csv(self, tmp_path):
        from vietnamese_ai.cli.main import _doc_du_lieu_csv

        csv_path = tmp_path / "test.csv"
        csv_path.write_bytes(_tao_csv_bytes({"f1": [1, 2, 3], "f2": [4, 5, 6], "label": [0, 1, 0]}))

        X, y = _doc_du_lieu_csv(str(csv_path))
        assert X.shape == (3, 2)
        assert len(y) == 3

    def test_luu_ket_qua_csv(self, tmp_path):
        from vietnamese_ai.cli.main import _luu_ket_qua_csv

        out_path = tmp_path / "results.csv"
        _luu_ket_qua_csv(str(out_path), np.array([0, 1, 0, 1]))
        rows = [r for r in csv.reader(out_path.read_text(encoding="utf-8").splitlines()) if r]
        assert rows[0] == ["du_doan"]
        assert len(rows[1:]) == 4


# ============================================================
# API Server Tests
# ============================================================


class TestAPIServer:
    def test_khoi_tao(self):
        from vietnamese_ai.api.server import ServerDonGian

        X, y = DuLieuMau.phan_loai_don_gian(so_mau=50, so_dac_trung=3)
        pl = PhanLoai(thuat_toan="logistic")
        pl.huan_luyen(X, y)

        server = ServerDonGian(mo_hinh=pl, ten="TestServer")
        assert server.ten == "TestServer"
        assert server.mo_hinh is not None

    def test_request_handler_methods(self):
        from vietnamese_ai.api.server import _RequestHandler

        assert hasattr(_RequestHandler, "do_GET")
        assert hasattr(_RequestHandler, "do_POST")
        assert hasattr(_RequestHandler, "_xu_ly_du_doan")
        assert hasattr(_RequestHandler, "_tra_loi")

    def test_handler_class_attributes(self):
        from vietnamese_ai.api.server import _RequestHandler

        assert _RequestHandler.mo_hinh is None

    def test_server_sets_model(self):
        from vietnamese_ai.api.server import ServerDonGian, _RequestHandler

        X, y = DuLieuMau.phan_loai_don_gian(so_mau=50, so_dac_trung=3)
        pl = PhanLoai(thuat_toan="logistic")
        pl.huan_luyen(X, y)

        server = ServerDonGian(mo_hinh=pl)
        _RequestHandler.mo_hinh = server.mo_hinh
        assert _RequestHandler.mo_hinh is not None
        _RequestHandler.mo_hinh = None


# ============================================================
# Web UI Tests
# ============================================================


class TestWebUI:
    def test_khoi_tao(self):
        from vietnamese_ai.ui.web_app import UngDungWeb

        app = UngDungWeb(port=5000)
        assert app.port == 5000
        assert app._model is None

    def test_html_template(self):
        from vietnamese_ai.ui.web_app import UngDungWeb

        assert "Vietnamese AI" in UngDungWeb.HTML_TEMPLATE
        assert "uploadForm" in UngDungWeb.HTML_TEMPLATE

    def test_xu_ly_upload(self, tmp_path):
        from vietnamese_ai.ui.web_app import UngDungWeb

        app = UngDungWeb()
        csv_bytes = _tao_csv_bytes({"f1": [1, 2, 3], "f2": [4, 5, 6], "label": [0, 1, 0]})

        ket_qua = app._xu_ly_upload({"target": ""}, csv_bytes)
        assert ket_qua["status"] == "success"
        assert ket_qua["so_mau"] == 3
        assert ket_qua["so_dac_trung"] == 2

    def test_xu_ly_upload_voi_target(self):
        from vietnamese_ai.ui.web_app import UngDungWeb

        app = UngDungWeb()
        csv_bytes = _tao_csv_bytes({"f1": [1, 2], "f2": [3, 4], "y": [0, 1]})

        ket_qua = app._xu_ly_upload({"target": "y"}, csv_bytes)
        assert ket_qua["status"] == "success"
        assert ket_qua["cot_nhan"] == "y"

    def test_xu_ly_train_chua_upload(self):
        from vietnamese_ai.ui.web_app import UngDungWeb

        app = UngDungWeb()
        ket_qua = app._xu_ly_train({})
        assert ket_qua["status"] == "error"
        assert "Chưa upload" in ket_qua["message"]

    def test_xu_ly_train(self):
        from vietnamese_ai.ui.web_app import UngDungWeb

        app = UngDungWeb()
        rng = np.random.RandomState(42)
        csv_bytes = _tao_csv_bytes(
            {
                "f1": rng.randn(50).tolist(),
                "f2": rng.randn(50).tolist(),
                "label": rng.randint(0, 2, 50).tolist(),
            }
        )
        app._xu_ly_upload({}, csv_bytes)

        ket_qua = app._xu_ly_train({"algorithm": "logistic", "test_size": 0.2})
        assert ket_qua["status"] == "success"
        assert "diem" in ket_qua

    def test_xu_ly_predict_chua_train(self):
        from vietnamese_ai.ui.web_app import UngDungWeb

        app = UngDungWeb()
        ket_qua = app._xu_ly_predict({"data": [[1, 2, 3]]})
        assert ket_qua["status"] == "error"

    def test_xu_ly_predict(self):
        from vietnamese_ai.ui.web_app import UngDungWeb

        app = UngDungWeb()
        rng = np.random.RandomState(42)
        csv_bytes = _tao_csv_bytes(
            {
                "f1": rng.randn(50).tolist(),
                "f2": rng.randn(50).tolist(),
                "f3": rng.randn(50).tolist(),
                "label": rng.randint(0, 2, 50).tolist(),
            }
        )
        app._xu_ly_upload({}, csv_bytes)
        app._xu_ly_train({"algorithm": "logistic"})

        ket_qua = app._xu_ly_predict({"data": [[1.0, 2.0, 3.0]]})
        assert ket_qua["status"] == "success"
        assert len(ket_qua["du_doan"]) == 1

    def test_end_to_end_web(self):
        from vietnamese_ai.ui.web_app import UngDungWeb

        app = UngDungWeb()
        rng = np.random.RandomState(42)
        csv_bytes = _tao_csv_bytes(
            {
                "x1": rng.randn(40).tolist(),
                "x2": rng.randn(40).tolist(),
                "y": rng.randint(0, 2, 40).tolist(),
            }
        )

        upload = app._xu_ly_upload({"target": "y"}, csv_bytes)
        assert upload["status"] == "success"

        train = app._xu_ly_train({"algorithm": "logistic", "test_size": 0.2})
        assert train["status"] == "success"

        predict = app._xu_ly_predict({"data": [[0.5, -0.5]]})
        assert predict["status"] == "success"
