import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

from flask import Flask


class FakeExportManager:
    def __init__(self):
        self.create_payloads = []
        self.tasks = {}
        self.download_paths = {}

    def create_task(self, export_format):
        self.create_payloads.append(export_format)
        task = {
            "task_id": "task-json-1",
            "status": "pending",
            "format": export_format,
            "created_at": "2026-04-10T12:00:00",
            "started_at": None,
            "completed_at": None,
            "download_ready": False,
            "download_filename": None,
            "table_count": 0,
            "row_count": 0,
            "error": None,
        }
        self.tasks[task["task_id"]] = task
        return task

    def get_task(self, task_id):
        return self.tasks.get(task_id)

    def get_download_path(self, task_id):
        return self.download_paths.get(task_id)


class ExportBlueprintTestCase(unittest.TestCase):
    def setUp(self):
        from ExportEngine import flask_interface as export_module

        self.export_module = export_module
        self.original_manager = export_module.export_manager
        self.fake_manager = FakeExportManager()
        export_module.export_manager = self.fake_manager

        app = Flask(__name__)
        app.register_blueprint(export_module.export_bp, url_prefix="/api/export")
        self.client = app.test_client()

    def tearDown(self):
        self.export_module.export_manager = self.original_manager

    def test_create_task_rejects_invalid_format(self):
        response = self.client.post("/api/export/tasks", json={"format": "csv"})
        self.assertEqual(response.status_code, 400)
        data = response.get_json()
        self.assertFalse(data["success"])

    def test_create_json_task_success(self):
        response = self.client.post("/api/export/tasks", json={"format": "json"})
        self.assertEqual(response.status_code, 202)

        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["task"]["task_id"], "task-json-1")
        self.assertEqual(self.fake_manager.create_payloads, ["json"])

    def test_get_task_status_returns_task_payload(self):
        self.fake_manager.tasks["task-1"] = {
            "task_id": "task-1",
            "status": "completed",
            "format": "json",
            "created_at": "2026-04-10T12:00:00",
            "started_at": "2026-04-10T12:00:01",
            "completed_at": "2026-04-10T12:00:02",
            "download_ready": True,
            "download_filename": "bettafish_export.json",
            "table_count": 2,
            "row_count": 3,
            "error": None,
        }

        response = self.client.get("/api/export/tasks/task-1")
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data["success"])
        self.assertEqual(data["task"]["download_filename"], "bettafish_export.json")

    def test_get_task_status_returns_404_for_unknown_task(self):
        response = self.client.get("/api/export/tasks/missing")
        self.assertEqual(response.status_code, 404)

    def test_download_rejects_incomplete_task(self):
        self.fake_manager.tasks["task-2"] = {
            "task_id": "task-2",
            "status": "running",
            "format": "json",
            "created_at": "2026-04-10T12:00:00",
            "started_at": "2026-04-10T12:00:01",
            "completed_at": None,
            "download_ready": False,
            "download_filename": None,
            "table_count": 0,
            "row_count": 0,
            "error": None,
        }

        response = self.client.get("/api/export/download/task-2")
        self.assertEqual(response.status_code, 409)

    def test_download_returns_file_when_task_completed(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            export_file = Path(tmpdir) / "bettafish_export.json"
            export_file.write_text('{"ok": true}', encoding="utf-8")

            self.fake_manager.tasks["task-3"] = {
                "task_id": "task-3",
                "status": "completed",
                "format": "json",
                "created_at": "2026-04-10T12:00:00",
                "started_at": "2026-04-10T12:00:01",
                "completed_at": "2026-04-10T12:00:02",
                "download_ready": True,
                "download_filename": "bettafish_export.json",
                "table_count": 1,
                "row_count": 1,
                "error": None,
            }
            self.fake_manager.download_paths["task-3"] = export_file

            response = self.client.get("/api/export/download/task-3")
            self.assertEqual(response.status_code, 200)
            self.assertIn("attachment; filename=bettafish_export.json", response.headers["Content-Disposition"])


class DataExporterTestCase(unittest.TestCase):
    def test_export_json_writes_snapshot_structure(self):
        from ExportEngine.service import DataExporter

        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = DataExporter(output_dir=Path(tmpdir))
            exporter._get_existing_whitelist_tables = lambda: ["daily_news", "daily_topics"]
            exporter._fetch_table_rows = lambda table_name: [{"id": 1, "table": table_name}]

            result = exporter.export_all("json")

            self.assertEqual(result["table_count"], 2)
            self.assertEqual(result["row_count"], 2)
            data = json.loads(Path(result["file_path"]).read_text(encoding="utf-8"))
            self.assertEqual(sorted(data["tables"].keys()), ["daily_news", "daily_topics"])
            self.assertEqual(data["export_meta"]["format"], "json")

    def test_export_txt_writes_zip_with_one_txt_per_table(self):
        from ExportEngine.service import DataExporter

        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = DataExporter(output_dir=Path(tmpdir))
            exporter._get_existing_whitelist_tables = lambda: ["daily_news", "daily_topics"]
            exporter._fetch_table_rows = lambda table_name: [{"id": 1, "title": f"{table_name}-title"}]

            result = exporter.export_all("txt")

            self.assertTrue(str(result["file_path"]).endswith(".zip"))
            with zipfile.ZipFile(result["file_path"], "r") as zip_file:
                names = sorted(zip_file.namelist())
                self.assertEqual(names, ["daily_news.txt", "daily_topics.txt"])
                txt_content = zip_file.read("daily_news.txt").decode("utf-8")
                self.assertIn("id: 1", txt_content)
                self.assertIn("title: daily_news-title", txt_content)

    def test_export_keeps_empty_tables(self):
        from ExportEngine.service import DataExporter

        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = DataExporter(output_dir=Path(tmpdir))
            exporter._get_existing_whitelist_tables = lambda: ["daily_news"]
            exporter._fetch_table_rows = lambda table_name: []

            result = exporter.export_all("json")

            data = json.loads(Path(result["file_path"]).read_text(encoding="utf-8"))
            self.assertEqual(data["tables"]["daily_news"], [])
            self.assertEqual(result["row_count"], 0)


if __name__ == "__main__":
    unittest.main()
