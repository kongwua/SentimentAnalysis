"""
数据库导出 Flask 接口。
"""

from __future__ import annotations

import threading
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Dict, Optional

from flask import Blueprint, jsonify, request, send_file
from loguru import logger

from .service import DataExporter

export_bp = Blueprint("export_engine", __name__)


@dataclass
class ExportTask:
    task_id: str
    format: str
    status: str = "pending"
    created_at: str = ""
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    download_ready: bool = False
    download_filename: Optional[str] = None
    table_count: int = 0
    row_count: int = 0
    error: Optional[str] = None
    file_path: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {
            "task_id": self.task_id,
            "status": self.status,
            "format": self.format,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
            "download_ready": self.download_ready,
            "download_filename": self.download_filename,
            "table_count": self.table_count,
            "row_count": self.row_count,
            "error": self.error,
        }


class ExportTaskManager:
    def __init__(self, exporter: DataExporter | None = None):
        self.exporter = exporter or DataExporter()
        self.tasks: Dict[str, ExportTask] = {}
        self.lock = threading.Lock()

    def create_task(self, export_format: str) -> Dict[str, object]:
        task_id = uuid.uuid4().hex[:12]
        task = ExportTask(
            task_id=task_id,
            format=export_format,
            created_at=datetime.now().isoformat(timespec="seconds"),
        )
        with self.lock:
            self.tasks[task_id] = task

        worker = threading.Thread(target=self._run_task, args=(task_id,), daemon=True)
        worker.start()
        return task.to_dict()

    def _run_task(self, task_id: str) -> None:
        task = self._get_task_obj(task_id)
        if task is None:
            return

        task.status = "running"
        task.started_at = datetime.now().isoformat(timespec="seconds")

        try:
            result = self.exporter.export_all(task.format)
            task.status = "completed"
            task.completed_at = datetime.now().isoformat(timespec="seconds")
            task.download_ready = True
            task.download_filename = result["file_name"]
            task.table_count = result["table_count"]
            task.row_count = result["row_count"]
            task.file_path = str(result["file_path"])
        except Exception as exc:
            logger.exception(f"数据库导出任务失败: {task_id}")
            task.status = "error"
            task.completed_at = datetime.now().isoformat(timespec="seconds")
            task.error = str(exc)
            task.download_ready = False
            task.file_path = None

    def get_task(self, task_id: str) -> Optional[Dict[str, object]]:
        task = self._get_task_obj(task_id)
        return task.to_dict() if task else None

    def get_download_path(self, task_id: str) -> Optional[Path]:
        task = self._get_task_obj(task_id)
        if task is None or not task.download_ready or not task.file_path:
            return None
        return Path(task.file_path)

    def _get_task_obj(self, task_id: str) -> Optional[ExportTask]:
        with self.lock:
            return self.tasks.get(task_id)


export_manager = ExportTaskManager()


@export_bp.route("/tasks", methods=["POST"])
def create_export_task():
    payload = request.get_json(silent=True) or {}
    export_format = str(payload.get("format", "")).strip().lower()

    if export_format not in {"json", "txt"}:
        return jsonify({"success": False, "message": "导出格式仅支持 json 或 txt"}), 400

    task = export_manager.create_task(export_format)
    return jsonify({"success": True, "task": task}), 202


@export_bp.route("/tasks/<task_id>", methods=["GET"])
def get_export_task(task_id: str):
    task = export_manager.get_task(task_id)
    if task is None:
        return jsonify({"success": False, "message": "导出任务不存在"}), 404
    return jsonify({"success": True, "task": task})


@export_bp.route("/download/<task_id>", methods=["GET"])
def download_export_file(task_id: str):
    task = export_manager.get_task(task_id)
    if task is None:
        return jsonify({"success": False, "message": "导出任务不存在"}), 404

    if not task["download_ready"]:
        return jsonify({"success": False, "message": "导出任务尚未完成"}), 409

    file_path = export_manager.get_download_path(task_id)
    if file_path is None or not file_path.exists():
        return jsonify({"success": False, "message": "导出文件不存在"}), 404

    return send_file(file_path, as_attachment=True, download_name=task["download_filename"])
