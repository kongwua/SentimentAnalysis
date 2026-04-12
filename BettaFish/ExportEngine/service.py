"""
数据库全量导出服务。

负责：
1. 读取当前 BettaFish 配置的数据库；
2. 仅导出预置白名单中的业务表；
3. 生成 JSON 快照或 TXT 压缩包。
"""

from __future__ import annotations

import json
import zipfile
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import quote_plus

from loguru import logger
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from config import settings

EXPORT_TABLE_WHITELIST = [
    "daily_news",
    "daily_topics",
    "crawling_tasks",
    "topic_news_relation",
    "bilibili_video",
    "bilibili_video_comment",
    "douyin_aweme",
    "douyin_aweme_comment",
    "kuaishou_video",
    "kuaishou_video_comment",
    "weibo_note",
    "weibo_note_comment",
    "xhs_note",
    "xhs_note_comment",
    "tieba_note",
    "tieba_comment",
    "zhihu_content",
    "zhihu_comment",
    "weibo_creator",
    "xhs_creator",
    "tieba_creator",
    "zhihu_creator",
    "dy_creator",
    "bilibili_up_info",
]


class DataExporter:
    """负责导出数据库白名单表。"""

    def __init__(self, output_dir: Path | None = None):
        project_root = Path(__file__).resolve().parents[1]
        self.output_dir = (output_dir or (project_root / "runtime_exports")).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._engine: Engine | None = None

    def export_all(self, export_format: str) -> Dict[str, Any]:
        if export_format not in {"json", "txt"}:
            raise ValueError("导出格式仅支持 json 或 txt")

        export_started_at = datetime.now()
        existing_tables = self._get_existing_whitelist_tables()
        export_tables: Dict[str, List[Dict[str, Any]]] = {}
        table_summaries: List[Dict[str, Any]] = []
        total_rows = 0

        logger.info(f"开始执行数据库导出，格式: {export_format}，表数: {len(existing_tables)}")

        for table_name in existing_tables:
            rows = self._fetch_table_rows(table_name)
            export_tables[table_name] = rows
            row_count = len(rows)
            total_rows += row_count
            table_summaries.append({"table_name": table_name, "row_count": row_count})

        export_meta = {
            "format": export_format,
            "created_at": export_started_at.isoformat(timespec="seconds"),
            "database": settings.DB_NAME,
            "table_count": len(existing_tables),
            "row_count": total_rows,
            "tables": table_summaries,
        }

        if export_format == "json":
            file_path = self._write_json_snapshot(export_meta, export_tables, export_started_at)
        else:
            file_path = self._write_txt_bundle(export_meta, export_tables, export_started_at)

        return {
            "file_path": file_path,
            "file_name": file_path.name,
            "table_count": len(existing_tables),
            "row_count": total_rows,
            "tables": table_summaries,
        }

    def _get_existing_whitelist_tables(self) -> List[str]:
        inspector = inspect(self._get_engine())
        existing_table_names = set(inspector.get_table_names())
        return [table_name for table_name in EXPORT_TABLE_WHITELIST if table_name in existing_table_names]

    def _fetch_table_rows(self, table_name: str) -> List[Dict[str, Any]]:
        query = text(f"SELECT * FROM {table_name}")
        with self._get_engine().connect() as conn:
            rows = conn.execute(query).mappings().all()
        return [self._normalize_row(dict(row)) for row in rows]

    def _normalize_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        return {key: self._normalize_value(value) for key, value in row.items()}

    def _normalize_value(self, value: Any) -> Any:
        if isinstance(value, datetime):
            return value.isoformat(sep=" ", timespec="seconds")
        if isinstance(value, date):
            return value.isoformat()
        if isinstance(value, Decimal):
            return str(value)
        if isinstance(value, bytes):
            return value.decode("utf-8", errors="replace")
        return value

    def _write_json_snapshot(
        self,
        export_meta: Dict[str, Any],
        export_tables: Dict[str, List[Dict[str, Any]]],
        export_started_at: datetime,
    ) -> Path:
        file_path = self.output_dir / f"bettafish_export_{export_started_at.strftime('%Y%m%d_%H%M%S')}.json"
        payload = {
            "export_meta": export_meta,
            "tables": export_tables,
        }
        file_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return file_path

    def _write_txt_bundle(
        self,
        export_meta: Dict[str, Any],
        export_tables: Dict[str, List[Dict[str, Any]]],
        export_started_at: datetime,
    ) -> Path:
        file_path = self.output_dir / f"bettafish_export_{export_started_at.strftime('%Y%m%d_%H%M%S')}.zip"
        with zipfile.ZipFile(file_path, "w", compression=zipfile.ZIP_DEFLATED) as zip_file:
            for table_name, rows in export_tables.items():
                zip_file.writestr(f"{table_name}.txt", self._format_table_as_txt(table_name, rows))
        return file_path

    def _format_table_as_txt(self, table_name: str, rows: List[Dict[str, Any]]) -> str:
        lines = [f"table: {table_name}", f"row_count: {len(rows)}", ""]
        if not rows:
            lines.append("No rows exported.")
            lines.append("")
            return "\n".join(lines)

        for index, row in enumerate(rows, start=1):
            lines.append(f"record: {index}")
            for key, value in row.items():
                lines.append(f"{key}: {self._stringify_txt_value(value)}")
            lines.append("")
        return "\n".join(lines)

    def _stringify_txt_value(self, value: Any) -> str:
        if isinstance(value, (dict, list)):
            return json.dumps(value, ensure_ascii=False)
        if value is None:
            return ""
        return str(value)

    def _get_engine(self) -> Engine:
        if self._engine is None:
            self._engine = create_engine(self._build_database_url(), future=True)
        return self._engine

    def _build_database_url(self) -> str:
        dialect = (settings.DB_DIALECT or "mysql").lower()
        password = quote_plus(settings.DB_PASSWORD or "")

        if dialect in ("postgresql", "postgres"):
            return (
                f"postgresql+psycopg://{settings.DB_USER}:{password}"
                f"@{settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}"
            )

        return (
            f"mysql+pymysql://{settings.DB_USER}:{password}"
            f"@{settings.DB_HOST}:{settings.DB_PORT}/{settings.DB_NAME}"
            f"?charset={settings.DB_CHARSET}"
        )
