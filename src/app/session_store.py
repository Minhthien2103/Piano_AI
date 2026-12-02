"""
SQLite + filesystem persistence for Pianora study sessions (scores, sheet pages,
AI Tutor chat history, and latest practice accuracy).

All stored paths stay portable across local runs and mounted Modal volumes.
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
import threading
import time
from typing import Any

from src.config import DATA_DIR

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))


def default_sessions_dir() -> str:
    explicit = os.getenv("PIANO_AI_SESSIONS_DIR", "").strip()
    if explicit:
        return os.path.abspath(explicit)
    data_root = os.getenv("PIANO_AI_DATA_DIR", DATA_DIR)
    if not os.path.isabs(data_root):
        data_root = os.path.join(PROJECT_ROOT, data_root)
    return os.path.abspath(os.path.join(data_root, "sessions"))


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)


def _json_loads(raw: str | None, fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


class SessionStore:
    """Thread-safe SQLite + local asset store for Pianora sessions."""

    def __init__(self, base_dir: str | None = None):
        self.base_dir = os.path.abspath(base_dir or default_sessions_dir())
        self.files_dir = os.path.join(self.base_dir, "files")
        self.db_path = os.path.join(self.base_dir, "pianora_sessions.db")
        self._lock = threading.RLock()
        os.makedirs(self.files_dir, exist_ok=True)
        self._init_db()

    @contextlib.contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sessions (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    source_kind TEXT NOT NULL DEFAULT 'upload',
                    song_id TEXT DEFAULT '',
                    omr_engine TEXT NOT NULL DEFAULT 'musicxml',
                    pinned INTEGER NOT NULL DEFAULT 0,
                    musicxml_path TEXT DEFAULT '',
                    musicxml_name TEXT DEFAULT '',
                    roll_data_json TEXT DEFAULT '{}',
                    analysis_json TEXT DEFAULT '{}',
                    sheet_layout_json TEXT DEFAULT '{}',
                    page_images_json TEXT DEFAULT '[]',
                    warnings_json TEXT DEFAULT '[]',
                    chat_history_json TEXT DEFAULT '[]',
                    last_practice_json TEXT DEFAULT '{}',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_sessions_sort ON sessions(pinned DESC, updated_at DESC)"
            )
            conn.commit()

    def _session_asset_dir(self, session_id: str) -> str:
        safe_id = "".join(c for c in str(session_id) if c.isalnum() or c in ("-", "_")) or "session"
        return os.path.join(self.files_dir, safe_id)

    def _to_stored_path(self, path: str) -> str:
        if not path:
            return ""
        abs_p = os.path.abspath(path)
        try:
            rel = os.path.relpath(abs_p, self.base_dir)
            if not rel.startswith(".."):
                return rel.replace("\\", "/")
        except ValueError:
            pass
        return abs_p

    def _resolve_stored_path(self, stored: str) -> str:
        if not stored:
            return ""
        if os.path.isabs(stored):
            return stored
        return os.path.abspath(os.path.join(self.base_dir, stored))

    def _copy_assets_for_session(
        self,
        session_id: str,
        musicxml_path: str,
        page_image_paths: list[str],
    ) -> tuple[str, list[str]]:
        asset_dir = self._session_asset_dir(session_id)
        os.makedirs(asset_dir, exist_ok=True)

        stored_xml = ""
        if musicxml_path and os.path.isfile(musicxml_path):
            ext = os.path.splitext(musicxml_path)[1].lower() or ".musicxml"
            dst_xml = os.path.join(asset_dir, f"score{ext}")
            if os.path.abspath(musicxml_path) != os.path.abspath(dst_xml):
                shutil.copy2(musicxml_path, dst_xml)
            stored_xml = self._to_stored_path(dst_xml)

        stored_pages: list[str] = []
        if page_image_paths:
            pages_dir = os.path.join(asset_dir, "pages")
            os.makedirs(pages_dir, exist_ok=True)
            for idx, src_p in enumerate(page_image_paths):
                if src_p and os.path.isfile(src_p):
                    dst_p = os.path.join(pages_dir, f"page_{idx}.png")
                    if os.path.abspath(src_p) != os.path.abspath(dst_p):
                        shutil.copy2(src_p, dst_p)
                    stored_pages.append(self._to_stored_path(dst_p))

        return stored_xml, stored_pages

    def save_score_session(
        self,
        session: Any,
        *,
        source_kind: str = "upload",
        song_id: str = "",
        chat_history: list[dict[str, str]] | None = None,
    ) -> None:
        now = time.time()
        stored_xml, stored_pages = self._copy_assets_for_session(
            session.session_id,
            getattr(session, "musicxml_path", ""),
            list(getattr(session, "page_image_paths", []) or []),
        )

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT created_at, pinned, chat_history_json, last_practice_json FROM sessions WHERE session_id = ?",
                (session.session_id,),
            ).fetchone()
            created_at = float(existing["created_at"]) if existing else now
            pinned = int(existing["pinned"]) if existing else 0
            hist_json = (
                _json_dumps(chat_history)
                if chat_history is not None
                else (existing["chat_history_json"] if existing else "[]")
            )
            practice_json = existing["last_practice_json"] if existing else "{}"

            conn.execute(
                """
                INSERT INTO sessions (
                    session_id, title, source_kind, song_id, omr_engine, pinned,
                    musicxml_path, musicxml_name, roll_data_json, analysis_json,
                    sheet_layout_json, page_images_json, warnings_json,
                    chat_history_json, last_practice_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    title = excluded.title,
                    source_kind = excluded.source_kind,
                    song_id = excluded.song_id,
                    omr_engine = excluded.omr_engine,
                    musicxml_path = excluded.musicxml_path,
                    musicxml_name = excluded.musicxml_name,
                    roll_data_json = excluded.roll_data_json,
                    analysis_json = excluded.analysis_json,
                    sheet_layout_json = excluded.sheet_layout_json,
                    page_images_json = excluded.page_images_json,
                    warnings_json = excluded.warnings_json,
                    chat_history_json = excluded.chat_history_json,
                    updated_at = excluded.updated_at
                """,
                (
                    session.session_id,
                    str(session.filename or "Bản nhạc"),
                    source_kind,
                    song_id,
                    str(session.omr_engine or "musicxml"),
                    pinned,
                    stored_xml,
                    str(session.musicxml_name or ""),
                    _json_dumps(session.roll_data or {}),
                    _json_dumps(session.analysis or {}),
                    _json_dumps(session.sheet_layout or {}),
                    _json_dumps(stored_pages),
                    _json_dumps(session.warnings or []),
                    hist_json,
                    practice_json,
                    created_at,
                    now,
                ),
            )
            conn.commit()

    def save_chat_history(
        self,
        session_id: str,
        history: list[dict[str, str]],
        *,
        fallback_title: str = "Tư vấn Gia sư AI",
    ) -> None:
        if not session_id:
            return
        now = time.time()
        clean_title = " ".join((fallback_title or "").split())[:52] or "Tư vấn Gia sư AI"

        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT session_id FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE sessions SET chat_history_json = ?, updated_at = ? WHERE session_id = ?",
                    (_json_dumps(history), now, session_id),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id, title, source_kind, song_id, omr_engine, pinned,
                        chat_history_json, created_at, updated_at
                    ) VALUES (?, ?, 'chat', '', 'chat', 0, ?, ?, ?)
                    """,
                    (session_id, clean_title, _json_dumps(history), now, now),
                )
            conn.commit()

    def update_practice_summary(self, session_id: str, result: dict[str, Any]) -> None:
        if not session_id:
            return
        summary = {
            "sequence_accuracy": float(result.get("sequence_accuracy", 0.0)),
            "measure_start": int(result.get("measure_start", 1)),
            "measure_end": int(result.get("measure_end", 1)),
            "target_hand": str(result.get("target_hand", "both")),
        }
        now = time.time()
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE sessions SET last_practice_json = ?, updated_at = ? WHERE session_id = ?",
                (_json_dumps(summary), now, session_id),
            )
            conn.commit()

    def _row_to_summary(self, row: sqlite3.Row) -> dict[str, Any]:
        analysis = _json_loads(row["analysis_json"], {})
        metrics = analysis.get("metrics") or {}
        history = _json_loads(row["chat_history_json"], [])
        practice = _json_loads(row["last_practice_json"], {})
        roll = _json_loads(row["roll_data_json"], {})

        last_msg = ""
        for item in reversed(history):
            if item.get("role") == "user" and item.get("content"):
                last_msg = str(item["content"]).strip()
                break

        acc = practice.get("sequence_accuracy")
        return {
            "session_id": row["session_id"],
            "title": row["title"],
            "source_kind": row["source_kind"],
            "song_id": row["song_id"] or "",
            "omr_engine": row["omr_engine"],
            "pinned": bool(row["pinned"]),
            "key": metrics.get("key") or "",
            "time_signature": metrics.get("time_signature") or roll.get("time_signature") or "",
            "total_measures": int(metrics.get("total_measures") or 0),
            "overall_difficulty": metrics.get("overall"),
            "note_count": len(roll.get("notes") or []),
            "chat_count": len([h for h in history if h.get("role") == "user"]),
            "last_prompt": last_msg[:80],
            "last_accuracy": round(float(acc) * 100, 1) if isinstance(acc, (int, float)) else None,
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def list_sessions(self, limit: int = 60) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM sessions ORDER BY pinned DESC, updated_at DESC LIMIT ?",
                (max(1, int(limit)),),
            ).fetchall()
        return [self._row_to_summary(r) for r in rows]

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        if not row:
            return None

        resolved_pages = [
            self._resolve_stored_path(p)
            for p in _json_loads(row["page_images_json"], [])
            if p
        ]
        resolved_pages = [p for p in resolved_pages if os.path.isfile(p)]
        return {
            "session_id": row["session_id"],
            "title": row["title"],
            "source_kind": row["source_kind"],
            "song_id": row["song_id"] or "",
            "omr_engine": row["omr_engine"],
            "pinned": bool(row["pinned"]),
            "musicxml_path": self._resolve_stored_path(row["musicxml_path"]),
            "musicxml_name": row["musicxml_name"],
            "roll_data": _json_loads(row["roll_data_json"], {}),
            "analysis": _json_loads(row["analysis_json"], {}),
            "sheet_layout": _json_loads(row["sheet_layout_json"], {}),
            "page_image_paths": resolved_pages,
            "warnings": _json_loads(row["warnings_json"], []),
            "chat_history": _json_loads(row["chat_history_json"], []),
            "last_practice": _json_loads(row["last_practice_json"], {}),
            "created_at": float(row["created_at"]),
            "updated_at": float(row["updated_at"]),
        }

    def update_session(
        self,
        session_id: str,
        *,
        title: str | None = None,
        pinned: bool | None = None,
    ) -> dict[str, Any] | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if not row:
                return None

            next_title = (title or "").strip()[:120] if title is not None else row["title"]
            if not next_title:
                next_title = row["title"]
            next_pinned = (1 if pinned else 0) if pinned is not None else int(row["pinned"])
            conn.execute(
                "UPDATE sessions SET title = ?, pinned = ?, updated_at = ? WHERE session_id = ?",
                (next_title, next_pinned, time.time(), session_id),
            )
            conn.commit()
            updated = conn.execute(
                "SELECT * FROM sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return self._row_to_summary(updated) if updated else None

    def delete_session(self, session_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
            conn.commit()
            deleted = cur.rowcount > 0
        asset_dir = self._session_asset_dir(session_id)
        if os.path.isdir(asset_dir):
            shutil.rmtree(asset_dir, ignore_errors=True)
        return deleted
