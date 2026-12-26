"""回归测试：旧索引须先补齐字段，再创建模型索引。"""
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import store


class LegacyIndexTest(unittest.TestCase):
    def test_model_columns_before_index(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "legacy.sqlite"
            old = sqlite3.connect(db)
            old.executescript("""
                CREATE TABLE images (
                    id INTEGER PRIMARY KEY, cls TEXT, cross_boxes INTEGER,
                    bad_lines INTEGER, no_label INTEGER, excluded INTEGER
                );
                INSERT INTO images VALUES (1, 'leaf', 0, 0, 0, 1);
            """)
            old.close()
            with patch.object(store, "_db_path", db), patch.object(store, "_conn", None):
                for _ in range(2):
                    store.activate(db)
                    conn = store.connect()
                    try:
                        row = conn.execute("SELECT cls, excluded, model_tag FROM images").fetchone()
                        self.assertEqual(tuple(row), ("leaf", 1, 0))
                        self.assertEqual(conn.execute("PRAGMA index_info(ix_model)").fetchone()["name"],
                                         "model_tag")
                    finally:
                        conn.close()
                        store._conn = None


if __name__ == "__main__":
    unittest.main()
