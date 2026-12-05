import json
import sqlite3
from pathlib import Path

from src.catalog.schema import Product
from src.models.semantic_ids import SemanticID


class Store:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS products (
            product_key TEXT PRIMARY KEY, catalog TEXT NOT NULL, payload TEXT NOT NULL);
          CREATE TABLE IF NOT EXISTS representations (
            cache_key TEXT PRIMARY KEY, embedding BLOB NOT NULL, dimension INTEGER NOT NULL);
          CREATE TABLE IF NOT EXISTS semantic_ids (
            cache_key TEXT NOT NULL REFERENCES representations(cache_key),
            tokenizer_revision TEXT NOT NULL, codes TEXT NOT NULL,
            PRIMARY KEY(cache_key, tokenizer_revision));
          CREATE TABLE IF NOT EXISTS product_representations (
            product_key TEXT REFERENCES products(product_key), variant TEXT NOT NULL,
            cache_key TEXT REFERENCES representations(cache_key),
            PRIMARY KEY(product_key, variant));
        """)

    def close(self):
        self.db.close()

    def import_products(self, catalog, products):
        with self.db:
            for product in products:
                old = self.db.execute(
                    "SELECT payload FROM products WHERE product_key=?", (product.key,)
                ).fetchone()
                if old and Product.model_validate_json(old[0]).snapshot_at > product.snapshot_at:
                    raise ValueError("Refusing to overwrite a newer catalog snapshot")
                # Invalidate links on changed input; cached vectors remain reusable.
                if old and old[0] != product.model_dump_json():
                    self.db.execute(
                        "DELETE FROM product_representations WHERE product_key=?", (product.key,)
                    )
                self.db.execute(
                    "INSERT INTO products VALUES(?,?,?) ON CONFLICT(product_key) "
                    "DO UPDATE SET catalog=excluded.catalog,payload=excluded.payload",
                    (product.key, catalog, product.model_dump_json()),
                )

    def products(self, catalog):
        return [
            Product.model_validate_json(row[0])
            for row in self.db.execute(
                "SELECT payload FROM products WHERE catalog=? ORDER BY product_key", (catalog,)
            )
        ]

    def embedding(self, key):
        import numpy as np

        row = self.db.execute(
            "SELECT embedding,dimension FROM representations WHERE cache_key=?", (key,)
        ).fetchone()
        if row is None:
            return None
        vector = np.frombuffer(row[0], dtype="<f4").copy()
        if len(vector) != row[1]:
            raise ValueError("Corrupt cached embedding")
        return vector

    def save_embedding(self, key, vector):
        import numpy as np

        array = np.asarray(vector, dtype="<f4")
        if array.shape != (4096,) or not np.isfinite(array).all():
            raise ValueError("Expected finite 4096-dimensional embedding")
        with self.db:
            self.db.execute(
                "INSERT INTO representations VALUES(?,?,?) ON CONFLICT(cache_key) "
                "DO UPDATE SET embedding=excluded.embedding,dimension=excluded.dimension",
                (key, array.tobytes(), len(array)),
            )

    def sid(self, key, revision):
        row = self.db.execute(
            "SELECT codes FROM semantic_ids WHERE cache_key=? AND tokenizer_revision=?",
            (key, revision),
        ).fetchone()
        return SemanticID(tuple(json.loads(row[0]))) if row else None

    def save_sid(self, key, revision, sid, product_key, variant):
        with self.db:
            self.db.execute(
                "INSERT OR REPLACE INTO semantic_ids VALUES(?,?,?)",
                (key, revision, json.dumps(sid.codes)),
            )
            self.db.execute(
                "INSERT OR REPLACE INTO product_representations VALUES(?,?,?)",
                (product_key, variant, key),
            )
