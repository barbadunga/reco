"""Offline retailer adapter. Automated retailer access is intentionally not assumed."""

import csv
import json
from pathlib import Path
from typing import Protocol

from src.catalog.schema import Product


class CatalogAdapter(Protocol):
    def load(self, path: Path, limit: int = 1000) -> list[Product]: ...


class FileCatalogAdapter:
    def load(self, path: Path, limit=1000):
        if not 1 <= limit <= 100000:
            raise ValueError("limit must be in [1, 100000]")
        if path.suffix.lower() == ".json":
            rows = json.loads(path.read_text())
            if not isinstance(rows, list):
                raise ValueError("JSON catalog must be a list")
        elif path.suffix.lower() == ".csv":
            with path.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            for row in rows:
                for key in ["sizes", "images", "visual_provenance"]:
                    if key in row:
                        row[key] = (
                            json.loads(row[key]) if row[key] else ([] if key == "images" else None)
                        )
                for key in ["price", "currency"]:
                    if key in row and not row[key]:
                        row[key] = None
        else:
            raise ValueError("Import JSON or CSV; URL scraping is not enabled in M0")
        products = [Product.model_validate(row) for row in rows[:limit]]
        if not products:
            raise ValueError("Empty catalog")
        if len({p.key for p in products}) != len(products):
            raise ValueError("Duplicate source/product_id in imported snapshot")
        return products
