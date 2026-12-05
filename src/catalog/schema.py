import hashlib
import json
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class Product(BaseModel):
    model_config = ConfigDict(extra="forbid")
    product_id: str = Field(min_length=1, max_length=300)
    source: str = Field(min_length=1, max_length=100)
    url: HttpUrl
    title: str = Field(min_length=1, max_length=1000)
    description: str = Field(default="", max_length=20000)
    brand: str = ""
    category: str = ""
    price: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    currency: str | None = Field(default=None, pattern=r"^[A-Z]{3}$")
    sizes: list[str] | None = None
    color: str = ""
    material: str = ""
    fit: str = ""
    images: list[HttpUrl] = Field(default_factory=list)
    visual_description: str = ""
    visual_provenance: dict[str, str] | None = None
    snapshot_at: datetime

    @field_validator("snapshot_at")
    @classmethod
    def timezone_required(cls, value):
        if value.tzinfo is None:
            raise ValueError("snapshot_at must include timezone")
        return value

    @property
    def key(self):
        return json.dumps([self.source, self.product_id], ensure_ascii=False, separators=(",", ":"))

    def representation(self, variant: Literal["text", "visual"] = "text"):
        if variant not in ("text", "visual"):
            raise ValueError("Unknown representation variant")
        fields = {
            k: getattr(self, k)
            for k in ["title", "description", "brand", "category", "color", "material", "fit"]
        }
        if variant == "visual":
            if not self.visual_description or not self.visual_provenance:
                raise ValueError("Visual variant requires caption plus model/image provenance")
            fields["visual_description"] = self.visual_description
        # Structured data, not a chat message; reserved control tokens cannot enter
        # the embedding tokenizer through retailer-controlled strings.
        text = json.dumps(fields, sort_keys=True, ensure_ascii=False)
        return text.replace("<", "\\u003c").replace(">", "\\u003e")

    def representation_key(self, variant, model_spec, max_tokens):
        payload = {
            "text": self.representation(variant),
            "model": model_spec,
            "pooling": "last-token-l2-fp32",
            "dtype": "bf16-unquantized",
            "max_tokens": max_tokens,
            "variant": variant,
            "visual_provenance": self.visual_provenance if variant == "visual" else None,
            "representation_version": 1,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
