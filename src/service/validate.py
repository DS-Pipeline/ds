from __future__ import annotations

from src.config.models import SourceConfig
from src.domain.errors import ValidationError
from src.domain.result import Err, Ok


def validate_diff(data: list, cfg: SourceConfig) -> Ok[list] | Err[ValidationError]:
    """Validate the sparse diff format: a JSON array of {"id", "lb", "val"} records,
    one per changed cell -- see docs/reference/diff-format.md. Mirrors validate_table()'s
    checks (shape, key_label never targeted, no duplicate writes) but over a flat list
    instead of a columnar dict, since there's no shared id list to check column-by-column."""
    if not isinstance(data, list):
        return Err(ValidationError(field="data", message="must be a JSON array"))

    seen = set()
    for i, rec in enumerate(data):
        if not isinstance(rec, dict):
            return Err(ValidationError(field="data", message=f"record {i} must be an object"))
        if "id" not in rec or rec["id"] is None or str(rec["id"]) == "":
            return Err(ValidationError(field="id", message=f"record {i} missing 'id'"))
        if "lb" not in rec or not rec["lb"]:
            return Err(ValidationError(field="lb", message=f"record {i} missing 'lb'"))
        if "val" not in rec:
            return Err(ValidationError(field="val", message=f"record {i} missing 'val'"))

        lb = rec["lb"]
        if lb == cfg.key_label:
            return Err(ValidationError(
                field="lb", message=f"record {i}: 'lb' must not be the key_label '{lb}'",
            ))

        key = (str(rec["id"]), lb)
        if key in seen:
            return Err(ValidationError(
                field="lb", message=f"record {i}: duplicate write for id={rec['id']!r} lb={lb!r}",
            ))
        seen.add(key)

    return Ok(data)


def validate_table(data: dict, cfg: SourceConfig) -> Ok[dict] | Err[ValidationError]:
    if not isinstance(data, dict):
        return Err(ValidationError(field="data", message="must be a JSON object"))

    for col, vals in data.items():
        if not isinstance(vals, list):
            return Err(ValidationError(field=col, message="column values must be a list"))

    if cfg.key_label not in data:
        return Err(ValidationError(
            field=cfg.key_label,
            message=f"key_label column '{cfg.key_label}' not found in data",
        ))

    lengths = {col: len(vals) for col, vals in data.items()}
    if len(set(lengths.values())) > 1:
        return Err(ValidationError(
            field="columns",
            message=f"all columns must have the same length: {lengths}",
        ))

    for val in data[cfg.key_label]:
        if val is None:
            return Err(ValidationError(
                field=cfg.key_label,
                message="key_label column must not contain null values",
            ))

    key_strs = [str(v) for v in data[cfg.key_label]]
    if len(key_strs) != len(set(key_strs)):
        return Err(ValidationError(
            field=cfg.key_label,
            message="key_label column contains duplicate values",
        ))

    return Ok(data)
