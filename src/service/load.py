from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Tuple, Union

from src.config.models import SourceConfig
from src.domain.entities import ActId, IdId, LbId, SrcId, TransactionInput, ValId
from src.domain.enums import Act
from src.domain.errors import StorageError, ValidationError
from src.domain.result import Err, Ok
from src.ports.storage_port import StoragePort
from src.service import validate as tbl_validator


def _act_id(
    storage: StoragePort, cache: Dict[Act, ActId], act: Act
) -> Union[Ok[ActId], Err[StorageError]]:
    if act in cache:
        return Ok(cache[act])
    result = storage.act_intern(act)
    if isinstance(result, Ok):
        cache[act] = result.value
    return result


def _ensure_source(
    storage: StoragePort, cfg: SourceConfig,
) -> Union[Ok[SrcId], Err[StorageError]]:
    """Src must exist before its key label can be interned (Lb.src is a required
    FK), and Src.key_label can't be set until that label exists -- so the
    source is created first with key_label left unset, then bootstrapped.
    Shared by both the full and diff load paths."""
    src_r = storage.src_get_or_create(cfg.name)
    if isinstance(src_r, Err):
        return src_r
    src = src_r.value
    src_id = src.src_id

    key_lb_r = storage.lb_intern(cfg.key_label, src_id)
    if isinstance(key_lb_r, Err):
        return key_lb_r

    if src.key_label is None:
        set_r = storage.src_set_key_label(src_id, key_lb_r.value)
        if isinstance(set_r, Err):
            return set_r

    return Ok(src_id)


def _write_cell(
    storage: StoragePort,
    act_cache: Dict[Act, ActId],
    src_id: SrcId,
    lb_id: LbId,
    id_id: IdId,
    raw: object,
    last_val: ValId,
    dt: float,
    archived: bool,
) -> Union[Ok[None], Err[StorageError]]:
    """Auto-detect act and insert one transaction for one (lb, id) cell:
    - raw value is null            -> DELETE
    - no prior value for (lb, id)  -> PATCH (first appearance, or reappearance after a delete)
    - a prior value exists         -> POST  (overwriting an existing value)
    Shared by both the full and diff load paths."""
    if raw is None:
        act = Act.DELETE
        val_id = ValId(0)
    else:
        val_r = storage.val_intern(str(raw))
        if isinstance(val_r, Err):
            return val_r
        val_id = val_r.value
        act = Act.PATCH if int(last_val) == 0 else Act.POST

    act_r = _act_id(storage, act_cache, act)
    if isinstance(act_r, Err):
        return act_r

    txn_r = storage.txn_insert(TransactionInput(
        act=act_r.value, dt=dt,
        src=src_id, lb=lb_id, id=id_id,
        p=1.0, val=val_id,
    ), archived=archived)
    if isinstance(txn_r, Err):
        return txn_r
    return Ok(None)


def _load_full(
    storage: StoragePort, data: dict, cfg: SourceConfig, dt: float,
) -> Ok[int] | Err[StorageError] | Err[ValidationError]:
    """Columnar JSON table: one shared id list (`data[cfg.key_label]`), every other
    column's values aligned to it by position. A column whose label is declared
    `"archive": true` in cfg.labels is inserted straight into transactions_archive
    instead of transactions (act detection still sees archived history via
    txn_last_values, so PATCH/POST stays correct either way). Columns not declared
    in cfg.labels are unaffected -- auto-interned as before."""
    val_result = tbl_validator.validate_table(data, cfg)
    if isinstance(val_result, Err):
        return val_result

    storage.begin()

    act_cache: Dict[Act, ActId] = {}

    src_id_r = _ensure_source(storage, cfg)
    if isinstance(src_id_r, Err):
        storage.rollback()
        return src_id_r
    src_id = src_id_r.value

    lb_ids: Dict[str, LbId] = {}
    for col in data:
        if col == cfg.key_label:
            continue
        lb_r = storage.lb_intern(col, src_id)
        if isinstance(lb_r, Err):
            storage.rollback()
            return lb_r
        lb_ids[col] = lb_r.value

    id_ids: list = []
    for raw_id in data[cfg.key_label]:
        id_r = storage.id_intern(str(raw_id))
        if isinstance(id_r, Err):
            storage.rollback()
            return id_r
        id_ids.append(id_r.value)

    non_key_lb_ids = [lb_ids[col] for col in data if col != cfg.key_label]
    last_r = storage.txn_last_values(src_id, non_key_lb_ids, id_ids)
    if isinstance(last_r, Err):
        storage.rollback()
        return last_r
    last_values: Dict[Tuple[LbId, IdId], ValId] = last_r.value

    count = 0
    for i, id_id in enumerate(id_ids):
        for col in data:
            if col == cfg.key_label:
                continue

            lb_id = lb_ids[col]
            label_cfg = cfg.labels.get(col)
            archived = label_cfg is not None and label_cfg.archive
            last_val = last_values.get((lb_id, id_id), ValId(0))

            write_r = _write_cell(
                storage, act_cache, src_id, lb_id, id_id,
                data[col][i], last_val, dt, archived,
            )
            if isinstance(write_r, Err):
                storage.rollback()
                return write_r
            count += 1

    storage.commit()
    return Ok(count)


def _load_diff(
    storage: StoragePort, data: list, cfg: SourceConfig, dt: float,
) -> Ok[int] | Err[StorageError] | Err[ValidationError]:
    """Sparse diff format: a JSON array of {"id", "lb", "val"} records, one per
    changed cell -- see docs/reference/diff-format.md. Unlike the full format, a
    cell simply absent from the list is left untouched; there's no shared id list
    to force every column into the same row set."""
    val_result = tbl_validator.validate_diff(data, cfg)
    if isinstance(val_result, Err):
        return val_result

    storage.begin()

    act_cache: Dict[Act, ActId] = {}

    src_id_r = _ensure_source(storage, cfg)
    if isinstance(src_id_r, Err):
        storage.rollback()
        return src_id_r
    src_id = src_id_r.value

    lb_ids: Dict[str, LbId] = {}
    id_ids: Dict[str, IdId] = {}
    cells: list = []  # (lb_id, id_id, raw)
    for rec in data:
        lb_name = rec["lb"]
        if lb_name not in lb_ids:
            lb_r = storage.lb_intern(lb_name, src_id)
            if isinstance(lb_r, Err):
                storage.rollback()
                return lb_r
            lb_ids[lb_name] = lb_r.value

        key = str(rec["id"])
        if key not in id_ids:
            id_r = storage.id_intern(key)
            if isinstance(id_r, Err):
                storage.rollback()
                return id_r
            id_ids[key] = id_r.value

        cells.append((lb_ids[lb_name], id_ids[key], rec["val"], lb_name))

    last_r = storage.txn_last_values(src_id, list(lb_ids.values()), list(id_ids.values()))
    if isinstance(last_r, Err):
        storage.rollback()
        return last_r
    last_values: Dict[Tuple[LbId, IdId], ValId] = last_r.value

    count = 0
    for lb_id, id_id, raw, lb_name in cells:
        label_cfg = cfg.labels.get(lb_name)
        archived = label_cfg is not None and label_cfg.archive
        last_val = last_values.get((lb_id, id_id), ValId(0))

        write_r = _write_cell(
            storage, act_cache, src_id, lb_id, id_id,
            raw, last_val, dt, archived,
        )
        if isinstance(write_r, Err):
            storage.rollback()
            return write_r
        count += 1

    storage.commit()
    return Ok(count)


def load(
    storage: StoragePort,
    data: Union[dict, list],
    cfg: SourceConfig,
    dt: float,
) -> Ok[int] | Err[StorageError] | Err[ValidationError]:
    """Load either JSON shape, auto-detected: a `dict` is the full columnar table
    (`_load_full`), a `list` is the sparse per-cell diff format (`_load_diff`,
    see docs/reference/diff-format.md). See each helper's docstring for act
    auto-detection and archive-flag routing, which are shared and identical
    between the two formats."""
    if isinstance(data, list):
        return _load_diff(storage, data, cfg, dt)
    return _load_full(storage, data, cfg, dt)


def load_file(
    storage: StoragePort,
    path: Path,
    cfg: SourceConfig,
    dt: float,
) -> Ok[int] | Err[StorageError] | Err[ValidationError]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return Err(StorageError(str(exc)))
    return load(storage, data, cfg, dt)
