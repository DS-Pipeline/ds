import json

import pytest

from src.adapters.inmemory_adapter import InMemoryAdapter
from src.config.models import LabelConfig, SourceConfig
from src.domain.entities import ValId
from src.domain.enums import Act
from src.domain.errors import ValidationError
from src.domain.result import Err, Ok
from src.service import load as svc_load

_TS = 1_700_000_000.0


def _cfg(key_label="customer_id", name="CRM", p=0.9):
    return SourceConfig(
        name=name, key_label=key_label, p=p,
        labels={key_label: LabelConfig(name=key_label)},
    )


@pytest.fixture
def db():
    return InMemoryAdapter()


# --- подсчёт транзакций ---

def test_load_one_row_one_column(db):
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Ok)
    assert result.value == 1  # 1 строка × 1 не-ключевой столбец


def test_load_multiple_rows(db):
    data = {"customer_id": ["1", "2", "3"], "email": ["a", "b", "c"]}
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Ok)
    assert result.value == 3


def test_load_multiple_columns(db):
    data = {"customer_id": ["1"], "email": ["a@b.com"], "phone": ["+7123"]}
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Ok)
    assert result.value == 2  # 1 строка × 2 не-ключевых столбца


def test_load_empty_table(db):
    data = {"customer_id": [], "email": []}
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Ok)
    assert result.value == 0


# --- транзакции в хранилище ---

def test_load_inserts_transactions(db):
    data = {"customer_id": ["1", "2"], "email": ["a@b.com", "b@b.com"]}
    svc_load.load(db, data, _cfg(), _TS)
    assert len(db.txn_query().value) == 2


def test_load_creates_source(db):
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data, _cfg(), _TS)
    assert any(s.name == "CRM" for s in db.src_list().value)


def test_load_bootstraps_source_key_label(db):
    """Src.key_label starts unset and must be wired up by the end of load()."""
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data, _cfg(), _TS)
    src = next(s for s in db.src_list().value if s.name == "CRM")
    assert src.key_label is not None
    key_lb = db.lb_get(src.key_label).value
    assert key_lb.name == "customer_id"


def test_load_creates_labels(db):
    data = {"customer_id": ["1"], "email": ["a@b.com"], "phone": ["+7"]}
    svc_load.load(db, data, _cfg(), _TS)
    names = {lb.name for lb in db.lb_list().value}
    assert {"customer_id", "email", "phone"}.issubset(names)


def test_load_labels_are_scoped_to_their_source(db):
    """Same label name in two different sources must intern to two distinct Lb rows."""
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data, _cfg(name="CRM"), _TS)
    svc_load.load(db, data, _cfg(name="ERP"), _TS)

    email_lbs = [lb for lb in db.lb_list().value if lb.name == "email"]
    assert len(email_lbs) == 2
    assert {lb.src for lb in email_lbs} == {
        s.src_id for s in db.src_list().value if s.name in ("CRM", "ERP")
    }


def test_load_idempotent_source_creation(db):
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data, _cfg(), _TS)
    svc_load.load(db, data, _cfg(), _TS + 1)
    assert len([s for s in db.src_list().value if s.name == "CRM"]) == 1


# --- семантика значений ---

def test_load_null_value_produces_val_zero(db):
    data = {"customer_id": ["1"], "email": [None]}
    svc_load.load(db, data, _cfg(), _TS)
    assert db.txn_query().value[0].val == ValId(0)


def test_load_int_values_converted_to_string(db):
    data = {"customer_id": [1, 2], "score": [95, 87]}
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Ok)
    assert result.value == 2


def test_load_float_values_converted_to_string(db):
    data = {"customer_id": ["1"], "price": [99.99]}
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Ok)


# --- act auto-detection ---

def test_load_first_insert_is_patch(db):
    """No prior record for (lb, id) -> PATCH."""
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data, _cfg(), _TS)
    txn = db.txn_query().value[0]
    assert txn.act == db.act_intern(Act.PATCH).value


def test_load_overwriting_existing_value_is_post(db):
    """Prior record had a value -> POST."""
    data1 = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data1, _cfg(), _TS)
    data2 = {"customer_id": ["1"], "email": ["b@b.com"]}
    svc_load.load(db, data2, _cfg(), _TS + 1)

    txns = db.txn_query().value
    assert txns[-1].act == db.act_intern(Act.POST).value


def test_load_null_value_is_delete(db):
    """Null value -> DELETE, regardless of prior history."""
    data = {"customer_id": ["1"], "email": [None]}
    svc_load.load(db, data, _cfg(), _TS)
    txn = db.txn_query().value[0]
    assert txn.act == db.act_intern(Act.DELETE).value


def test_load_after_delete_is_patch_again(db):
    """Prior record was deleted (val=0) -> PATCH, not POST."""
    data1 = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data1, _cfg(), _TS)
    data2 = {"customer_id": ["1"], "email": [None]}
    svc_load.load(db, data2, _cfg(), _TS + 1)
    data3 = {"customer_id": ["1"], "email": ["c@b.com"]}
    svc_load.load(db, data3, _cfg(), _TS + 2)

    txns = db.txn_query().value
    assert txns[-1].act == db.act_intern(Act.PATCH).value


def test_load_considers_archived_history(db):
    """History check must include archived transactions, not just active ones."""
    data1 = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data1, _cfg(), _TS)
    db.txn_archive(until_dt=_TS + 1)  # first record now archived, not active

    data2 = {"customer_id": ["1"], "email": ["b@b.com"]}
    svc_load.load(db, data2, _cfg(), _TS + 100)

    txns = db.txn_query(include_archive=True).value
    assert txns[-1].act == db.act_intern(Act.POST).value


def test_load_independent_ids_get_independent_act(db):
    """Each (lb, id) pair is judged on its own history within the same batch."""
    data1 = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data1, _cfg(), _TS)

    data2 = {"customer_id": ["1", "2"], "email": ["updated@b.com", "new@b.com"]}
    svc_load.load(db, data2, _cfg(), _TS + 1)

    id1 = db.id_intern("1").value
    id2 = db.id_intern("2").value
    latest = {t.id: t for t in db.txn_query().value if t.dt == _TS + 1}
    assert latest[id1].act == db.act_intern(Act.POST).value
    assert latest[id2].act == db.act_intern(Act.PATCH).value


def test_load_timestamp_stored_in_transactions(db):
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data, _cfg(), _TS)
    assert db.txn_query().value[0].dt == _TS


def test_load_created_at_is_populated(db):
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data, _cfg(), _TS)
    assert db.txn_query().value[0].created_at is not None


# --- labels declared "archive": true in source.json ---

def _cfg_with_labels(labels, key_label="customer_id", name="CRM"):
    all_labels = {key_label: LabelConfig(name=key_label)}
    all_labels.update({lb.name: lb for lb in labels})
    return SourceConfig(name=name, key_label=key_label, labels=all_labels)


def test_load_archive_flagged_label_goes_straight_to_archive(db):
    cfg = _cfg_with_labels([LabelConfig(name="internal_note", archive=True)])
    data = {"customer_id": ["1"], "internal_note": ["x"]}
    svc_load.load(db, data, cfg, _TS)

    assert db.txn_query().value == []                      # nothing active
    assert len(db.txn_query(include_archive=True).value) == 1


def test_load_only_flagged_label_is_archived_others_stay_active(db):
    cfg = _cfg_with_labels([LabelConfig(name="internal_note", archive=True)])
    data = {"customer_id": ["1"], "email": ["a@b.com"], "internal_note": ["x"]}
    svc_load.load(db, data, cfg, _TS)

    active = db.txn_query().value
    assert len(active) == 1
    assert db.lb_get(active[0].lb).value.name == "email"

    all_txns = db.txn_query(include_archive=True).value
    assert len(all_txns) == 2


def test_load_undeclared_label_is_not_archived(db):
    # no "labels" entry at all for "email" -- today's permissive on-the-fly behaviour
    cfg = _cfg()
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    svc_load.load(db, data, cfg, _TS)

    assert len(db.txn_query().value) == 1


def test_load_archive_flag_considers_archived_history_for_act_detection(db):
    """PATCH/POST detection must still work when the label is always archived."""
    cfg = _cfg_with_labels([LabelConfig(name="internal_note", archive=True)])
    svc_load.load(db, {"customer_id": ["1"], "internal_note": ["x"]}, cfg, _TS)
    svc_load.load(db, {"customer_id": ["1"], "internal_note": ["y"]}, cfg, _TS + 1)

    txns = sorted(db.txn_query(include_archive=True).value, key=lambda t: t.cnt)
    assert txns[0].act == db.act_intern(Act.PATCH).value
    assert txns[1].act == db.act_intern(Act.POST).value


# --- ошибки валидации ---

def test_load_validation_error_no_key_label(db):
    data = {"wrong_col": ["1"]}
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Err)
    assert isinstance(result.error, ValidationError)


def test_load_validation_error_propagates_no_transactions(db):
    data = {"wrong_col": ["1"]}
    svc_load.load(db, data, _cfg(), _TS)
    assert db.txn_query().value == []


# --- load_file ---

def test_load_file_valid(db, tmp_path):
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    f = tmp_path / "data.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    result = svc_load.load_file(db, f, _cfg(), _TS)
    assert isinstance(result, Ok)
    assert result.value == 1


def test_load_file_not_found(db, tmp_path):
    result = svc_load.load_file(db, tmp_path / "missing.json", _cfg(), _TS)
    assert isinstance(result, Err)


def test_load_file_invalid_json(db, tmp_path):
    f = tmp_path / "bad.json"
    f.write_text("not valid json {{", encoding="utf-8")
    result = svc_load.load_file(db, f, _cfg(), _TS)
    assert isinstance(result, Err)


# --- diff format: sparse per-cell JSON list, auto-detected by shape ----------

def test_load_dispatches_dict_to_full_format(db):
    data = {"customer_id": ["1"], "email": ["a@b.com"]}
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Ok)
    assert result.value == 1


def test_load_diff_one_record(db):
    data = [{"id": "1", "lb": "email", "val": "a@b.com"}]
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Ok)
    assert result.value == 1
    txn = db.txn_query().value[0]
    assert db.lb_get(txn.lb).value.name == "email"
    assert db.id_lookup("1").value == txn.id


def test_load_diff_multiple_records_different_cells(db):
    data = [
        {"id": "1", "lb": "email", "val": "a@b.com"},
        {"id": "2", "lb": "phone", "val": "+1"},
    ]
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Ok)
    assert result.value == 2


def test_load_diff_null_value_is_delete(db):
    data = [{"id": "1", "lb": "email", "val": None}]
    svc_load.load(db, data, _cfg(), _TS)
    txn = db.txn_query().value[0]
    assert txn.act == db.act_intern(Act.DELETE).value
    assert txn.val == ValId(0)


def test_load_diff_first_write_is_patch_then_post(db):
    svc_load.load(db, [{"id": "1", "lb": "email", "val": "a@b.com"}], _cfg(), _TS)
    svc_load.load(db, [{"id": "1", "lb": "email", "val": "b@b.com"}], _cfg(), _TS + 1)

    txns = sorted(db.txn_query().value, key=lambda t: t.cnt)
    assert txns[0].act == db.act_intern(Act.PATCH).value
    assert txns[1].act == db.act_intern(Act.POST).value


def test_load_diff_leaves_cells_outside_the_list_untouched(db):
    """The whole point of the sparse format: a cell not named in the diff list
    gets no new transaction at all, unlike the full format's row/column overhead
    (see README's documented limitation for export_diff.py)."""
    svc_load.load(db, {"customer_id": ["1"], "email": ["a@b.com"], "phone": ["+1"]}, _cfg(), _TS)
    before = sorted(db.txn_query().value, key=lambda t: t.cnt)
    phone_cnt_before = next(t.cnt for t in before if db.lb_get(t.lb).value.name == "phone")

    # only "email" changes -- "phone" must not be re-written with a fresh dt
    svc_load.load(db, [{"id": "1", "lb": "email", "val": "b@b.com"}], _cfg(), _TS + 100)

    after = db.txn_query().value
    phone_txns = [t for t in after if db.lb_get(t.lb).value.name == "phone"]
    assert len(phone_txns) == 1
    assert phone_txns[0].cnt == phone_cnt_before
    assert phone_txns[0].dt == _TS  # untouched: still the original load's dt, not _TS + 100


def test_load_diff_archive_flagged_label_goes_straight_to_archive(db):
    cfg = _cfg_with_labels([LabelConfig(name="internal_note", archive=True)])
    data = [{"id": "1", "lb": "internal_note", "val": "x"}]
    svc_load.load(db, data, cfg, _TS)

    assert db.txn_query().value == []
    assert len(db.txn_query(include_archive=True).value) == 1


def test_load_diff_validation_error_no_transactions(db):
    data = [{"id": "1", "val": "a@b.com"}]  # missing "lb"
    result = svc_load.load(db, data, _cfg(), _TS)
    assert isinstance(result, Err)
    assert isinstance(result.error, ValidationError)
    assert db.txn_query().value == []


def test_load_diff_same_id_repeated_across_labels_shares_intern(db):
    data = [
        {"id": "1", "lb": "email", "val": "a@b.com"},
        {"id": "1", "lb": "phone", "val": "+1"},
    ]
    svc_load.load(db, data, _cfg(), _TS)
    id1 = db.id_lookup("1").value
    txns = db.txn_query().value
    assert all(t.id == id1 for t in txns)
    assert len(txns) == 2
