from src.config.models import LabelConfig, SourceConfig
from src.domain.errors import ValidationError
from src.domain.result import Err, Ok
from src.service import validate


def _cfg(key_label="id"):
    return SourceConfig(
        name="S", key_label=key_label,
        labels={key_label: LabelConfig(name=key_label)},
    )


def test_validate_table_valid():
    data = {"id": ["1", "2"], "email": ["a@b.com", "c@d.com"]}
    assert isinstance(validate.validate_table(data, _cfg()), Ok)


def test_validate_table_key_label_only():
    data = {"id": ["1", "2"]}
    assert isinstance(validate.validate_table(data, _cfg()), Ok)


def test_validate_table_empty_rows():
    data = {"id": [], "email": []}
    assert isinstance(validate.validate_table(data, _cfg()), Ok)


def test_validate_table_null_value_in_non_key_column_is_allowed():
    data = {"id": ["1"], "email": [None]}
    assert isinstance(validate.validate_table(data, _cfg()), Ok)


def test_validate_table_not_dict():
    result = validate.validate_table(["not", "a", "dict"], _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "data"


def test_validate_table_missing_key_label():
    data = {"email": ["a@b.com"]}
    result = validate.validate_table(data, _cfg("id"))
    assert isinstance(result, Err)
    assert result.error.field == "id"


def test_validate_table_unequal_column_lengths():
    data = {"id": ["1", "2"], "email": ["a@b.com"]}
    result = validate.validate_table(data, _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "columns"


def test_validate_table_null_in_key_label():
    data = {"id": ["1", None, "3"], "email": ["a", "b", "c"]}
    result = validate.validate_table(data, _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "id"


def test_validate_table_column_not_a_list():
    data = {"id": "not_a_list", "email": ["a"]}
    result = validate.validate_table(data, _cfg())
    assert isinstance(result, Err)
    assert isinstance(result.error, ValidationError)


def test_validate_table_duplicate_key_values():
    data = {"id": ["1", "2", "1"], "email": ["a", "b", "c"]}
    result = validate.validate_table(data, _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "id"


def test_validate_table_duplicate_int_key_values():
    data = {"id": [1, 2, 1], "email": ["a", "b", "c"]}
    result = validate.validate_table(data, _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "id"


def test_validate_table_unique_key_values_ok():
    data = {"id": ["1", "2", "3"], "email": ["a", "b", "c"]}
    assert isinstance(validate.validate_table(data, _cfg()), Ok)


# --- validate_diff: sparse per-cell format ------------------------------------

def test_validate_diff_valid():
    data = [{"id": "1", "lb": "email", "val": "a@b.com"}]
    assert isinstance(validate.validate_diff(data, _cfg()), Ok)


def test_validate_diff_empty_list_ok():
    assert isinstance(validate.validate_diff([], _cfg()), Ok)


def test_validate_diff_null_val_is_ok():
    data = [{"id": "1", "lb": "email", "val": None}]
    assert isinstance(validate.validate_diff(data, _cfg()), Ok)


def test_validate_diff_not_a_list():
    result = validate.validate_diff({"id": ["1"]}, _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "data"


def test_validate_diff_record_not_a_dict():
    result = validate.validate_diff(["not-a-dict"], _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "data"


def test_validate_diff_missing_id():
    data = [{"lb": "email", "val": "a@b.com"}]
    result = validate.validate_diff(data, _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "id"


def test_validate_diff_missing_lb():
    data = [{"id": "1", "val": "a@b.com"}]
    result = validate.validate_diff(data, _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "lb"


def test_validate_diff_missing_val_key():
    data = [{"id": "1", "lb": "email"}]
    result = validate.validate_diff(data, _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "val"


def test_validate_diff_lb_equal_to_key_label_rejected():
    data = [{"id": "1", "lb": "id", "val": "1"}]
    result = validate.validate_diff(data, _cfg("id"))
    assert isinstance(result, Err)
    assert result.error.field == "lb"


def test_validate_diff_duplicate_id_lb_pair_rejected():
    data = [
        {"id": "1", "lb": "email", "val": "a@b.com"},
        {"id": "1", "lb": "email", "val": "c@d.com"},
    ]
    result = validate.validate_diff(data, _cfg())
    assert isinstance(result, Err)
    assert result.error.field == "lb"


def test_validate_diff_same_id_different_lb_is_ok():
    data = [
        {"id": "1", "lb": "email", "val": "a@b.com"},
        {"id": "1", "lb": "phone", "val": "+1"},
    ]
    assert isinstance(validate.validate_diff(data, _cfg()), Ok)


def test_validate_diff_same_lb_different_id_is_ok():
    data = [
        {"id": "1", "lb": "email", "val": "a@b.com"},
        {"id": "2", "lb": "email", "val": "c@d.com"},
    ]
    assert isinstance(validate.validate_diff(data, _cfg()), Ok)
