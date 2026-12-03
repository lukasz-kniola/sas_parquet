from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pyreadstat
import pytest

from sas_parquet import parquet_to_sas, sas_to_parquet


def _write_rich_sas7bdat(path: Path) -> Path:
    df = pl.DataFrame(
        {
            "id": [1.0, 2.0, None],
            "visit_dt": [datetime.date(2024, 1, 15), datetime.date(2024, 6, 30), None],
            "created_at": [
                datetime.datetime(2024, 1, 15, 10, 30, 45),
                None,
                datetime.datetime(2025, 12, 1, 23, 59, 59),
            ],
            "visit_tm": [datetime.time(8, 15, 0), datetime.time(16, 45, 30), None],
            "comment": ["zażółć", "ok", None],
        }
    )
    pyreadstat.write_sas7bdat(
        df,
        path,
        file_label="Study Demographics",
        table_name="DEMO",
        column_labels={
            "id": "Subject Identifier",
            "visit_dt": "Visit Date",
            "created_at": "Created Timestamp",
            "visit_tm": "Visit Time",
            "comment": "Comment Text",
        },
        variable_format={
            "id": "BEST12.",
            "visit_dt": "YYMMDD10.",
            "created_at": "DATETIME20.",
            "visit_tm": "TIME8.",
        },
        variable_informat={
            "visit_dt": "YYMMDD10.",
        },
    )
    return path


def test_sas7bdat_parquet_sas7bdat_full_round_trip(tmp_path: Path):
    src_sas = _write_rich_sas7bdat(tmp_path / "demo.sas7bdat")
    parquet_path = sas_to_parquet(src_sas)

    rebuilt_sas = parquet_to_sas(parquet_path, tmp_path / "demo_rebuilt.sas7bdat")
    assert rebuilt_sas.exists()

    data, meta = pyreadstat.read_sas7bdat(rebuilt_sas, output_format="dict")
    assert meta.table_name == "DEMO"
    assert meta.file_label == "Study Demographics"
    assert meta.column_names_to_labels == {
        "id": "Subject Identifier",
        "visit_dt": "Visit Date",
        "created_at": "Created Timestamp",
        "visit_tm": "Visit Time",
        "comment": "Comment Text",
    }
    assert meta.original_variable_types["id"] == "BEST12."
    assert meta.original_variable_types["visit_dt"] == "YYMMDD10."
    assert meta.original_variable_types["created_at"] == "DATETIME20."
    assert meta.original_variable_types["visit_tm"] == "TIME8."
    assert meta.original_variable_informats["visit_dt"] == "YYMMDD10."
    assert meta.readstat_variable_types == {
        "id": "double",
        "visit_dt": "double",
        "created_at": "double",
        "visit_tm": "double",
        "comment": "string",
    }
    assert meta.variable_storage_width["comment"] == len("zażółć".encode("utf-8"))

    assert data["id"] == [1.0, 2.0, None]
    assert data["visit_dt"] == [datetime.date(2024, 1, 15), datetime.date(2024, 6, 30), None]
    assert data["created_at"] == [
        datetime.datetime(2024, 1, 15, 10, 30, 45),
        None,
        datetime.datetime(2025, 12, 1, 23, 59, 59),
    ]
    assert data["visit_tm"] == [datetime.time(8, 15, 0), datetime.time(16, 45, 30), None]
    assert data["comment"] == ["zażółć", "ok", ""]


def test_xpt_parquet_xpt_round_trip_with_custom_formats_and_length(tmp_path: Path):
    src_xpt = tmp_path / "visits.xpt"
    df = pl.DataFrame(
        {
            "month_yr": [datetime.date(2024, 3, 1), None],
            "short_txt": ["abc", "xy"],
        }
    )
    pyreadstat.write_xport(
        df,
        src_xpt,
        table_name="VISITS",
        file_label="Monthly Visits",
        column_labels={"month_yr": "Month Year", "short_txt": "Short Text"},
        variable_format={"month_yr": "MONYY7."},
    )

    parquet_path = sas_to_parquet(src_xpt)

    # Simulate larger declared byte length in SAS metadata (e.g., $20.) while values are short.
    table = pq.read_table(parquet_path)
    idx = table.schema.get_field_index("short_txt")
    old_field = table.schema.field(idx)
    new_meta = dict(old_field.metadata or {})
    new_meta[b"sas:length"] = b"20"
    new_schema = table.schema.set(idx, old_field.with_metadata(new_meta))
    patched_pq = tmp_path / "visits_patched.parquet"
    pq.write_table(table.cast(new_schema), patched_pq)

    rebuilt_xpt = parquet_to_sas(patched_pq, tmp_path / "visits_rebuilt.xpt")
    data, meta = pyreadstat.read_xport(
        rebuilt_xpt, extra_date_formats=["MONYY"], output_format="dict"
    )

    assert meta.table_name == "VISITS"
    assert meta.file_label == "Monthly Visits"
    assert meta.column_names_to_labels == {
        "month_yr": "Month Year",
        "short_txt": "Short Text",
    }
    assert meta.original_variable_types["month_yr"] == "MONYY7."
    assert meta.variable_storage_width["short_txt"] == 20
    assert data["month_yr"] == [datetime.date(2024, 3, 1), None]
    assert data["short_txt"] == ["abc", "xy"]


def test_plain_parquet_without_sas_metadata_applies_temporal_formats(tmp_path: Path):
    pq_path = tmp_path / "plain.parquet"
    table = pa.table(
        {
            "d": pa.array([datetime.date(2024, 5, 1), None], type=pa.date32()),
            "dt_utc": pa.array(
                [datetime.datetime(2024, 5, 1, 14, 0, 0, tzinfo=datetime.timezone.utc), None],
                type=pa.timestamp("us", tz="UTC"),
            ),
            "t": pa.array([datetime.time(9, 30, 15), None], type=pa.time64("us")),
            "flag": pa.array([True, False], type=pa.bool_()),
            "txt": pa.array(["hello", None], type=pa.string()),
        }
    )
    pq.write_table(table, pq_path)

    sas_path = parquet_to_sas(pq_path)
    assert sas_path == tmp_path / "plain.sas7bdat"

    data, meta = pyreadstat.read_sas7bdat(sas_path, output_format="dict")
    assert meta.original_variable_types["d"] == "DATE9."
    assert meta.original_variable_types["dt_utc"] == "DATETIME20."
    assert meta.original_variable_types["t"] == "TIME8."
    assert data["d"] == [datetime.date(2024, 5, 1), None]
    assert data["dt_utc"] == [datetime.datetime(2024, 5, 1, 14, 0, 0), None]
    assert data["t"] == [datetime.time(9, 30, 15), None]
    assert data["flag"] == [1.0, 0.0]
    assert data["txt"] == ["hello", ""]


def test_all_null_columns_respect_sas_type_metadata_and_field_keys_only(tmp_path: Path):
    pq_path = tmp_path / "nulls.parquet"
    schema = pa.schema(
        [
            pa.field("all_null_num", pa.null(), metadata={b"sas:type": b"num", b"sas:label": b"Num Null"}),
            pa.field(
                "all_null_char",
                pa.null(),
                metadata={b"sas:type": b"char", b"sas:label": b"Char Null", b"sas:length": b"12"},
            ),
        ],
        metadata={b"sas:dataset_name": b"NULLTEST", b"sas:dataset_label": b"Null Types"},
    )
    table = pa.table(
        {
            "all_null_num": pa.array([None, None], type=pa.null()),
            "all_null_char": pa.array([None, None], type=pa.null()),
        },
        schema=schema,
    )
    pq.write_table(table, pq_path)

    sas_path = parquet_to_sas(pq_path)
    data, meta = pyreadstat.read_sas7bdat(sas_path, output_format="dict")

    assert meta.table_name == "NULLTEST"
    assert meta.file_label == "Null Types"
    assert meta.readstat_variable_types == {"all_null_num": "double", "all_null_char": "string"}
    assert meta.variable_storage_width["all_null_char"] == 12
    assert data["all_null_num"] == [None, None]
    assert data["all_null_char"] == ["", ""]


def test_empty_parquet_round_trip_and_overrides(tmp_path: Path):
    src_sas = _write_rich_sas7bdat(tmp_path / "demo.sas7bdat")
    parquet_path = sas_to_parquet(src_sas)

    empty_table = pq.read_table(parquet_path).slice(0, 0)
    empty_pq = tmp_path / "empty.parquet"
    pq.write_table(empty_table, empty_pq)

    out_sas = parquet_to_sas(
        empty_pq,
        tmp_path / "empty_out.sas7bdat",
        columns=["id", "visit_dt", "comment"],
        dataset_name="CUSTOM",
        dataset_label="Custom Label",
    )
    data, meta = pyreadstat.read_sas7bdat(out_sas, output_format="dict")

    assert meta.table_name == "CUSTOM"
    assert meta.file_label == "Custom Label"
    assert meta.column_names == ["id", "visit_dt", "comment"]
    assert meta.original_variable_types["visit_dt"] == "YYMMDD10."
    assert meta.readstat_variable_types == {"id": "double", "visit_dt": "double", "comment": "string"}
    assert all(len(col) == 0 for col in data.values())


def test_parquet_to_sas_validation_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        parquet_to_sas(tmp_path / "missing.parquet")

    pq_path = tmp_path / "ok.parquet"
    pq.write_table(pa.table({"x": [1.0]}), pq_path)

    with pytest.raises(ValueError, match="Unsupported SAS output extension"):
        parquet_to_sas(pq_path, tmp_path / "out.csv")
