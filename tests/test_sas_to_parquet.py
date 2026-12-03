from __future__ import annotations

import datetime
import json
from pathlib import Path

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pyreadstat
import pytest

from sas_parquet import read_parquet_sas_metadata, sas_to_parquet


def _create_sample_xpt(path: Path) -> Path:
    df = pl.DataFrame(
        {
            "id": [1, 2, 3],
            "visit_date": [datetime.date(2024, 1, 15), datetime.date(2024, 6, 30), None],
            "month_yr": [datetime.date(2024, 3, 1), None, datetime.date(2025, 12, 1)],
            "created_at": [
                datetime.datetime(2024, 1, 15, 10, 30, 45),
                None,
                datetime.datetime(2025, 12, 1, 23, 59, 59),
            ],
            "visit_time": [datetime.time(8, 15, 0), datetime.time(16, 45, 30), None],
            "notes": ["zażółć", "café", "plain"],
        }
    )
    pyreadstat.write_xport(
        df,
        path,
        file_label="Clinical Study Visits",
        table_name="VISITS",
        column_labels={
            "id": "Subject ID",
            "visit_date": "Visit Date",
            "month_yr": "Month and Year",
            "created_at": "Record Timestamp",
            "visit_time": "Visit Time",
            "notes": "Free-text Notes",
        },
        variable_format={
            "id": "BEST12.",
            "visit_date": "DATE9.",
            "month_yr": "MONYY7.",
            "created_at": "DATETIME20.",
            "visit_time": "TIME8.",
            "notes": "$20.",
        },
    )
    return path


def test_xpt_to_parquet_temporal_types_and_metadata(tmp_path: Path):
    src = _create_sample_xpt(tmp_path / "visits.xpt")

    dst = sas_to_parquet(src)

    assert dst == tmp_path / "visits.parquet"
    assert dst.exists()

    table = pq.read_table(dst)
    schema = table.schema

    assert schema.field("visit_date").type == pa.date32()
    assert schema.field("month_yr").type == pa.date32()
    assert schema.field("created_at").type == pa.timestamp("us")
    assert schema.field("visit_time").type == pa.time64("us")
    assert schema.field("notes").type == pa.string()

    assert table.column("visit_date").to_pylist() == [
        datetime.date(2024, 1, 15),
        datetime.date(2024, 6, 30),
        None,
    ]
    assert table.column("month_yr").to_pylist() == [
        datetime.date(2024, 3, 1),
        None,
        datetime.date(2025, 12, 1),
    ]
    assert table.column("created_at").to_pylist() == [
        datetime.datetime(2024, 1, 15, 10, 30, 45),
        None,
        datetime.datetime(2025, 12, 1, 23, 59, 59),
    ]
    assert table.column("visit_time").to_pylist() == [
        datetime.time(8, 15, 0),
        datetime.time(16, 45, 30),
        None,
    ]
    assert table.column("notes").to_pylist() == ["zażółć", "café", "plain"]

    # Schema-level metadata
    assert b"sas:source_format" not in schema.metadata
    assert b"sas:table_name" not in schema.metadata
    assert b"sas:file_label" not in schema.metadata
    assert schema.metadata[b"sas:dataset_name"] == b"VISITS"
    assert schema.metadata[b"sas:dataset_label"] == b"Clinical Study Visits"

    # Field-level metadata
    visit_meta = schema.field("visit_date").metadata
    assert visit_meta[b"sas:label"] == b"Visit Date"
    assert visit_meta[b"sas:format"] == b"DATE9."
    assert visit_meta[b"sas:length"] == b"8"
    assert visit_meta[b"sas:type"] == b"num"
    assert visit_meta[b"sas:readstat_type"] == b"double"
    assert b"sas:storage_width" not in visit_meta
    assert b"sas:display_width" not in visit_meta
    assert b"sas:alignment" not in visit_meta

    notes_meta = schema.field("notes").metadata
    assert notes_meta[b"sas:label"] == b"Free-text Notes"
    assert notes_meta[b"sas:type"] == b"char"
    assert int(notes_meta[b"sas:length"]) >= 8

    # Structured JSON metadata helper
    parsed_meta = read_parquet_sas_metadata(dst)
    assert "source_format" not in parsed_meta
    assert parsed_meta["dataset_name"] == "VISITS"
    assert parsed_meta["dataset_label"] == "Clinical Study Visits"
    assert parsed_meta["columns"]["month_yr"]["format"] == "MONYY7."
    assert parsed_meta["columns"]["month_yr"]["type"] == "num"
    assert parsed_meta["columns"]["notes"]["type"] == "char"
    assert parsed_meta["columns"]["notes"]["length"] >= 8
    assert "display_width" not in parsed_meta["columns"]["visit_date"]
    assert "alignment" not in parsed_meta["columns"]["visit_date"]
    assert "storage_width" not in parsed_meta["columns"]["visit_date"]
    assert parsed_meta["columns"]["created_at"]["label"] == "Record Timestamp"


@pytest.mark.parametrize("chunk_size", [1, 2, 3, 10, None])
def test_xpt_chunked_and_single_pass_produce_identical_output(tmp_path: Path, chunk_size: int | None):
    src = _create_sample_xpt(tmp_path / "visits.xpt")
    dst = tmp_path / f"out_{chunk_size}.parquet"

    sas_to_parquet(src, dst, chunk_size=chunk_size, compression="zstd")

    table = pq.read_table(dst)
    assert table.num_rows == 3
    assert table.column("id").to_pylist() == [1.0, 2.0, 3.0]
    assert table.column("visit_date").to_pylist() == [
        datetime.date(2024, 1, 15),
        datetime.date(2024, 6, 30),
        None,
    ]


def test_empty_dataset_preserves_temporal_schema_and_metadata(tmp_path: Path):
    empty_df = pl.DataFrame(
        {"d": [], "dt": [], "t": [], "s": []},
        schema={"d": pl.Date, "dt": pl.Datetime("us"), "t": pl.Time, "s": pl.String},
    )
    src = tmp_path / "empty.xpt"
    pyreadstat.write_xport(
        empty_df,
        src,
        table_name="EMPTY",
        file_label="Empty Table",
        column_labels={"d": "Date", "dt": "Datetime", "t": "Time", "s": "Text"},
        variable_format={"d": "DATE9.", "dt": "DATETIME20.", "t": "TIME8.", "s": "$10."},
    )

    dst = sas_to_parquet(src)
    table = pq.read_table(dst)

    assert table.num_rows == 0
    assert table.schema.field("d").type == pa.date32()
    assert table.schema.field("dt").type == pa.timestamp("us")
    assert table.schema.field("t").type == pa.time64("us")
    assert table.schema.field("s").type == pa.string()
    assert table.schema.metadata[b"sas:dataset_name"] == b"EMPTY"
    assert table.schema.field("d").metadata[b"sas:label"] == b"Date"


def test_cp1252_and_latin1_encoding_auto_fallback(tmp_path: Path):
    df = pl.DataFrame({"txt": ["café"]})
    base_xpt = tmp_path / "base.xpt"
    pyreadstat.write_xport(df, base_xpt)
    raw = base_xpt.read_bytes()

    # Valid CP1252 byte 0xe9 ('é') + space to preserve fixed 80-byte record alignment.
    cp1252_xpt = tmp_path / "cp1252.xpt"
    cp1252_xpt.write_bytes(raw.replace("café".encode("utf-8"), b"caf\xe9 "))

    cp1252_pq = sas_to_parquet(cp1252_xpt)
    assert pq.read_table(cp1252_pq).column("txt").to_pylist() == ["café"]
    assert read_parquet_sas_metadata(cp1252_pq)["effective_encoding"] == "CP1252"

    # Byte 0x81 is undefined in CP1252 and UTF-8, requiring LATIN1 fallback.
    latin1_xpt = tmp_path / "latin1.xpt"
    latin1_xpt.write_bytes(raw.replace("café".encode("utf-8"), b"caf\x81 "))

    latin1_pq = sas_to_parquet(latin1_xpt)
    assert pq.read_table(latin1_pq).column("txt").to_pylist() == ["caf\x81"]
    assert read_parquet_sas_metadata(latin1_pq)["effective_encoding"] == "LATIN1"


def test_midstream_encoding_fallback_across_chunks(tmp_path: Path):
    df = pl.DataFrame({"txt": ["ascii_row", "café"]})
    base_xpt = tmp_path / "mid.xpt"
    pyreadstat.write_xport(df, base_xpt)
    raw = base_xpt.read_bytes()

    patched_xpt = tmp_path / "mid_cp1252.xpt"
    patched_xpt.write_bytes(raw.replace("café".encode("utf-8"), b"caf\xe9 "))

    # Chunk 1 ("ascii_row") decodes as UTF-8, chunk 2 ("caf\xe9") triggers CP1252 restart.
    dst = sas_to_parquet(patched_xpt, chunk_size=1)
    assert pq.read_table(dst).column("txt").to_pylist() == ["ascii_row", "café"]


def test_truncated_utf8_with_replace_preserves_valid_utf8(tmp_path: Path):
    df = pl.DataFrame({"txt": ["zażółć", "ok"]})
    base_xpt = tmp_path / "utf8.xpt"
    pyreadstat.write_xport(df, base_xpt)
    raw = base_xpt.read_bytes()

    # Chop final byte of 'ć' (0xc4 0x87 -> 0xc4 + space) simulating SAS byte-length truncation.
    broken_xpt = tmp_path / "broken_utf8.xpt"
    broken_xpt.write_bytes(
        raw.replace("zażółć".encode("utf-8"), "zażół".encode("utf-8") + b"\xc4 ")
    )

    dst = sas_to_parquet(broken_xpt, encoding="utf-8", encoding_errors="replace")
    assert pq.read_table(dst).column("txt").to_pylist() == ["zażół\ufffd", "ok"]


def test_column_subset_and_custom_output_path(tmp_path: Path):
    src = _create_sample_xpt(tmp_path / "visits.xpt")
    dst = tmp_path / "nested" / "subset.parquet"

    out = sas_to_parquet(src, dst, columns=["id", "visit_date"])

    assert out == dst
    table = pq.read_table(dst)
    assert table.column_names == ["id", "visit_date"]


def test_overflow_temporal_values_fallback_to_arrow_numeric_conversion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    src = tmp_path / "overflow.xpt"
    _create_sample_xpt(src)

    real_read_xport = pyreadstat.read_xport

    def fake_read_xport(path, **kwargs):
        if not kwargs.get("disable_datetime_conversion", False):
            raise OverflowError("date value out of range")
        return real_read_xport(path, **kwargs)

    monkeypatch.setattr(pyreadstat, "read_xport", fake_read_xport)

    dst = sas_to_parquet(src)
    table = pq.read_table(dst)

    assert table.schema.field("visit_date").type == pa.date32()
    assert table.schema.field("created_at").type == pa.timestamp("us")
    assert table.schema.field("visit_time").type == pa.time64("us")
    assert table.column("visit_date").to_pylist() == [
        datetime.date(2024, 1, 15),
        datetime.date(2024, 6, 30),
        None,
    ]
    assert table.column("created_at").to_pylist() == [
        datetime.datetime(2024, 1, 15, 10, 30, 45),
        None,
        datetime.datetime(2025, 12, 1, 23, 59, 59),
    ]
    assert table.column("visit_time").to_pylist() == [
        datetime.time(8, 15, 0),
        datetime.time(16, 45, 30),
        None,
    ]


def test_sas7bdat_dispatch_and_metadata(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    sas_file = tmp_path / "patients.sas7bdat"
    sas_file.write_bytes(b"placeholder")
    cat_file = tmp_path / "formats.sas7bcat"
    cat_file.write_bytes(b"placeholder")

    captured_kwargs: list[dict] = []

    def fake_read_sas7bdat(path, **kwargs):
        captured_kwargs.append({"path": Path(path), **kwargs})
        meta = pyreadstat.metadata_container(
            column_names=["subjid", "dob", "sex"],
            column_labels=["Subject", "Birth Date", "Sex"],
            column_names_to_labels={
                "subjid": "Subject",
                "dob": "Birth Date",
                "sex": "Sex",
            },
            file_encoding="WINDOWS-1252",
            file_label="Patient Demographics",
            table_name="PATIENTS",
            number_columns=3,
            number_rows=2,
            original_variable_types={"subjid": "8.", "dob": "DATE9.", "sex": "SEXFMT."},
            original_variable_informats={"dob": "DATE9."},
            readstat_variable_types={"subjid": "double", "dob": "double", "sex": "string"},
            variable_storage_width={"subjid": 8, "dob": 8, "sex": 10},
            variable_display_width={"subjid": 8, "dob": 9, "sex": 10},
            variable_alignment={"subjid": "right", "dob": "right", "sex": "left"},
            variable_value_labels={"sex": {"M": "Male", "F": "Female"}},
            notes=["Extracted from clinical DB"],
            creation_time=datetime.datetime(2024, 5, 1, 12, 0, 0),
        )
        data = {
            "subjid": [101.0, 102.0],
            "dob": [datetime.date(1990, 2, 3), datetime.date(1985, 11, 20)],
            "sex": ["Female", "Male"],
        }
        return data, meta

    monkeypatch.setattr(pyreadstat, "read_sas7bdat", fake_read_sas7bdat)

    dst = sas_to_parquet(sas_file, catalog_file=cat_file)

    assert len(captured_kwargs) == 1
    assert captured_kwargs[0]["catalog_file"] == cat_file
    assert captured_kwargs[0]["output_format"] == "dict"

    table = pq.read_table(dst)
    assert table.schema.field("dob").type == pa.date32()
    assert b"sas:source_format" not in table.schema.metadata
    assert table.schema.metadata[b"sas:dataset_name"] == b"PATIENTS"
    assert table.schema.metadata[b"sas:dataset_label"] == b"Patient Demographics"
    assert table.schema.metadata[b"sas:file_encoding"] == b"WINDOWS-1252"
    assert table.schema.metadata[b"sas:notes"] == json.dumps(
        ["Extracted from clinical DB"]
    ).encode("utf-8")
    assert table.schema.field("dob").metadata[b"sas:type"] == b"num"
    assert table.schema.field("dob").metadata[b"sas:length"] == b"8"
    assert table.schema.field("sex").metadata[b"sas:type"] == b"char"
    assert b"sas:display_width" not in table.schema.field("dob").metadata
    assert b"sas:alignment" not in table.schema.field("sex").metadata
    assert json.loads(table.schema.field("sex").metadata[b"sas:value_labels"]) == {
        "M": "Male",
        "F": "Female",
    }

    parsed = read_parquet_sas_metadata(dst)
    assert parsed["creation_time"] == "2024-05-01T12:00:00"
    assert parsed["columns"]["dob"]["informat"] == "DATE9."
    assert parsed["columns"]["dob"]["type"] == "num"
    assert parsed["columns"]["dob"]["length"] == 8
    assert parsed["columns"]["sex"]["type"] == "char"
    assert "alignment" not in parsed["columns"]["sex"]


def test_sas_to_parquet_validation_errors(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        sas_to_parquet(tmp_path / "missing.sas7bdat")

    bad_ext = tmp_path / "data.csv"
    bad_ext.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError, match="Unsupported SAS file extension"):
        sas_to_parquet(bad_ext)

    xpt_file = _create_sample_xpt(tmp_path / "visits.xpt")
    cat_file = tmp_path / "formats.sas7bcat"
    cat_file.write_bytes(b"placeholder")
    with pytest.raises(ValueError, match="catalog_file is only supported"):
        sas_to_parquet(xpt_file, catalog_file=cat_file)

    sas_file = tmp_path / "patients.sas7bdat"
    sas_file.write_bytes(b"placeholder")
    with pytest.raises(FileNotFoundError, match="catalog file"):
        sas_to_parquet(sas_file, catalog_file=tmp_path / "missing.sas7bcat")

    with pytest.raises(ValueError, match="chunk_size"):
        sas_to_parquet(xpt_file, chunk_size=-1)
