from __future__ import annotations

import datetime
import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import pyreadstat

# SAS epoch (1960-01-01) offset from Unix epoch (1970-01-01) in days and seconds.
_SAS_EPOCH_OFFSET_DAYS = (datetime.date(1960, 1, 1) - datetime.date(1970, 1, 1)).days
_SECONDS_PER_DAY = 86_400

DEFAULT_EXTRA_DATE_FORMATS: tuple[str, ...] = (
    "MONYY",
    "YYMMN",
    "YYMM",
    "MMYY",
    "JULIAN",
    "WORDDATE",
    "WORDDATX",
    "WEEKDATX",
    "YYQ",
    "YYQC",
    "YYQR",
)
DEFAULT_EXTRA_DATETIME_FORMATS: tuple[str, ...] = ()
DEFAULT_EXTRA_TIME_FORMATS: tuple[str, ...] = (
    "HOUR",
    "MMSS",
)
DEFAULT_FALLBACK_ENCODINGS: tuple[str, ...] = ("CP1252", "LATIN1")

# Base format prefixes recognized by ReadStat or DEFAULT_EXTRA_* for fallback inference
# when a temporal column contains only nulls or overflows Python datetime limits.
_KNOWN_DATE_FORMAT_PREFIXES: tuple[str, ...] = (
    "DATE",
    "YYMMDD",
    "DDMMYY",
    "MMDDYY",
    "WEEKDATE",
    "B8601DA",
    "E8601DA",
    "MONYY",
    "YYMMN",
    "YYMM",
    "MMYY",
    "JULIAN",
    "WORDDATE",
    "WORDDATX",
    "WEEKDATX",
    "YYQ",
    "YYQC",
    "YYQR",
)
_KNOWN_DATETIME_FORMAT_PREFIXES: tuple[str, ...] = (
    "DATETIME",
    "MDYAMPM",
    "B8601DT",
    "E8601DT",
    "DATEAMPM",
)
_KNOWN_TIME_FORMAT_PREFIXES: tuple[str, ...] = (
    "TIME",
    "TOD",
    "HHMM",
    "B8601TM",
    "E8601TM",
    "TIMEAMPM",
    "HOUR",
    "MMSS",
)
_UTF8_ENCODING_NAMES = {"UTF-8", "UTF8", "UTF_8"}


def _json_default(value: Any) -> Any:
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if hasattr(value, "__dict__"):
        return value.__dict__
    return str(value)


def _is_utf8_name(encoding: str | None) -> bool:
    return encoding is not None and encoding.strip().upper() in _UTF8_ENCODING_NAMES


def _is_encoding_error(exc: Exception) -> bool:
    if isinstance(exc, UnicodeDecodeError):
        return True
    if isinstance(exc, pyreadstat.ReadstatError):
        msg = str(exc).lower()
        return "encoding" in msg or "byte sequence" in msg or "decode" in msg
    return False


def _normalize_format_base(sas_format: str | None) -> str:
    if not sas_format:
        return ""
    # Strip trailing precision/width (e.g., "DATE9." -> "DATE", "DATETIME22.3" -> "DATETIME").
    base = sas_format.strip().upper().rstrip(".")
    base = base.split(".", 1)[0]
    return base.rstrip("0123456789")


def _infer_temporal_kind(
    sas_format: str | None,
    extra_date_bases: set[str],
    extra_datetime_bases: set[str],
    extra_time_bases: set[str],
) -> Literal["date", "datetime", "time"] | None:
    base = _normalize_format_base(sas_format)
    if not base:
        return None
    if base in extra_datetime_bases or base in _KNOWN_DATETIME_FORMAT_PREFIXES:
        return "datetime"
    if base in extra_date_bases or base in _KNOWN_DATE_FORMAT_PREFIXES:
        return "date"
    if base in extra_time_bases or base in _KNOWN_TIME_FORMAT_PREFIXES:
        return "time"
    return None


def _redecode_latin1_str(value: str, target_encoding: str, errors: str) -> str:
    return value.encode("latin1").decode(target_encoding, errors=errors)


def _redecode_metadata(
    meta: pyreadstat.metadata_container,
    target_encoding: str,
    errors: str,
) -> None:
    """Re-decode string fields on ``meta`` that were read using LATIN1 byte passthrough."""
    if meta.file_label is not None:
        meta.file_label = _redecode_latin1_str(meta.file_label, target_encoding, errors)
    if meta.table_name is not None:
        meta.table_name = _redecode_latin1_str(meta.table_name, target_encoding, errors)
    meta.notes = [_redecode_latin1_str(note, target_encoding, errors) for note in meta.notes]
    meta.column_labels = [
        _redecode_latin1_str(lbl, target_encoding, errors) if lbl is not None else None
        for lbl in meta.column_labels
    ]
    meta.column_names_to_labels = {
        name: (_redecode_latin1_str(lbl, target_encoding, errors) if lbl is not None else None)
        for name, lbl in meta.column_names_to_labels.items()
    }
    meta.variable_value_labels = {
        col: {
            k: _redecode_latin1_str(v, target_encoding, errors)
            for k, v in mapping.items()
        }
        for col, mapping in meta.variable_value_labels.items()
    }


def _redecode_dict_data(
    data: dict[str, list[Any]],
    meta: pyreadstat.metadata_container,
    target_encoding: str,
    errors: str,
) -> dict[str, list[Any]]:
    string_cols = {
        col for col, rtype in meta.readstat_variable_types.items() if rtype == "string"
    }
    for col in string_cols:
        if col in data:
            data[col] = [
                _redecode_latin1_str(v, target_encoding, errors) if isinstance(v, str) else v
                for v in data[col]
            ]
    return data


def _convert_numeric_temporal_column(
    values: list[Any],
    kind: Literal["date", "datetime", "time"],
) -> pa.Array:
    """Convert raw SAS numeric temporal offsets into a PyArrow temporal array."""
    arr = pa.array(values, type=pa.float64(), from_pandas=True)
    if kind == "date":
        unix_days = pc.cast(pc.round(pc.add(arr, _SAS_EPOCH_OFFSET_DAYS)), pa.int32())
        return pc.cast(unix_days, pa.date32())
    if kind == "datetime":
        offset_seconds = _SAS_EPOCH_OFFSET_DAYS * _SECONDS_PER_DAY
        unix_us = pc.cast(
            pc.round(pc.multiply(pc.add(arr, offset_seconds), 1_000_000.0)),
            pa.int64(),
        )
        return pc.cast(unix_us, pa.timestamp("us"))
    # kind == "time"
    time_us = pc.cast(pc.round(pc.multiply(arr, 1_000_000.0)), pa.int64())
    return pc.cast(time_us, pa.time64("us"))


def _infer_arrow_type(
    col: str,
    values: Sequence[Any],
    meta: pyreadstat.metadata_container,
    extra_date_bases: set[str],
    extra_datetime_bases: set[str],
    extra_time_bases: set[str],
) -> pa.DataType:
    for item in values:
        if item is None:
            continue
        # Check datetime before date because datetime is a subclass of date in Python.
        if isinstance(item, datetime.datetime):
            return pa.timestamp("us")
        if isinstance(item, datetime.date):
            return pa.date32()
        if isinstance(item, datetime.time):
            return pa.time64("us")
        if isinstance(item, str):
            return pa.string()
        if isinstance(item, bool):
            return pa.bool_()
        if isinstance(item, int):
            return pa.int64()
        if isinstance(item, float):
            return pa.float64()

    # Fallback to SAS metadata when all values in the first chunk are null (or empty file).
    temporal_kind = _infer_temporal_kind(
        meta.original_variable_types.get(col),
        extra_date_bases,
        extra_datetime_bases,
        extra_time_bases,
    )
    if temporal_kind == "datetime":
        return pa.timestamp("us")
    if temporal_kind == "date":
        return pa.date32()
    if temporal_kind == "time":
        return pa.time64("us")
    if meta.readstat_variable_types.get(col) == "string":
        return pa.string()
    return pa.float64()


def _sas_column_type(readstat_type: str | None) -> Literal["char", "num"] | None:
    if readstat_type is None:
        return None
    if readstat_type == "string":
        return "char"
    return "num"


def build_parquet_metadata(
    meta: pyreadstat.metadata_container,
    *,
    effective_encoding: str | None,
) -> tuple[dict[bytes, bytes], dict[str, dict[bytes, bytes]]]:
    """Build Arrow schema-level and field-level metadata dictionaries from SAS metadata."""
    columns_doc: dict[str, dict[str, Any]] = {}
    field_metadata: dict[str, dict[bytes, bytes]] = {}

    for col in meta.column_names:
        label = meta.column_names_to_labels.get(col)
        sas_format = meta.original_variable_types.get(col)
        sas_informat = meta.original_variable_informats.get(col)
        readstat_type = meta.readstat_variable_types.get(col)
        sas_type = _sas_column_type(readstat_type)
        length = meta.variable_storage_width.get(col)
        measure = meta.variable_measure.get(col)
        value_labels = meta.variable_value_labels.get(col)
        missing_ranges = meta.missing_ranges.get(col)

        col_doc: dict[str, Any] = {}
        col_meta_bytes: dict[bytes, bytes] = {}

        if label:
            col_doc["label"] = label
            col_meta_bytes[b"sas:label"] = label.encode("utf-8")
        if sas_format:
            col_doc["format"] = sas_format
            col_meta_bytes[b"sas:format"] = sas_format.encode("utf-8")
        if sas_informat:
            col_doc["informat"] = sas_informat
            col_meta_bytes[b"sas:informat"] = sas_informat.encode("utf-8")
        if sas_type:
            col_doc["type"] = sas_type
            col_meta_bytes[b"sas:type"] = sas_type.encode("utf-8")
        if readstat_type:
            col_doc["readstat_type"] = readstat_type
            col_meta_bytes[b"sas:readstat_type"] = readstat_type.encode("utf-8")
        if length is not None:
            col_doc["length"] = length
            col_meta_bytes[b"sas:length"] = str(length).encode("utf-8")
        if measure and measure != "unknown":
            col_doc["measure"] = measure
            col_meta_bytes[b"sas:measure"] = measure.encode("utf-8")
        if value_labels:
            col_doc["value_labels"] = value_labels
            col_meta_bytes[b"sas:value_labels"] = json.dumps(
                value_labels, default=_json_default
            ).encode("utf-8")
        if missing_ranges:
            col_doc["missing_ranges"] = missing_ranges
            col_meta_bytes[b"sas:missing_ranges"] = json.dumps(
                missing_ranges, default=_json_default
            ).encode("utf-8")

        columns_doc[col] = col_doc
        if col_meta_bytes:
            field_metadata[col] = col_meta_bytes

    dataset_doc: dict[str, Any] = {
        "dataset_name": meta.table_name,
        "dataset_label": meta.file_label,
        "file_encoding": meta.file_encoding,
        "effective_encoding": effective_encoding,
        "creation_time": meta.creation_time.isoformat() if meta.creation_time else None,
        "modification_time": (
            meta.modification_time.isoformat() if meta.modification_time else None
        ),
        "number_columns": meta.number_columns,
        "number_rows": meta.number_rows,
        "notes": meta.notes,
        "columns": columns_doc,
    }

    schema_metadata: dict[bytes, bytes] = {
        b"sas:metadata": json.dumps(dataset_doc, default=_json_default).encode("utf-8"),
    }
    if meta.table_name:
        schema_metadata[b"sas:dataset_name"] = meta.table_name.encode("utf-8")
    if meta.file_label:
        schema_metadata[b"sas:dataset_label"] = meta.file_label.encode("utf-8")
    if meta.file_encoding:
        schema_metadata[b"sas:file_encoding"] = meta.file_encoding.encode("utf-8")
    if effective_encoding:
        schema_metadata[b"sas:effective_encoding"] = effective_encoding.encode("utf-8")
    if meta.creation_time:
        schema_metadata[b"sas:creation_time"] = meta.creation_time.isoformat().encode("utf-8")
    if meta.modification_time:
        schema_metadata[b"sas:modification_time"] = meta.modification_time.isoformat().encode(
            "utf-8"
        )
    if meta.notes:
        schema_metadata[b"sas:notes"] = json.dumps(meta.notes).encode("utf-8")

    return schema_metadata, field_metadata


def _build_arrow_schema(
    first_chunk: dict[str, list[Any]],
    meta: pyreadstat.metadata_container,
    *,
    effective_encoding: str | None,
    numeric_temporal_columns: dict[str, Literal["date", "datetime", "time"]],
    extra_date_bases: set[str],
    extra_datetime_bases: set[str],
    extra_time_bases: set[str],
) -> pa.Schema:
    schema_metadata, field_metadata = build_parquet_metadata(
        meta,
        effective_encoding=effective_encoding,
    )
    fields: list[pa.Field] = []
    for col in meta.column_names:
        temporal_kind = numeric_temporal_columns.get(col)
        if temporal_kind == "datetime":
            dtype = pa.timestamp("us")
        elif temporal_kind == "date":
            dtype = pa.date32()
        elif temporal_kind == "time":
            dtype = pa.time64("us")
        else:
            values = first_chunk.get(col, ())
            dtype = _infer_arrow_type(
                col,
                values,
                meta,
                extra_date_bases,
                extra_datetime_bases,
                extra_time_bases,
            )
        fields.append(pa.field(col, dtype, metadata=field_metadata.get(col)))
    return pa.schema(fields, metadata=schema_metadata)


def _chunk_to_table(
    chunk: dict[str, list[Any]],
    meta: pyreadstat.metadata_container,
    schema: pa.Schema,
    *,
    numeric_temporal_columns: dict[str, Literal["date", "datetime", "time"]],
) -> pa.Table:
    arrays: list[pa.Array] = []
    for field in schema:
        col = field.name
        values = chunk[col]
        if col in numeric_temporal_columns:
            arrays.append(
                _convert_numeric_temporal_column(values, numeric_temporal_columns[col])
            )
        else:
            arrays.append(pa.array(values, type=field.type))
    return pa.Table.from_arrays(arrays, schema=schema)


def _probe_declared_encoding(
    read_fn: Any,
    input_path: Path,
    base_kwargs: dict[str, Any],
) -> str | None:
    """Read metadata only to inspect the declared SAS file encoding without failing on bytes."""
    for probe_encoding in (None, "LATIN1"):
        try:
            _, meta = read_fn(
                input_path,
                metadataonly=True,
                output_format="dict",
                encoding=probe_encoding,
                **base_kwargs,
            )
            return meta.file_encoding
        except Exception as exc:
            if probe_encoding is None and _is_encoding_error(exc):
                continue
            return None
    return None


def _read_chunk(
    read_fn: Any,
    input_path: Path,
    *,
    row_offset: int,
    row_limit: int,
    read_encoding: str | None,
    redecode_utf8_errors: str | None,
    disable_datetime_conversion: bool,
    base_kwargs: dict[str, Any],
) -> tuple[dict[str, list[Any]], pyreadstat.metadata_container]:
    actual_encoding = "LATIN1" if redecode_utf8_errors is not None else read_encoding
    data, meta = read_fn(
        input_path,
        row_offset=row_offset,
        row_limit=row_limit,
        encoding=actual_encoding,
        disable_datetime_conversion=disable_datetime_conversion,
        output_format="dict",
        **base_kwargs,
    )
    if redecode_utf8_errors is not None:
        _redecode_metadata(meta, "utf-8", redecode_utf8_errors)
        _redecode_dict_data(data, meta, "utf-8", redecode_utf8_errors)
        meta.file_encoding = meta.file_encoding or "UTF-8"
    return data, meta


def _write_parquet_streaming(
    read_fn: Any,
    input_path: Path,
    temp_parquet_path: Path,
    *,
    read_encoding: str | None,
    redecode_utf8_errors: str | None,
    chunk_size: int,
    compression: str,
    extra_date_bases: set[str],
    extra_datetime_bases: set[str],
    extra_time_bases: set[str],
    base_kwargs: dict[str, Any],
) -> None:
    disable_dt = False
    offset = 0
    schema: pa.Schema | None = None
    numeric_temporal_columns: dict[str, Literal["date", "datetime", "time"]] = {}
    writer: pq.ParquetWriter | None = None

    try:
        while True:
            try:
                chunk, meta = _read_chunk(
                    read_fn,
                    input_path,
                    row_offset=offset,
                    row_limit=chunk_size,
                    read_encoding=read_encoding,
                    redecode_utf8_errors=redecode_utf8_errors,
                    disable_datetime_conversion=disable_dt,
                    base_kwargs=base_kwargs,
                )
            except OverflowError:
                if disable_dt:
                    raise
                # A SAS temporal value exceeded Python datetime's 1..9999 year bounds;
                # switch to raw numeric conversion via PyArrow and restart cleanly.
                if writer is not None:
                    writer.close()
                    writer = None
                if temp_parquet_path.exists():
                    temp_parquet_path.unlink()
                disable_dt = True
                offset = 0
                schema = None
                continue

            nrows = len(next(iter(chunk.values()))) if chunk else 0

            if schema is None:
                if disable_dt:
                    for col in meta.column_names:
                        kind = _infer_temporal_kind(
                            meta.original_variable_types.get(col),
                            extra_date_bases,
                            extra_datetime_bases,
                            extra_time_bases,
                        )
                        if kind is not None:
                            numeric_temporal_columns[col] = kind

                effective_encoding = (
                    "UTF-8"
                    if redecode_utf8_errors is not None
                    else (read_encoding or meta.file_encoding or "UTF-8")
                )
                schema = _build_arrow_schema(
                    chunk,
                    meta,
                    effective_encoding=effective_encoding,
                    numeric_temporal_columns=numeric_temporal_columns,
                    extra_date_bases=extra_date_bases,
                    extra_datetime_bases=extra_datetime_bases,
                    extra_time_bases=extra_time_bases,
                )
                writer = pq.ParquetWriter(
                    temp_parquet_path,
                    schema,
                    compression=compression,
                    store_schema=True,
                )
                if nrows == 0:
                    writer.write_table(
                        _chunk_to_table(
                            chunk,
                            meta,
                            schema,
                            numeric_temporal_columns=numeric_temporal_columns,
                        )
                    )
                    break

            if nrows == 0:
                break

            writer.write_table(
                _chunk_to_table(
                    chunk,
                    meta,
                    schema,
                    numeric_temporal_columns=numeric_temporal_columns,
                )
            )
            if chunk_size == 0 or nrows < chunk_size:
                break
            offset += nrows
    finally:
        if writer is not None:
            writer.close()


def sas_to_parquet(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str] | None = None,
    *,
    encoding: str | None = None,
    encoding_errors: Literal["strict", "replace", "ignore"] = "strict",
    fallback_encodings: Sequence[str] = DEFAULT_FALLBACK_ENCODINGS,
    catalog_file: str | os.PathLike[str] | None = None,
    columns: Sequence[str] | None = None,
    chunk_size: int | None = 100_000,
    compression: str = "snappy",
    extra_date_formats: Sequence[str] | None = None,
    extra_datetime_formats: Sequence[str] | None = None,
    extra_time_formats: Sequence[str] | None = None,
) -> Path:
    """Convert a SAS ``.sas7bdat`` or ``.xpt`` dataset into Parquet using PyArrow.

    Preserves SAS dataset and column metadata (dataset name, dataset label,
    column labels, formats, informats, lengths, column types, value labels,
    encoding, timestamps, and notes) on the Parquet schema and fields, converts
    SAS date/datetime/time columns into Parquet temporal types, and handles
    non-UTF-8 or broken UTF-8 SAS encodings.

    Args:
        input_path: Path to the source ``.sas7bdat`` or ``.xpt`` file.
        output_path: Destination ``.parquet`` path. Defaults to ``input_path`` with
            a ``.parquet`` suffix.
        encoding: Explicit iconv-compatible encoding name (e.g., ``"CP1252"``,
            ``"LATIN1"``, ``"UTF-8"``). When ``None``, uses the file's declared
            encoding and falls back automatically on decode errors.
        encoding_errors: Error handling when decoding UTF-8 via ``"strict"``,
            ``"replace"``, or ``"ignore"``.
        fallback_encodings: Encodings to try in order when ``encoding`` is ``None``
            and default decoding fails.
        catalog_file: Optional ``.sas7bcat`` catalog file (for ``.sas7bdat`` only).
        columns: Optional subset of column names to read (case-sensitive).
        chunk_size: Rows per streaming chunk, or ``None`` / ``0`` to read all rows
            in a single pass.
        compression: Parquet compression codec passed to ``pyarrow.parquet.ParquetWriter``.
        extra_date_formats: Additional SAS format names to parse as dates.
        extra_datetime_formats: Additional SAS format names to parse as datetimes.
        extra_time_formats: Additional SAS format names to parse as times.

    Returns:
        Path to the written Parquet file.

    Raises:
        FileNotFoundError: If ``input_path`` (or ``catalog_file``) does not exist.
        ValueError: If the file extension is not ``.sas7bdat`` or ``.xpt``, or if
            ``catalog_file`` is supplied for an ``.xpt`` file, or ``chunk_size < 0``.
    """
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"SAS input file not found: {src}")

    suffix = src.suffix.lower()
    if suffix == ".sas7bdat":
        source_format = "sas7bdat"
        read_fn = pyreadstat.read_sas7bdat
    elif suffix == ".xpt":
        source_format = "xpt"
        read_fn = pyreadstat.read_xport
        if catalog_file is not None:
            raise ValueError("catalog_file is only supported for .sas7bdat files")
    else:
        raise ValueError(f"Unsupported SAS file extension '{src.suffix}'; expected .sas7bdat or .xpt")

    if catalog_file is not None and not Path(catalog_file).exists():
        raise FileNotFoundError(f"SAS catalog file not found: {catalog_file}")

    if chunk_size is not None and chunk_size < 0:
        raise ValueError("chunk_size must be non-negative or None")
    effective_chunk_size = 0 if chunk_size is None else chunk_size

    dst = Path(output_path) if output_path is not None else src.with_suffix(".parquet")
    dst.parent.mkdir(parents=True, exist_ok=True)

    merged_date_formats = list(DEFAULT_EXTRA_DATE_FORMATS)
    if extra_date_formats:
        merged_date_formats.extend(extra_date_formats)

    merged_datetime_formats = list(DEFAULT_EXTRA_DATETIME_FORMATS)
    if extra_datetime_formats:
        merged_datetime_formats.extend(extra_datetime_formats)

    merged_time_formats = list(DEFAULT_EXTRA_TIME_FORMATS)
    if extra_time_formats:
        merged_time_formats.extend(extra_time_formats)

    base_kwargs: dict[str, Any] = {
        "extra_date_formats": merged_date_formats,
        "extra_datetime_formats": merged_datetime_formats,
        "extra_time_formats": merged_time_formats,
    }
    if columns is not None:
        base_kwargs["usecols"] = list(columns)
    if source_format == "sas7bdat" and catalog_file is not None:
        base_kwargs["catalog_file"] = Path(catalog_file)

    extra_date_bases = {_normalize_format_base(f) for f in merged_date_formats}
    extra_datetime_bases = {_normalize_format_base(f) for f in merged_datetime_formats}
    extra_time_bases = {_normalize_format_base(f) for f in merged_time_formats}

    # Build ordered list of (read_encoding, redecode_utf8_errors) attempts.
    attempts: list[tuple[str | None, str | None]] = []
    if encoding is not None:
        if _is_utf8_name(encoding) and encoding_errors != "strict":
            attempts.append((None, encoding_errors))
        else:
            attempts.append((encoding, None))
    else:
        attempts.append((None, None))

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}_", suffix=".parquet.tmp", dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        last_exc: Exception | None = None
        attempted: set[tuple[str | None, str | None]] = set()
        index = 0

        while index < len(attempts):
            attempt = attempts[index]
            index += 1
            if attempt in attempted:
                continue
            attempted.add(attempt)

            try:
                _write_parquet_streaming(
                    read_fn,
                    src,
                    tmp_path,
                    read_encoding=attempt[0],
                    redecode_utf8_errors=attempt[1],
                    chunk_size=effective_chunk_size,
                    compression=compression,
                    extra_date_bases=extra_date_bases,
                    extra_datetime_bases=extra_datetime_bases,
                    extra_time_bases=extra_time_bases,
                    base_kwargs=base_kwargs,
                )
                last_exc = None
                break
            except Exception as exc:
                if not _is_encoding_error(exc):
                    raise
                last_exc = exc
                if tmp_path.exists():
                    tmp_path.unlink()

                # Populate automatic encoding fallbacks only after default decoding fails.
                if encoding is None and len(attempts) == 1:
                    declared = _probe_declared_encoding(read_fn, src, base_kwargs)
                    if _is_utf8_name(declared):
                        attempts.append((None, "replace"))
                    for fb in fallback_encodings:
                        attempts.append((fb, None))
                    if not _is_utf8_name(declared):
                        attempts.append((None, "replace"))

        if last_exc is not None:
            raise last_exc

        os.replace(tmp_path, dst)
        return dst
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def read_parquet_sas_metadata(parquet_path: str | os.PathLike[str]) -> dict[str, Any]:
    """Read the structured SAS metadata JSON stored on a Parquet file's schema."""
    schema = pq.read_schema(parquet_path)
    if not schema.metadata or b"sas:metadata" not in schema.metadata:
        raise KeyError("Parquet file does not contain 'sas:metadata' schema metadata")
    return json.loads(schema.metadata[b"sas:metadata"].decode("utf-8"))
