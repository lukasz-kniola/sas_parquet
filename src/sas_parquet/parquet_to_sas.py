from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import polars as pl
import pyarrow as pa
import pyarrow.parquet as pq
import pyreadstat


def _decode_meta_str(metadata: dict[bytes, bytes] | None, key: bytes) -> str | None:
    if not metadata or key not in metadata:
        return None
    return metadata[key].decode("utf-8")


def _decode_meta_int(metadata: dict[bytes, bytes] | None, key: bytes) -> int | None:
    raw = _decode_meta_str(metadata, key)
    if raw is None:
        return None
    return int(raw)


def _extract_sas_specs(
    schema: pa.Schema,
) -> tuple[str | None, str, dict[str, dict[str, Any]]]:
    """Extract dataset name, dataset label, and per-column SAS specs from Arrow schema."""
    schema_meta = schema.metadata or {}
    dataset_doc: dict[str, Any] = {}
    if b"sas:metadata" in schema_meta:
        dataset_doc = json.loads(schema_meta[b"sas:metadata"].decode("utf-8"))

    dataset_name: str | None = (
        _decode_meta_str(schema_meta, b"sas:dataset_name")
        or dataset_doc.get("dataset_name")
    )
    dataset_label: str = (
        _decode_meta_str(schema_meta, b"sas:dataset_label")
        or dataset_doc.get("dataset_label")
        or ""
    )

    doc_columns: dict[str, dict[str, Any]] = dataset_doc.get("columns", {})
    column_specs: dict[str, dict[str, Any]] = {}

    for field in schema:
        col = field.name
        fmeta = field.metadata or {}
        spec = dict(doc_columns.get(col, {}))

        if (label := _decode_meta_str(fmeta, b"sas:label")) is not None:
            spec["label"] = label
        if (fmt := _decode_meta_str(fmeta, b"sas:format")) is not None:
            spec["format"] = fmt
        if (informat := _decode_meta_str(fmeta, b"sas:informat")) is not None:
            spec["informat"] = informat
        if (col_type := _decode_meta_str(fmeta, b"sas:type")) is not None:
            spec["type"] = col_type
        if (length := _decode_meta_int(fmeta, b"sas:length")) is not None:
            spec["length"] = length

        column_specs[col] = spec

    return dataset_name, dataset_label, column_specs


def _pad_first_row_to_byte_length(series: pl.Series, target_bytes: int) -> pl.Series:
    """Pad row 0 with trailing spaces so ReadStat allocates at least ``target_bytes`` width."""
    if series.is_empty() or target_bytes <= 0:
        return series

    max_bytes = series.str.len_bytes().max()
    if max_bytes is not None and max_bytes >= target_bytes:
        return series

    values = series.to_list()
    first_val = values[0]
    base_str = "" if first_val is None else first_val
    current_bytes = len(base_str.encode("utf-8"))
    if current_bytes < target_bytes:
        values[0] = base_str + (" " * (target_bytes - current_bytes))
    return pl.Series(series.name, values, dtype=pl.String)


def _prepare_dataframe_and_formats(
    table: pa.Table,
    column_specs: dict[str, dict[str, Any]],
) -> tuple[pl.DataFrame, dict[str, str | None], dict[str, str], dict[str, str]]:
    """Normalize Arrow/Polars column types and collect SAS labels, formats, and informats."""
    df = pl.from_arrow(table)
    if not isinstance(df, pl.DataFrame):
        raise TypeError("Expected a Polars DataFrame from Arrow table conversion")

    column_labels: dict[str, str | None] = {}
    variable_format: dict[str, str] = {}
    variable_informat: dict[str, str] = {}
    cast_exprs: list[pl.Expr] = []
    char_lengths_to_pad: dict[str, int] = {}

    for field in table.schema:
        col = field.name
        spec = column_specs.get(col, {})
        sas_type = spec.get("type")
        sas_format = spec.get("format")
        sas_informat = spec.get("informat")
        sas_label = spec.get("label")
        sas_length = spec.get("length")

        if sas_label is not None:
            column_labels[col] = sas_label
        if sas_informat:
            variable_informat[col] = sas_informat

        col_expr = pl.col(col)
        arrow_type = field.type

        if pa.types.is_date(arrow_type):
            if arrow_type != pa.date32():
                cast_exprs.append(col_expr.cast(pl.Date))
            variable_format[col] = sas_format or "DATE9."
        elif pa.types.is_timestamp(arrow_type):
            if arrow_type.tz is not None:
                cast_exprs.append(
                    col_expr.dt.convert_time_zone("UTC")
                    .dt.replace_time_zone(None)
                    .cast(pl.Datetime("us"))
                )
            elif arrow_type.unit != "us":
                cast_exprs.append(col_expr.cast(pl.Datetime("us")))
            variable_format[col] = sas_format or "DATETIME20."
        elif pa.types.is_time(arrow_type):
            if not isinstance(df.schema[col], pl.Time):
                cast_exprs.append(col_expr.cast(pl.Time))
            variable_format[col] = sas_format or "TIME8."
        elif pa.types.is_null(arrow_type):
            target_dtype = pl.String if sas_type == "char" else pl.Float64
            cast_exprs.append(col_expr.cast(target_dtype))
            if sas_format:
                variable_format[col] = sas_format
            if sas_type == "char" and isinstance(sas_length, int) and sas_length > 0:
                char_lengths_to_pad[col] = sas_length
        elif sas_type == "char":
            if df.schema[col] != pl.String:
                cast_exprs.append(col_expr.cast(pl.String))
            if sas_format:
                variable_format[col] = sas_format
            if isinstance(sas_length, int) and sas_length > 0:
                char_lengths_to_pad[col] = sas_length
        elif sas_type == "num":
            if df.schema[col] in (pl.Boolean, pl.Int8, pl.Int16, pl.Int32, pl.Int64, pl.UInt8, pl.UInt16, pl.UInt32, pl.UInt64, pl.Float32) or pa.types.is_decimal(arrow_type):
                cast_exprs.append(col_expr.cast(pl.Float64))
            if sas_format:
                variable_format[col] = sas_format
        else:
            if df.schema[col] == pl.Categorical or isinstance(df.schema[col], pl.Enum):
                cast_exprs.append(col_expr.cast(pl.String))
            elif pa.types.is_decimal(arrow_type):
                cast_exprs.append(col_expr.cast(pl.Float64))
            if sas_format:
                variable_format[col] = sas_format

    if cast_exprs:
        df = df.with_columns(cast_exprs)

    if char_lengths_to_pad and df.height > 0:
        padded_series = [
            _pad_first_row_to_byte_length(df[col], length)
            for col, length in char_lengths_to_pad.items()
        ]
        df = df.with_columns(padded_series)

    return df, column_labels, variable_format, variable_informat


def parquet_to_sas(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str] | None = None,
    *,
    columns: Sequence[str] | None = None,
    dataset_name: str | None = None,
    dataset_label: str | None = None,
    xpt_version: Literal[5, 8] = 8,
    compress: bool = False,
    row_compress: bool = False,
    is_64bit: bool = True,
) -> Path:
    """Convert a Parquet file (including stored SAS metadata) into ``.sas7bdat`` or ``.xpt``.

    Reads the Parquet file with PyArrow, reconstructs SAS dataset/column labels,
    formats, informats, column types (``char`` / ``num``), and string byte lengths
    from stored ``sas:*`` metadata, ensures temporal columns (date, datetime, time)
    are written as SAS temporal columns with appropriate SAS formats, and writes the
    target SAS dataset via ``pyreadstat``.

    Args:
        input_path: Path to the source ``.parquet`` file.
        output_path: Destination ``.sas7bdat`` or ``.xpt`` path. Defaults to
            ``input_path`` with a ``.sas7bdat`` suffix.
        columns: Optional subset of column names to read and write.
        dataset_name: Override SAS dataset name (defaults to stored metadata).
        dataset_label: Override SAS dataset label (defaults to stored metadata).
        xpt_version: SAS XPORT version (``5`` or ``8``) when writing ``.xpt``.
        compress: Enable RDC binary row compression for ``.sas7bdat``.
        row_compress: Enable RLE character row compression for ``.sas7bdat``.
        is_64bit: Write a 64-bit ``.sas7bdat`` file when ``True``.

    Returns:
        Path to the written SAS file.

    Raises:
        FileNotFoundError: If ``input_path`` does not exist.
        ValueError: If ``output_path`` extension is not ``.sas7bdat`` or ``.xpt``.
    """
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"Parquet input file not found: {src}")

    dst = Path(output_path) if output_path is not None else src.with_suffix(".sas7bdat")
    suffix = dst.suffix.lower()
    if suffix not in {".sas7bdat", ".xpt"}:
        raise ValueError(
            f"Unsupported SAS output extension '{dst.suffix}'; expected .sas7bdat or .xpt"
        )

    dst.parent.mkdir(parents=True, exist_ok=True)

    table = pq.read_table(src, columns=list(columns) if columns is not None else None)
    meta_name, meta_label, column_specs = _extract_sas_specs(table.schema)

    effective_name = dataset_name if dataset_name is not None else meta_name
    effective_label = dataset_label if dataset_label is not None else meta_label

    df, column_labels, variable_format, variable_informat = _prepare_dataframe_and_formats(
        table, column_specs
    )

    fd, tmp_name = tempfile.mkstemp(prefix=f".{dst.stem}_", suffix=suffix, dir=dst.parent)
    os.close(fd)
    tmp_path = Path(tmp_name)

    try:
        if suffix == ".sas7bdat":
            pyreadstat.write_sas7bdat(
                df,
                tmp_path,
                file_label=effective_label,
                column_labels=column_labels or None,
                table_name=effective_name,
                compress=compress,
                row_compress=row_compress,
                is_64bit=is_64bit,
                variable_format=variable_format or None,
                variable_informat=variable_informat or None,
            )
        else:
            pyreadstat.write_xport(
                df,
                tmp_path,
                file_label=effective_label,
                column_labels=column_labels or None,
                table_name=effective_name,
                file_format_version=xpt_version,
                variable_format=variable_format or None,
                variable_informat=variable_informat or None,
            )

        os.replace(tmp_path, dst)
        return dst
    finally:
        if tmp_path.exists():
            tmp_path.unlink()
