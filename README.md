# sas-parquet

Convert SAS datasets (`.sas7bdat` and `.xpt`) to and from Apache Parquet using PyArrow while preserving SAS dataset and column metadata, temporal column types, and character encodings.

## Features

- **SAS → Parquet (`sas_to_parquet`)**:
  - Reads `.sas7bdat` (with optional `.sas7bcat` catalog files) and `.xpt` via `pyreadstat` (`output_format="dict"`), streaming chunks through `pyarrow.parquet.ParquetWriter`.
  - Converts SAS `date`, `datetime`, and `time` variables (including formats such as `DATE9.`, `YYMMDD10.`, `MONYY7.`, `DATETIME20.`, `TIME8.`) to Arrow `date32[day]`, `timestamp[us]`, and `time64[us]`, with automatic PyArrow epoch-arithmetic fallback if dates exceed Python's `1..9999` year bounds.
  - Handles legacy SAS encodings with automatic `CP1252` / `LATIN1` fallback (including mid-stream fallback across chunks) and UTF-8 recovery (`encoding_errors="replace"` / `"ignore"`) for byte-truncated UTF-8 strings.
  - Preserves dataset and column metadata on the Parquet Arrow schema and fields.
- **Parquet → SAS (`parquet_to_sas`)**:
  - Reads Parquet via PyArrow (`pyarrow.parquet.read_table`), reconstructs SAS metadata (`dataset_name`, `dataset_label`, column labels, formats, informats, `type`, and character `length`), converts temporal columns back to SAS date/datetime/time columns with SAS formats applied, and writes `.sas7bdat` or `.xpt`.

## Installation

```bash
pip install sas-parquet
```

For local editable development:

```bash
pip install -e ".[dev]"
```

## Python Usage

```python
from sas_parquet import parquet_to_sas, read_parquet_sas_metadata, sas_to_parquet

# Convert SAS (.sas7bdat or .xpt) to Parquet
parquet_path = sas_to_parquet("study/adsl.sas7bdat", "output/adsl.parquet")

# Inspect preserved SAS metadata
meta = read_parquet_sas_metadata(parquet_path)
print(meta["dataset_name"], meta["dataset_label"])
print(meta["columns"]["TRTSDT"])

# Convert Parquet back to SAS (.sas7bdat or .xpt)
rebuilt_sas = parquet_to_sas(parquet_path, "output/adsl_rebuilt.sas7bdat")
rebuilt_xpt = parquet_to_sas(parquet_path, "output/adsl_rebuilt.xpt")
```

## CLI Usage

```bash
sas-to-parquet study/adsl.sas7bdat output/adsl.parquet
parquet-to-sas output/adsl.parquet output/adsl_rebuilt.sas7bdat
```

## Stored Parquet Metadata

Dataset-level Arrow schema metadata:
- `sas:dataset_name`, `sas:dataset_label`, `sas:file_encoding`, `sas:effective_encoding`, `sas:creation_time`, `sas:modification_time`, `sas:notes`
- `sas:metadata` (complete JSON document with dataset and column metadata)

Column-level Arrow field metadata:
- `sas:label`, `sas:format`, `sas:informat`, `sas:type` (`"char"` or `"num"`), `sas:readstat_type`, `sas:length`, `sas:measure`, `sas:value_labels`, `sas:missing_ranges`
