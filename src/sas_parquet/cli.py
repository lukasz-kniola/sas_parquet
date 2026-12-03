from __future__ import annotations

import argparse
from collections.abc import Sequence

from sas_parquet.parquet_to_sas import parquet_to_sas
from sas_parquet.sas_to_parquet import sas_to_parquet


def sas_to_parquet_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for converting SAS files (.sas7bdat/.xpt) to Parquet."""
    parser = argparse.ArgumentParser(
        prog="sas-to-parquet",
        description="Convert a SAS (.sas7bdat or .xpt) file to Parquet preserving SAS metadata.",
    )
    parser.add_argument("input_path", help="Path to source .sas7bdat or .xpt file")
    parser.add_argument(
        "output_path",
        nargs="?",
        default=None,
        help="Destination .parquet path (defaults to input path with .parquet suffix)",
    )
    parser.add_argument("--encoding", default=None, help="Explicit SAS file encoding")
    parser.add_argument(
        "--encoding-errors",
        choices=("strict", "replace", "ignore"),
        default="strict",
        help="UTF-8 error handling mode",
    )
    parser.add_argument("--catalog-file", default=None, help="Optional .sas7bcat catalog file")
    parser.add_argument(
        "--columns",
        nargs="+",
        default=None,
        help="Optional subset of column names to read",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=100_000,
        help="Rows per streaming chunk (0 for single-pass read)",
    )
    parser.add_argument("--compression", default="snappy", help="Parquet compression codec")

    args = parser.parse_args(argv)
    out = sas_to_parquet(
        args.input_path,
        args.output_path,
        encoding=args.encoding,
        encoding_errors=args.encoding_errors,
        catalog_file=args.catalog_file,
        columns=args.columns,
        chunk_size=args.chunk_size,
        compression=args.compression,
    )
    print(out)
    return 0


def parquet_to_sas_main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for converting Parquet files back to SAS (.sas7bdat/.xpt)."""
    parser = argparse.ArgumentParser(
        prog="parquet-to-sas",
        description="Convert a Parquet file (including SAS metadata) back to .sas7bdat or .xpt.",
    )
    parser.add_argument("input_path", help="Path to source .parquet file")
    parser.add_argument(
        "output_path",
        nargs="?",
        default=None,
        help="Destination .sas7bdat or .xpt path (defaults to input path with .sas7bdat suffix)",
    )
    parser.add_argument(
        "--columns",
        nargs="+",
        default=None,
        help="Optional subset of column names to convert",
    )
    parser.add_argument("--dataset-name", default=None, help="Override SAS dataset name")
    parser.add_argument("--dataset-label", default=None, help="Override SAS dataset label")
    parser.add_argument(
        "--xpt-version",
        type=int,
        choices=(5, 8),
        default=8,
        help="SAS XPORT version when writing .xpt files",
    )
    compression_group = parser.add_mutually_exclusive_group()
    compression_group.add_argument(
        "--compress",
        action="store_true",
        help="Enable RDC binary compression for .sas7bdat",
    )
    compression_group.add_argument(
        "--row-compress",
        action="store_true",
        help="Enable RLE character compression for .sas7bdat",
    )

    args = parser.parse_args(argv)
    out = parquet_to_sas(
        args.input_path,
        args.output_path,
        columns=args.columns,
        dataset_name=args.dataset_name,
        dataset_label=args.dataset_label,
        xpt_version=args.xpt_version,
        compress=args.compress,
        row_compress=args.row_compress,
    )
    print(out)
    return 0
