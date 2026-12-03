from __future__ import annotations

import datetime
from pathlib import Path

import polars as pl
import pyreadstat

from sas_parquet.cli import parquet_to_sas_main, sas_to_parquet_main


def test_cli_round_trip(tmp_path: Path, capsys):
    src_sas = tmp_path / "cli_demo.sas7bdat"
    df = pl.DataFrame({"id": [1.0, 2.0], "dt": [datetime.date(2024, 1, 1), None]})
    pyreadstat.write_sas7bdat(
        df,
        src_sas,
        table_name="CLIDEMO",
        file_label="CLI Test",
        variable_format={"dt": "DATE9."},
    )

    pq_path = tmp_path / "cli_demo.parquet"
    assert sas_to_parquet_main([str(src_sas), str(pq_path)]) == 0
    assert pq_path.exists()
    assert str(pq_path) in capsys.readouterr().out

    rebuilt_sas = tmp_path / "cli_rebuilt.xpt"
    assert parquet_to_sas_main([str(pq_path), str(rebuilt_sas)]) == 0
    assert rebuilt_sas.exists()
    assert str(rebuilt_sas) in capsys.readouterr().out

    data, meta = pyreadstat.read_xport(rebuilt_sas, output_format="dict")
    assert meta.table_name == "CLIDEMO"
    assert meta.file_label == "CLI Test"
    assert meta.original_variable_types["dt"] == "DATE9."
    assert data["dt"] == [datetime.date(2024, 1, 1), None]
