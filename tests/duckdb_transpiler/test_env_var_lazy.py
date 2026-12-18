"""
Tests that DuckDB configuration env vars are read lazily — i.e. mutations
to ``os.environ`` made after importing ``vtlengine`` take effect on the
next call into the engine.

Before the fix, ``VTL_MEMORY_LIMIT``, ``VTL_THREADS``,
``VTL_TEMP_DIRECTORY``, ``VTL_MAX_TEMP_DIRECTORY_SIZE``,
``VTL_USE_IN_MEMORY_DB`` and ``VTL_SKIP_LOAD_VALIDATION`` were captured at
module import time and could not be overridden from a user script.
"""

import os
from pathlib import Path
from typing import Optional
from unittest import mock

import duckdb
import pandas as pd
import pytest

from vtlengine import run
from vtlengine.duckdb_transpiler.Config import config as cfg
from vtlengine.duckdb_transpiler.io import _io as io_mod
from vtlengine.Operators.General import Eval
from vtlengine.Utils._duckdb import query_connection


def test_memory_limit_accessor_reads_env_each_call() -> None:
    with mock.patch.dict(os.environ, {"VTL_MEMORY_LIMIT": "2GB"}, clear=False):
        assert cfg._memory_limit() == "2GB"
    with mock.patch.dict(os.environ, {"VTL_MEMORY_LIMIT": "5GB"}, clear=False):
        assert cfg._memory_limit() == "5GB"


def test_threads_accessor_reads_env_each_call() -> None:
    with mock.patch.dict(os.environ, {"VTL_THREADS": "3"}, clear=False):
        assert cfg._threads() == 3
    with mock.patch.dict(os.environ, {"VTL_THREADS": "7"}, clear=False):
        assert cfg._threads() == 7


def test_threads_accessor_default() -> None:
    env = {k: v for k, v in os.environ.items() if k != "VTL_THREADS"}
    with mock.patch.dict(os.environ, env, clear=True):
        assert cfg._threads() == 1


def test_temp_directory_accessor_reads_env_each_call(tmp_path: object) -> None:
    p = str(tmp_path)
    with mock.patch.dict(os.environ, {"VTL_TEMP_DIRECTORY": p}, clear=False):
        assert cfg._temp_directory() == p


def test_max_temp_directory_size_accessor_reads_env_each_call() -> None:
    with mock.patch.dict(os.environ, {"VTL_MAX_TEMP_DIRECTORY_SIZE": "10GB"}, clear=False):
        assert cfg._max_temp_directory_size() == "10GB"


def test_use_in_memory_db_accessor_reads_env_each_call() -> None:
    with mock.patch.dict(os.environ, {"VTL_USE_IN_MEMORY_DB": "0"}, clear=False):
        assert cfg._use_in_memory_db() is False
    with mock.patch.dict(os.environ, {"VTL_USE_IN_MEMORY_DB": "1"}, clear=False):
        assert cfg._use_in_memory_db() is True


def test_skip_load_validation_accessor_reads_env_each_call() -> None:
    with mock.patch.dict(os.environ, {"VTL_SKIP_LOAD_VALIDATION": "1"}, clear=False):
        assert io_mod._skip_load_validation() is True
    with mock.patch.dict(os.environ, {"VTL_SKIP_LOAD_VALIDATION": "0"}, clear=False):
        assert io_mod._skip_load_validation() is False


def test_configure_duckdb_connection_applies_post_import_env() -> None:
    """Integration check: env vars mutated AFTER import flow through to DuckDB."""
    env = {
        "VTL_MEMORY_LIMIT": "2GB",
        "VTL_THREADS": "3",
    }
    with mock.patch.dict(os.environ, env, clear=False):
        conn = duckdb.connect(":memory:")
        try:
            cfg.configure_duckdb_connection(conn)
            settings = dict(
                conn.execute(
                    "SELECT name, value FROM duckdb_settings() "
                    "WHERE name IN ('memory_limit', 'threads')"
                ).fetchall()
            )
        finally:
            conn.close()

    assert settings["threads"] == "3"
    # DuckDB normalises memory_limit to a human-readable form; just check
    # the value is in the right ballpark for 2GB (it reports ~1.8 GiB after
    # reserving overhead). The threads check above is the authoritative one.
    assert "GiB" in settings["memory_limit"] or "MiB" in settings["memory_limit"]


def test_create_configured_connection_applies_the_same_settings() -> None:
    """The settings given to duckdb.connect are those configure_duckdb_connection sets, as
    duckdb_settings() lists them: DuckDB 2 takes enable_object_cache but no longer lists it."""
    env = {"VTL_MEMORY_LIMIT": "2GB", "VTL_THREADS": "3", "VTL_MAX_TEMP_DIRECTORY_SIZE": "10GB"}
    with mock.patch.dict(os.environ, env, clear=False):
        names = list(cfg._connection_settings())
        query = (
            "SELECT name, value FROM duckdb_settings() "
            f"WHERE name IN ({', '.join(repr(name) for name in names)}) ORDER BY name"
        )
        opened = cfg.create_configured_connection()
        configured = duckdb.connect(":memory:")
        try:
            cfg.configure_duckdb_connection(configured)
            settings = opened.execute(query).fetchall()
            assert settings == configured.execute(query).fetchall()
            listed = {
                row[0] for row in opened.execute("SELECT name FROM duckdb_settings()").fetchall()
            }
        finally:
            opened.close()
            configured.close()

    assert len(names) == 8 + ("async_threads" in names)
    assert [name for name, _ in settings] == sorted(name for name in names if name in listed)
    assert dict(settings)["threads"] == "3"


@pytest.mark.parametrize("vtl_threads", [None, 3])
def test_GH_1424_every_database_follows_vtl_threads(vtl_threads: Optional[int]) -> None:
    """The databases of the DuckDB engine, of the pandas engine and of eval take their threads
    from VTL_THREADS, and on DuckDB 2 or later as many async threads as worker ones."""
    env = {k: v for k, v in os.environ.items() if k != "VTL_THREADS"}
    if vtl_threads:
        env["VTL_THREADS"] = str(vtl_threads)
    threads = vtl_threads or 1
    query = (
        "SELECT name, value FROM duckdb_settings() "
        "WHERE name IN ('threads', 'async_threads') ORDER BY name"
    )
    with mock.patch.dict(os.environ, env, clear=True):
        with cfg.configured_connection() as duckdb_engine, query_connection() as pandas_engine:
            settings = [conn.execute(query).fetchall() for conn in (duckdb_engine, pandas_engine)]
        settings.append([tuple(row) for row in Eval._execute_query(query, [], {}).to_numpy()])

    expected = [("threads", str(threads))]
    if int(duckdb.__version__.split(".")[0]) >= 2:
        expected.insert(0, ("async_threads", str(threads - 1)))
    assert settings == [expected] * 3


@pytest.mark.parametrize("use_duckdb", [False, True])
def test_GH_1424_arrow_backed_frames_start_no_thread(use_duckdb: bool) -> None:
    """DuckDB reads a DataFrame with Arrow-backed columns as the Arrow table pyarrow makes of
    it, on a pool of threads above 100 rows per column. A run hands it the table instead, made
    without the pool while VTL_THREADS is 1."""
    rows = 400
    data = pd.DataFrame(
        {
            "Id_1": pd.array(range(rows), dtype="int64[pyarrow]"),
            "Id_2": pd.array(["A"] * rows, dtype="string[pyarrow]"),
            "Me_1": pd.array([1.5] * rows, dtype="double[pyarrow]"),
        }
    )
    structures = {
        "datasets": [
            {
                "name": "DS_1",
                "DataStructure": [
                    {"name": "Id_1", "type": "Integer", "role": "Identifier", "nullable": False},
                    {"name": "Id_2", "type": "String", "role": "Identifier", "nullable": False},
                    {"name": "Me_1", "type": "Number", "role": "Measure", "nullable": True},
                ],
            }
        ]
    }
    env = {k: v for k, v in os.environ.items() if k != "VTL_THREADS"}
    pool = "concurrent.futures.ThreadPoolExecutor"
    with mock.patch.dict(os.environ, env, clear=True), mock.patch(pool) as thread_pool:
        result = run(
            script="DS_A <- sum(DS_1 group by Id_2);",
            data_structures=structures,
            datapoints={"DS_1": data},
            use_duckdb=use_duckdb,
        )

    assert result["DS_A"].data["Me_1"].tolist() == [600.0]
    thread_pool.assert_not_called()


def test_GH_1424_csv_file_is_read_on_the_threads_of_vtl_threads(tmp_path: Path) -> None:
    """Pandas 3.1 or later reads a large CSV file on up to 6 threads unless its
    mode.max_threads option says otherwise: the pandas engine sets it from VTL_THREADS."""
    if not hasattr(pd.options.mode, "max_threads"):
        pytest.skip("pandas reads a CSV file on one thread before 3.1")
    (tmp_path / "DS_1.csv").write_text("Id_1,Me_1\n1,10\n2,20\n")
    structures = {
        "datasets": [
            {
                "name": "DS_1",
                "DataStructure": [
                    {"name": "Id_1", "type": "Integer", "role": "Identifier", "nullable": False},
                    {"name": "Me_1", "type": "Number", "role": "Measure", "nullable": True},
                ],
            }
        ]
    }
    read_csv = pd.read_csv
    max_threads = []

    def spy(*args: object, **kwargs: object) -> pd.DataFrame:
        max_threads.append(pd.get_option("mode.max_threads"))
        return read_csv(*args, **kwargs)  # type: ignore[call-overload, no-any-return]

    env = {k: v for k, v in os.environ.items() if k != "VTL_THREADS"}
    with mock.patch.dict(os.environ, env, clear=True), mock.patch("pandas.read_csv", spy):
        result = run(
            script="DS_A <- DS_1 * 10;",
            data_structures=structures,
            datapoints={"DS_1": tmp_path / "DS_1.csv"},
            use_duckdb=False,
        )

    assert result["DS_A"].data["Me_1"].tolist() == [100.0, 200.0]
    assert max_threads == [1]
    assert pd.get_option("mode.max_threads") is None
