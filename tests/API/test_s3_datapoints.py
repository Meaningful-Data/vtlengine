"""An S3 URI as the datapoints of run on the DuckDB engine (GH #1423).

https://github.com/Meaningful-Data/vtlengine/issues/1423

The DuckDB engine must hand the URI to DuckDB as written, which reads it through httpfs, and
not look for it on the local disk. As a test cannot reach a bucket, the DuckDB connection is
wrapped so that the statements reading the URI are kept and read a local folder instead.
"""

from contextlib import contextmanager

import duckdb
import pandas as pd
import pytest

import vtlengine.API as api
from vtlengine import run
from vtlengine.Exceptions import DataLoadError

BUCKET = "s3://some-bucket/input"

DATA_STRUCTURES = {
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


class _Bucket:
    """A DuckDB connection whose statements reading BUCKET read a local folder."""

    def __init__(self, conn, folder, reads, error=None):
        self._conn, self._folder, self._error = conn, folder, error
        self.reads = reads

    def __getattr__(self, name):
        return getattr(self._conn, name)

    def _local(self, statement):
        if BUCKET in statement:
            self.reads.append(statement)
            if self._error is not None:
                raise self._error
            statement = statement.replace(BUCKET, self._folder.as_posix())
        return statement

    def execute(self, statement, *args, **kwargs):
        return self._conn.execute(self._local(statement), *args, **kwargs)

    def sql(self, statement, *args, **kwargs):
        return self._conn.sql(self._local(statement), *args, **kwargs)


@pytest.fixture
def bucket(tmp_path, monkeypatch):
    """Runs in an empty working directory, with the bucket in a folder outside it."""
    folder = tmp_path / "bucket"
    folder.mkdir()
    data = pd.DataFrame({"Id_1": [1, 2], "Me_1": [10.0, 20.0]})
    data.to_csv(folder / "DS_1.csv", index=False)
    data.to_parquet(folder / "DS_1.parquet", index=False)
    working_directory = tmp_path / "cwd"
    working_directory.mkdir()
    monkeypatch.chdir(working_directory)
    real_connection = api.configured_connection
    wrapped = {"reads": []}

    @contextmanager
    def connection(*args, **kwargs):
        with real_connection(*args, **kwargs) as conn:
            yield _Bucket(conn, folder, wrapped["reads"], wrapped.get("error"))

    monkeypatch.setattr(api, "configured_connection", connection)
    return working_directory, wrapped


def _run(datapoints):
    return run(
        script="DS_A <- DS_1 * 10;",
        data_structures=DATA_STRUCTURES,
        datapoints=datapoints,
        use_duckdb=True,
    )


@pytest.mark.parametrize(
    "datapoints",
    [f"{BUCKET}/DS_1.csv", {"DS_1": f"{BUCKET}/DS_1.csv"}, [f"{BUCKET}/DS_1.csv"]],
    ids=["path", "dictionary", "list"],
)
def test_csv_uri_is_read_by_duckdb(bucket, datapoints):
    """The URI, given alone, by dataset or in a list, is read by DuckDB as written: no local
    path is looked for, and no local folder named s3: is made. It raised 0-3-1-1 for the
    local path s3:/some-bucket/input/DS_1.csv."""
    working_directory, wrapped = bucket

    result = _run(datapoints)

    assert result["DS_A"].data.sort_values("Id_1")["Me_1"].tolist() == [100.0, 200.0]
    assert wrapped["reads"]
    assert all(f"'{BUCKET}/DS_1.csv'" in statement for statement in wrapped["reads"])
    assert list(working_directory.iterdir()) == []


def test_parquet_uri_is_read_by_duckdb(bucket):
    """A Parquet file is read from its URI as well."""
    _, wrapped = bucket

    result = _run(f"{BUCKET}/DS_1.parquet")

    assert result["DS_A"].data.sort_values("Id_1")["Me_1"].tolist() == [100.0, 200.0]
    assert all(f"'{BUCKET}/DS_1.parquet'" in statement for statement in wrapped["reads"])


@pytest.mark.parametrize("name", ["DS_1.csv", "DS_1.parquet"])
def test_unreadable_uri_raises_0_3_1_20(bucket, name):
    """A file DuckDB cannot read, here one that does not exist, raises 0-3-1-20 with the URI
    and the first line of DuckDB's error, as an S3 output folder that cannot be written raises
    0-3-1-19."""
    _, wrapped = bucket
    wrapped["error"] = duckdb.IOException("HTTP Error: Unable to connect to URL: 404 (Not Found)")

    with pytest.raises(DataLoadError, match=f"Could not read {BUCKET}/{name}: HTTP Error") as error:
        _run(f"{BUCKET}/{name}")
    assert error.value.args[1] == "0-3-1-20"
