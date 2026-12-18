from typing import Any, Iterator
from unittest import mock

import duckdb
import pytest


@pytest.fixture(scope="session", autouse=True)
def single_threaded_test_databases() -> Iterator[None]:
    """
    A DuckDB database opened with no thread settings, as the tests open their own, gets one
    thread: with its default settings DuckDB starts a thread per CPU core for each database,
    and 64 more on DuckDB 2. The databases of the engine give their own settings.
    """
    connect = duckdb.connect

    def one_thread(*args: Any, **kwargs: Any) -> duckdb.DuckDBPyConnection:
        config = {"threads": 1, **(kwargs.pop("config", None) or {})}
        if int(duckdb.__version__.split(".")[0]) >= 2:
            config.setdefault("async_threads", 0)
        return connect(*args, config=config, **kwargs)

    with mock.patch.object(duckdb, "connect", one_thread):
        yield
