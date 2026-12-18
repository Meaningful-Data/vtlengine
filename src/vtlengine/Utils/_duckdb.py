"""The DuckDB database the pandas engine's operators query their frames in."""

import os
import threading
from contextlib import contextmanager
from typing import Dict, Iterator, Optional, Tuple

import duckdb
import pandas as pd
import pyarrow as pa

# DuckDB 2 adds async_threads, 64 by default, for tasks such as the uploads to S3
_HAS_ASYNC_THREADS = int(duckdb.__version__.split(".")[0]) >= 2


def thread_settings() -> Dict[str, int]:
    """
    The thread settings of every DuckDB database a run opens, from VTL_THREADS (1 by default).

    DuckDB starts ``threads - 1`` worker threads, and the async ones are as many. The variable
    is read on every call, so a value set after ``import vtlengine`` applies to the next run.
    """
    threads = int(os.getenv("VTL_THREADS", "1"))
    settings = {"threads": threads}
    if _HAS_ASYNC_THREADS:
        settings["async_threads"] = threads - 1
    return settings


def register_frame(conn: duckdb.DuckDBPyConnection, name: str, frame: pd.DataFrame) -> None:
    """
    Register a DataFrame on a connection, for a query to read it under a name.

    DuckDB reads a DataFrame with Arrow-backed columns as the Arrow table pyarrow makes of it,
    which pyarrow makes on a thread per column. The table is made here instead, in the same
    way but on the threads of VTL_THREADS.
    """
    if any(isinstance(dtype, pd.ArrowDtype) for dtype in frame.dtypes):
        table = pa.Table.from_pandas(frame, nthreads=thread_settings()["threads"])
        conn.register(name, table)
    else:
        conn.register(name, frame)


class _ProcessDatabase:
    """One in-memory database per process, opened when first needed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        # The process that opened the database: a child made by os.fork() opens its own
        self._pid: Optional[int] = None
        # The thread settings it was opened with: other ones open another database
        self._settings: Optional[Dict[str, int]] = None
        self.connection: Optional[duckdb.DuckDBPyConnection] = None

    def cursor(self) -> Tuple[duckdb.DuckDBPyConnection, duckdb.DuckDBPyConnection]:
        """A new connection to the database, with the database's own connection."""
        settings = thread_settings()
        with self._lock:
            if self.connection is None or self._pid != os.getpid() or self._settings != settings:
                self._pid = os.getpid()
                self._settings = settings
                self.connection = duckdb.connect(database=":memory:", config={**settings})
            return self.connection, self.connection.cursor()

    def discard(self, database: duckdb.DuckDBPyConnection) -> None:
        """Forget the database, unless another one has replaced it already."""
        with self._lock:
            if self.connection is database:
                self.connection = None


_database = _ProcessDatabase()


@contextmanager
def query_connection() -> Iterator[duckdb.DuckDBPyConnection]:
    """
    A connection of its own to the in-memory database of the process, for one query.

    Opening a database costs about 10 ms, a connection to an open one a hundredth of a
    millisecond. The frames registered on the connection are private to it and go away
    when it closes, so threads can query at the same time.
    """
    database, conn = _database.cursor()
    try:
        yield conn
    except duckdb.FatalException:
        # DuckDB invalidates a database after a fatal error: the next query opens another
        _database.discard(database)
        raise
    finally:
        conn.close()
