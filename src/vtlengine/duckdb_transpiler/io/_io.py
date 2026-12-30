"""
Internal IO functions for DuckDB-based CSV and Parquet loading and saving.

This module contains the core load/save implementations to avoid circular imports.
"""

import csv
import os
import re
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Literal, Optional, Sequence, Tuple, Union

import duckdb
import pandas as pd

from vtlengine._input_types import DatapointsInput
from vtlengine.DataTypes import Date, Integer, Number, String, TimeInterval, TimePeriod
from vtlengine.duckdb_transpiler.io._validation import (
    build_create_table_sql,
    build_csv_column_types,
    build_select_columns,
    build_value_cast,
    check_extra_columns,
    check_missing_identifiers,
    file_name,
    get_column_sql_type,
    handle_sdmx_columns,
    map_duckdb_error,
    sql_trim,
    validate_input_path,
    validate_no_duplicates,
    validate_temporal_columns,
    validate_value_domains,
)
from vtlengine.Exceptions import DataLoadError, InputValidationException
from vtlengine.files.parser import string_value
from vtlengine.files.sdmx_handler import (
    extract_sdmx_dataset_name,
    is_sdmx_csv_file,
    is_sdmx_datapoint_file,
    load_sdmx_datapoints,
)
from vtlengine.Model import Component, Dataset, Role, Scalar
from vtlengine.Utils._duckdb import register_frame
from vtlengine.Utils._number_config import format_scalar_value_for_csv

# A Date value writes its time after the date, with the month and the day allowed to
# be written short, as VALID_DATE_REGEX allows them.
_DATE_WITH_TIME_RE = re.compile(r"^\d{4}-\d{1,2}-\d{1,2}[T ]")


def _skip_load_validation() -> bool:
    """Read VTL_SKIP_LOAD_VALIDATION lazily so mutations after import take effect."""
    return os.environ.get("VTL_SKIP_LOAD_VALIDATION", "").lower() in ("1", "true", "yes")


def _validate_loaded_table(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    components: Dict[str, Component],
) -> None:
    """Validate a loaded DuckDB table after data insertion.

    Runs the shared post-load validation checks:
    1. TimePeriod normalization to canonical format
    2. DWI check (no identifiers → max 1 row)
    3. Duplicate identifier check via GROUP BY HAVING
    4. Temporal type regex validation (TimePeriod, TimeInterval, Duration)
    5. Value domain check (the values of a component defined on one are its values)

    On validation failure, drops the table and re-raises DataLoadError.
    Respects VTL_SKIP_LOAD_VALIDATION (skips checks 2-5 when set).
    """
    skip_validation = _skip_load_validation()

    if not skip_validation:
        try:
            validate_temporal_columns(conn, table_name, components)
        except DataLoadError:
            conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
            raise

    _normalize_time_period_columns(conn, table_name, components)
    _normalize_time_interval_columns(conn, table_name, components)

    if skip_validation:
        return

    try:
        validate_value_domains(conn, table_name, components)

        id_columns = [n for n, c in components.items() if c.role == Role.IDENTIFIER]

        # DWI: no identifiers → max 1 row
        if not id_columns:
            result = conn.execute(f'SELECT COUNT(*) FROM "{table_name}"').fetchone()
            if result and result[0] > 1:
                raise DataLoadError("0-3-1-4", name=table_name)

        # Duplicate check (GROUP BY HAVING), on the normalized values so that two
        # spellings of one period are read as the same Data Point
        validate_no_duplicates(conn, table_name, id_columns)

    except DataLoadError:
        conn.execute(f'DROP TABLE IF EXISTS "{table_name}"')
        raise


def _normalize_time_period_columns(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    components: Dict[str, Component],
) -> None:
    """Normalize TimePeriod columns to the canonical internal representation.

    Converts all accepted input formats (#505) to the canonical format
    from TimePeriodHandler.__str__ using the vtl_period_normalize() macro.
    """
    for comp_name, comp in components.items():
        if comp.data_type == TimePeriod:
            value = sql_trim(f'"{comp_name}"')
            try:
                conn.execute(
                    f'UPDATE "{table_name}" SET "{comp_name}" = '
                    f"vtl_period_normalize({value}) "
                    f'WHERE "{comp_name}" IS NOT NULL AND "{comp_name}" != \'\''
                )
            except duckdb.Error as e:
                raise DataLoadError(
                    "0-3-1-6",
                    name=table_name,
                    column=comp_name,
                    type="Time_Period",
                    error=str(e),
                )


def _normalize_time_interval_columns(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    components: Dict[str, Component],
) -> None:
    """Expand a Time interval written as the year or the month it covers, and store
    it without the space around it.

    2020 covers 2020-01-01/2020-12-31 and 2020-05 covers 2020-05-01/2020-05-31, which
    the pandas loader reads them as; a value already written as a pair of dates is
    left as it is (issue #1066). Every form is read from the value without the space
    around it, the way its check reads it and the way the pandas loader strips it
    before reading, so the value stored is the value that was read (issue #1067).
    """
    for comp_name, comp in components.items():
        if comp.data_type != TimeInterval:
            continue
        value = sql_trim(f'"{comp_name}"')
        year = f"CAST(SUBSTR({value}, 1, 4) AS INTEGER)"
        month = f"CAST(SUBSTR({value}, 6) AS INTEGER)"
        first_day = f"MAKE_DATE({year}, {month}, 1)"
        try:
            conn.execute(
                f'UPDATE "{table_name}" SET "{comp_name}" = CASE '
                f"WHEN regexp_matches({value}, '^\\d{{4}}$') "
                f"THEN {value} || '-01-01/' || {value} || '-12-31' "
                f"WHEN regexp_matches({value}, '^\\d{{4}}-[0-1]?\\d$') "
                f"THEN strftime({first_day}, '%Y-%m-%d') || '/' "
                f"|| strftime(LAST_DAY({first_day}), '%Y-%m-%d') "
                f"ELSE {value} END "
                f'WHERE "{comp_name}" IS NOT NULL AND "{comp_name}" != \'\''
            )
        except duckdb.Error as e:
            raise DataLoadError(
                "0-3-1-6",
                name=table_name,
                column=comp_name,
                type="Time",
                error=str(e),
            )


def _cast_probe(
    conn: duckdb.DuckDBPyConnection,
    read_expr: str,
    components: Dict[str, Component],
    select_cols: List[str],
) -> Optional[Callable[[str], bool]]:
    """Whether reading one column on its own fails, so a failure DuckDB reports
    without naming a column is traced back to the column that caused it.

    One expression was built per component, in the same order, so every column is
    read back through the very expression the load used, over the same file.
    COUNT() reads each value without holding the column in memory.
    """
    if not read_expr or len(select_cols) != len(components):
        return None
    expressions = dict(zip(components, select_cols))

    def fails(comp_name: str) -> bool:
        try:
            conn.execute(
                f'SELECT COUNT("{comp_name}") FROM (SELECT {expressions[comp_name]} {read_expr})'
            )
            return False
        except duckdb.Error:
            return True

    return fails


def _detect_csv_format(
    conn: duckdb.DuckDBPyConnection,
    csv_path: Union[Path, str],
    expected_columns: Optional[List[str]] = None,
) -> str:
    """Detect CSV delimiter, quote and escape using sniff_csv.

    Returns a string of read_csv format options (e.g. "delim=',', quote='\"', escape='\"'").
    Falls back to defaults if sniffing fails or produces unreliable results.

    Fast path: if every name in ``expected_columns`` appears in the header parsed
    with the default ``,`` delimiter, skip the costly ``sniff_csv`` round-trips.
    """
    if expected_columns and isinstance(csv_path, Path):
        try:
            with open(csv_path, newline="", encoding="utf-8-sig") as f:
                reader = csv.reader(f, delimiter=",")
                header = next(reader, [])
            header_set = {h.strip() for h in header}
            if len(header) >= 1 and all(col in header_set for col in expected_columns):
                # Standard RFC 4180 format. Match what sniff_csv returns for
                # well-formed CSVs (double-quote as both quote and escape).
                return "delim=',', quote='\"', escape='\"'"
        except (OSError, UnicodeDecodeError, StopIteration):
            pass

    try:
        sniff_result = conn.execute(
            f'SELECT "Delimiter", "Quote", "Escape" FROM sniff_csv(\'{csv_path}\')'
        ).fetchone()
    except duckdb.Error:
        return "delim=','"

    if not sniff_result:
        return "delim=','"

    csv_delimiter = sniff_result[0] or ","
    csv_quote = sniff_result[1] or ""
    csv_escape = sniff_result[2] or ""

    # Validate: read header with sniffed delimiter and compare to auto_detect
    try:
        auto_cols = conn.sql(
            f"SELECT * FROM read_csv('{csv_path}', header=true, auto_detect=true,"
            f" null_padding=true) LIMIT 0"
        ).columns

        sniff_cols = conn.sql(
            f"SELECT * FROM read_csv('{csv_path}', header=true, auto_detect=true,"
            f" delim='{csv_delimiter}', null_padding=true) LIMIT 0"
        ).columns

        if list(sniff_cols) != list(auto_cols):
            # Sniffed delimiter disagrees with auto_detect — fall back to auto_detect delimiter
            csv_delimiter = ","
    except duckdb.Error:
        csv_delimiter = ","

    fmt_parts = [f"delim='{csv_delimiter}'"]
    if csv_quote and csv_quote != "(empty)":
        esc_quote = csv_quote.replace("'", "\\'")
        fmt_parts.append(f"quote='{esc_quote}'")
    if csv_escape and csv_escape != "(empty)":
        esc_escape = csv_escape.replace("'", "\\'")
        fmt_parts.append(f"escape='{esc_escape}'")
    return ", ".join(fmt_parts)


@contextmanager
def _s3_read_errors(path: Union[Path, str]) -> Iterator[None]:
    """A DuckDB error reading an S3 file, such as one that does not exist, no credentials or
    no network to install httpfs, raises 0-3-1-20, as one writing an S3 file raises 0-3-1-19."""
    try:
        yield
    except duckdb.Error as error:
        if not is_s3_uri(path):
            raise
        raise DataLoadError("0-3-1-20", file=path, error=str(error).splitlines()[0]) from error


def _csv_header(
    conn: duckdb.DuckDBPyConnection, file_path: Union[Path, str], delimiter: str
) -> List[str]:
    """The column names in the first line of a CSV file, of an S3 URI read through DuckDB."""
    if isinstance(file_path, Path):
        try:
            with open(file_path, newline="", encoding="utf-8-sig") as f:
                return next(csv.reader(f, delimiter=delimiter), [])
        except UnicodeDecodeError:
            raise InputValidationException(code="0-1-2-5", file=file_path.name) from None
    with _s3_read_errors(file_path):
        row = conn.execute(
            f"SELECT * FROM read_csv('{file_path}', header=false, all_varchar=true, "
            f"delim='{delimiter}') LIMIT 1"
        ).fetchone()
    return ["" if value is None else value for value in row] if row else []


def _read_parquet_columns(
    conn: duckdb.DuckDBPyConnection,
    file_path: Union[Path, str],
) -> Tuple[List[str], Dict[str, str]]:
    """Read the column list and column types of a parquet file via a zero-row scan."""
    with _s3_read_errors(file_path):
        rel = conn.sql(f"SELECT * FROM read_parquet('{file_path}') LIMIT 0")
        return list(rel.columns), {name: str(t) for name, t in zip(rel.columns, rel.types)}


# A Date value writes its time after the date, with the month and the day allowed to be
# written short, as VALID_DATE_REGEX allows them. Read by DuckDB, not by Python.
_SQL_DATE_WITH_TIME = r"^\d{4}-\d{1,2}-\d{1,2}[T ]"


def _parquet_date_type_overrides(
    conn: duckdb.DuckDBPyConnection,
    file_path: Union[Path, str],
    components: Dict[str, Component],
    column_types: Dict[str, str],
) -> Dict[str, str]:
    """The Date columns a parquet file needs stored as TIMESTAMP.

    Every Date column was created as DATE whatever the file held, so a value carrying
    a time was cast down to the bare date, which is what the CSV path and the DataFrame
    path both keep. A column the file types as a timestamp is stored as
    one; a column of text is read the way the CSV path reads it, by looking for a time
    written after the date. ``column_types`` is the name -> DuckDB type mapping the
    caller already read from the file's zero-row scan.
    """
    overrides: Dict[str, str] = {}
    text_columns = []
    for comp_name, comp in components.items():
        column_type = column_types.get(comp_name)
        if comp.data_type != Date or column_type is None:
            continue
        if "TIMESTAMP" in column_type:
            overrides[comp_name] = "TIMESTAMP"
        elif column_type == "VARCHAR":
            text_columns.append(comp_name)

    if text_columns:
        checks = ", ".join(
            f"MAX(CASE WHEN regexp_matches(\"{name}\", '{_SQL_DATE_WITH_TIME}') THEN 1 ELSE 0 END)"
            for name in text_columns
        )
        row = conn.execute(f"SELECT {checks} FROM read_parquet('{file_path}')").fetchone()
        if row is not None:
            overrides.update(
                {name: "TIMESTAMP" for name, has_time in zip(text_columns, row) if has_time}
            )
    return overrides


def load_datapoints_duckdb(
    conn: duckdb.DuckDBPyConnection,
    components: Dict[str, Component],
    dataset_name: str,
    file_path: Optional[Union[Path, str]] = None,
) -> duckdb.DuckDBPyRelation:
    """
    Load CSV data into DuckDB table with optimized validation.

    Validation Strategy:
    1. CREATE TABLE with NOT NULL constraints (no PRIMARY KEY for memory efficiency)
    2. Load CSV with explicit types → DuckDB validates types on load
    3. Post-hoc duplicate check via GROUP BY HAVING COUNT > 1
    4. Temporal types validated via regex (TimePeriod, TimeInterval, Duration)
    5. DWI check (no identifiers → max 1 row)

    Args:
        conn: DuckDB connection
        components: Dataset component definitions
        dataset_name: Name for the table
        file_path: Path to input file (None for empty table)

    Returns:
        DuckDB relation pointing to the created table

    Raises:
        DataLoadError: If validation fails
    """
    # Handle empty dataset
    if file_path is None:
        return _create_empty_table(conn, components, dataset_name)

    # A path that does not exist names data that never arrived, which validate_input_path
    # reports; only the absence of a path at all is an empty dataset (issue #1061). An S3 URI
    # is handed to DuckDB as written.
    if not is_s3_uri(file_path):
        file_path = Path(file_path)
        validate_input_path(file_path)

    if Path(file_name(file_path)).suffix.lower() == ".parquet":
        return _load_parquet(conn, components, dataset_name, file_path)

    # Get identifier columns (needed for duplicate validation)
    id_columns = [n for n, c in components.items() if c.role == Role.IDENTIFIER]

    # For CSV, Date columns use TIMESTAMP as safe default (can't inspect values cheaply)
    csv_date_overrides = {n: "TIMESTAMP" for n, c in components.items() if c.data_type == Date}

    # 1. Create table (NOT NULL only, no PRIMARY KEY)
    conn.execute(build_create_table_sql(dataset_name, components, csv_date_overrides))

    # Kept out of the try so a failure before the read can still be reported
    read_expr = ""
    select_cols: List[str] = []

    try:
        # 2. Detect CSV format (delimiter, quote, escape) using sniff_csv.
        # Pass expected component names so the fast-path can skip sniffing
        # when the header already parses cleanly with a comma delimiter.
        _sniffed_fmt = _detect_csv_format(conn, file_path, expected_columns=list(components.keys()))

        sniffed_delim = _sniffed_fmt.split("'")[1] if "delim=" in _sniffed_fmt else ","
        csv_columns = _csv_header(conn, file_path, sniffed_delim)

        if not csv_columns:
            raise InputValidationException(code="0-1-1-17", file=file_name(file_path))

        if len(set(csv_columns)) != len(csv_columns):
            duplicates = list({item for item in csv_columns if csv_columns.count(item) > 1})
            raise InputValidationException(
                code="0-1-2-3",
                element_type="Columns",
                element=f"{', '.join(duplicates)}",
            )

        # 4. Handle SDMX-CSV special columns
        keep_columns = handle_sdmx_columns(csv_columns, components)

        # Check required identifier columns exist, and that no other column is left.
        # An SDMX file does not reach here: extract_datapoint_paths reads it with
        # pysdmx and hands over a DataFrame.
        check_missing_identifiers(id_columns, keep_columns, file_path)
        check_extra_columns(keep_columns, components, dataset_name)

        # 5. Build column type mapping and SELECT expressions
        csv_dtypes = build_csv_column_types(components, keep_columns)
        select_cols = build_select_columns(
            components, keep_columns, csv_dtypes, dataset_name, csv_date_overrides
        )

        # 6. Build type string for read_csv (must include ALL CSV columns)
        # Include extra SDMX columns (DATAFLOW, ACTION, etc.) as VARCHAR so
        # the columns parameter matches the actual CSV column count.
        all_csv_dtypes = dict(csv_dtypes)
        for col in csv_columns:
            if col not in all_csv_dtypes:
                all_csv_dtypes[col] = "VARCHAR"
        # Preserve original CSV column order for read_csv
        ordered_dtypes = {col: all_csv_dtypes[col] for col in csv_columns if col in all_csv_dtypes}
        type_str = ", ".join(f"'{k}': '{v}'" for k, v in ordered_dtypes.items())

        # 7. Build filter for SDMX ACTION column, which only an SDMX-CSV file carries
        action_filter = ""
        if "ACTION" in csv_columns and "ACTION" not in keep_columns:
            action_filter = 'WHERE "ACTION" != \'D\' OR "ACTION" IS NULL'

        # 8. Execute INSERT
        def csv_read(parallel: bool) -> str:
            return f"""
            FROM read_csv(
                '{file_path}',
                header=true,
                columns={{{type_str}}},
                auto_detect=false,
                {_sniffed_fmt},
                null_padding=true,
                parallel={str(parallel).lower()},
                ignore_errors=false
            )
            {action_filter}
        """

        def insert(read: str) -> None:
            conn.execute(f'INSERT INTO "{dataset_name}" SELECT {", ".join(select_cols)} {read}')

        read_expr = csv_read(parallel=True)
        try:
            insert(read_expr)
        except duckdb.Error as e:
            if "quoted new lines" not in str(e):
                raise
            # A value with a line break between quotes, which the pandas loader reads, is read
            # by the serial reader only, as the parallel one refuses it with null_padding
            # (issue #1352)
            read_expr = csv_read(parallel=False)
            insert(read_expr)

    except duckdb.Error as e:
        conn.execute(f'DROP TABLE IF EXISTS "{dataset_name}"')
        raise map_duckdb_error(
            e, dataset_name, components, _cast_probe(conn, read_expr, components, select_cols)
        )
    except Exception:
        conn.execute(f'DROP TABLE IF EXISTS "{dataset_name}"')
        raise

    # Post-load: normalize TimePeriod + validate constraints
    _validate_loaded_table(conn, dataset_name, components)

    return conn.table(dataset_name)


def _create_empty_table(
    conn: duckdb.DuckDBPyConnection,
    components: Dict[str, Component],
    table_name: str,
) -> duckdb.DuckDBPyRelation:
    """Create empty table with proper schema."""
    conn.execute(build_create_table_sql(table_name, components))
    return conn.table(table_name)


def _load_parquet(
    conn: duckdb.DuckDBPyConnection,
    components: Dict[str, Component],
    dataset_name: str,
    file_path: Union[Path, str],
) -> duckdb.DuckDBPyRelation:
    """Load a Parquet file into a DuckDB table via read_parquet."""
    id_columns = [n for n, c in components.items() if c.role == Role.IDENTIFIER]

    # Kept out of the try so a failure can be traced back to the column that caused it
    read_expr = ""
    select_exprs: List[str] = []

    try:
        parquet_cols, parquet_types = _read_parquet_columns(conn, file_path)

        if len(set(parquet_cols)) != len(parquet_cols):
            duplicates = list({item for item in parquet_cols if parquet_cols.count(item) > 1})
            raise InputValidationException(
                code="0-1-2-3",
                element_type="Columns",
                element=f"{', '.join(duplicates)}",
            )

        keep_columns = handle_sdmx_columns(parquet_cols, components)
        check_missing_identifiers(id_columns, keep_columns, file_path)
        check_extra_columns(keep_columns, components, dataset_name)

        # The table is created once the file has been read, so a Date column holding a
        # time is created as a TIMESTAMP and keeps it (issue #895).
        date_overrides = _parquet_date_type_overrides(conn, file_path, components, parquet_types)
        conn.execute(build_create_table_sql(dataset_name, components, date_overrides))

        select_exprs = _build_dataframe_select_columns(
            components,
            dataset_name,
            df_columns=parquet_cols,
            type_overrides=date_overrides,
            source_types=parquet_types,
        )

        action_filter = ""
        if "ACTION" in parquet_cols and "ACTION" not in keep_columns:
            action_filter = 'WHERE "ACTION" != \'D\' OR "ACTION" IS NULL'

        col_list = ", ".join(f'"{c}"' for c in components)
        read_expr = f"FROM read_parquet('{file_path}') {action_filter}"
        select_list = ", ".join(select_exprs)
        conn.execute(f'INSERT INTO "{dataset_name}" ({col_list}) SELECT {select_list} {read_expr}')

    except duckdb.Error as e:
        conn.execute(f'DROP TABLE IF EXISTS "{dataset_name}"')
        raise map_duckdb_error(
            e, dataset_name, components, _cast_probe(conn, read_expr, components, select_exprs)
        )
    except Exception:
        conn.execute(f'DROP TABLE IF EXISTS "{dataset_name}"')
        raise

    _validate_loaded_table(conn, dataset_name, components)
    return conn.table(dataset_name)


def save_datapoints_duckdb(
    conn: duckdb.DuckDBPyConnection,
    dataset_name: str,
    output_path: Union[Path, str],
    delete_after_save: bool = True,
    select_sql: Optional[str] = None,
    output_format: Literal["csv", "parquet"] = "csv",
) -> None:
    """Save dataset to disk using DuckDB's COPY TO.

    Args:
        conn: DuckDB connection.
        dataset_name: Name of the table to save.
        output_path: Directory path where the file will be saved.
        delete_after_save: If True, drop the table after saving.
        select_sql: Optional SELECT query whose rows are saved. When provided,
            COPY runs against ``(select_sql)``; otherwise the raw table is dumped.
        output_format: ``"csv"`` (default) or ``"parquet"``. Determines the
            file extension and the COPY options used.
    """
    if output_format not in ("csv", "parquet"):
        raise InputValidationException(
            code="0-1-1-16",
            value=output_format,
            valid_options="csv, parquet",
        )

    # A local output folder is created with the first result written, so an input that fails
    # to load creates none, as on the pandas engine (issue #1349); an S3 URI is written through
    # DuckDB (issue #1361)
    if not is_s3_uri(output_path):
        Path(output_path).mkdir(parents=True, exist_ok=True)
    output_file = output_target(output_path, f"{dataset_name}.{output_format}")

    source = f"({select_sql})" if select_sql else f'"{dataset_name}"'

    if output_format == "parquet":
        copy_options = "(FORMAT PARQUET)"
    else:
        copy_options = "WITH (HEADER true, DELIMITER ',')"

    _copy_to(conn, f"COPY {source} TO '{output_file}' {copy_options}", output_file)

    if delete_after_save:
        conn.execute(f'DROP TABLE IF EXISTS "{dataset_name}"')


def is_s3_uri(output_path: Union[Path, str]) -> bool:
    return isinstance(output_path, str) and output_path.startswith("s3://")


def output_target(output_path: Union[Path, str], file_name: str) -> str:
    """Where a result file is written: in an S3 URI as written, which DuckDB writes through
    httpfs, or in a local folder."""
    if is_s3_uri(output_path):
        return f"{str(output_path).rstrip('/')}/{file_name}"
    return str(Path(output_path) / file_name)


def _copy_to(conn: duckdb.DuckDBPyConnection, statement: str, target: str) -> None:
    try:
        conn.execute(statement)
    except duckdb.IOException as error:
        raise DataLoadError("0-3-1-19", file=target, error=str(error).splitlines()[0]) from error


def save_scalars_duckdb(
    conn: duckdb.DuckDBPyConnection,
    scalars: Dict[str, Scalar],
    output_path: Union[Path, str],
) -> None:
    """Save scalar results to a _scalars.csv file, through DuckDB in an S3 URI.

    Args:
        conn: DuckDB connection
        scalars: Dict mapping scalar names to Scalar objects
        output_path: Directory path or S3 URI where _scalars.csv will be saved
    """
    if not scalars:
        return
    rows = [
        (name, None if scalar.value is None else format_scalar_value_for_csv(scalar.value))
        for name, scalar in sorted(scalars.items(), key=lambda item: item[0])
    ]
    file_path = output_target(output_path, "_scalars.csv")
    if is_s3_uri(output_path):
        conn.register("_vtl_scalars", pd.DataFrame(rows, columns=["name", "value"], dtype=object))
        try:
            _copy_to(
                conn,
                f"COPY _vtl_scalars TO '{file_path}' WITH (HEADER true, DELIMITER ',')",
                file_path,
            )
        finally:
            conn.unregister("_vtl_scalars")
        return
    Path(output_path).mkdir(parents=True, exist_ok=True)
    with open(file_path, "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["name", "value"])
        writer.writerows((name, "" if value is None else value) for name, value in rows)


# The files a directory of datapoints is read from: what the pandas engine reads,
# plus the Parquet files only this engine can.
DATAPOINT_SUFFIXES = (".csv", ".xml", ".parquet")


def _as_datapoint_path(value: Any) -> Union[Path, str]:
    """The Path a datapoint input stands for, or the S3 URI as written, which DuckDB reads
    through httpfs. Anything else, such as a DataFrame in a list, is rejected with 0-1-1-2, as
    the pandas engine rejects it (issue #1349)."""
    if not isinstance(value, (str, Path)):
        raise InputValidationException(code="0-1-1-2", input=value, message="Input must be a Path")
    if is_s3_uri(value):
        return value
    return Path(value) if isinstance(value, str) else value


def _datapoint_files(path: Union[Path, str]) -> Sequence[Union[Path, str]]:
    """The files a datapoint path stands for.

    A path that does not exist is rejected rather than read as no data at all, and a
    directory stands for the datapoint files in it, as the pandas engine reads them. An S3
    URI stands for the one file DuckDB reads.
    """
    if isinstance(path, str):
        return [path]
    if not path.exists():
        raise DataLoadError(code="0-3-1-1", file=path)
    if not path.is_dir():
        return [path]
    return sorted(f for f in path.iterdir() if f.suffix.lower() in DATAPOINT_SUFFIXES)


def _sdmx_dataframe(
    path: Path, name: Optional[str], input_datasets: Dict[str, Dataset]
) -> Optional[Tuple[str, pd.DataFrame]]:
    """Read a path with pysdmx where it holds SDMX data, whichever the format.

    SDMX-ML, SDMX-JSON and SDMX-CSV are all read by pysdmx, so this engine loads
    them the way the pandas engine does (issue #1052). The formats that name their
    structure resolve a dataset name from it; an SDMX-CSV file is named after the
    file, as a plain CSV one is.
    """
    if path.suffix.lower() == ".parquet":
        return None
    try:
        if is_sdmx_datapoint_file(path):
            resolved = name or extract_sdmx_dataset_name(path)
        else:
            resolved = name or path.stem
            if resolved not in input_datasets:
                return None
            if not is_sdmx_csv_file(path, input_datasets[resolved].components):
                return None
        if resolved not in input_datasets:
            return None
        components = input_datasets[resolved].components
        data = load_sdmx_datapoints(components, resolved, path)
        # pysdmx reads every cell as text, so an empty one arrives as an empty string
        # rather than as no value. Only a String Component can hold one, which is what
        # the pandas engine reads from the same file.
        for column, comp in components.items():
            if column in data.columns and comp.data_type is not String:
                data[column] = data[column].replace("", None)
        return resolved, data
    except Exception:
        return None


def extract_datapoint_paths(
    datapoints: Optional[DatapointsInput],
    input_datasets: Dict[str, Dataset],
) -> Tuple[Optional[Dict[str, Union[Path, str]]], Dict[str, pd.DataFrame]]:
    """
    Extract CSV paths and DataFrames from datapoints without pandas validation.

    This function is optimized for DuckDB execution - it only extracts paths
    without loading or validating data. DuckDB will validate during its native CSV load.

    An input that names no dataset, or a path that does not exist, is rejected here
    rather than read as an empty dataset, as the pandas engine rejects it.

    Args:
        datapoints: Dict of DataFrames/paths, list of paths, or single path
        input_datasets: Dict of input dataset structures (for validation)

    Returns:
        Tuple of (path_dict, dataframe_dict):
        - path_dict: Dict mapping dataset names to CSV Paths (None if no paths)
        - dataframe_dict: Dict mapping dataset names to DataFrames (for direct registration)

    Raises:
        InputValidationException: If dataset name not found in structures
        DataLoadError: If a datapoint path does not exist
    """
    if datapoints is None:
        return None, {}

    path_dict: Dict[str, Union[Path, str]] = {}
    df_dict: Dict[str, pd.DataFrame] = {}

    def add_path(path: Union[Path, str], name: Optional[str]) -> None:
        """Resolve one file to the dataset it holds. An S3 URI is a CSV or Parquet file that
        DuckDB reads, named after the file."""
        loaded = None if isinstance(path, str) else _sdmx_dataframe(path, name, input_datasets)
        if loaded is not None:
            df_dict[loaded[0]] = loaded[1]
            return
        resolved = name or Path(file_name(path)).stem
        if resolved not in input_datasets:
            raise InputValidationException(code="0-1-2-9", name=resolved)
        path_dict[resolved] = path

    # Handle dictionary input
    if isinstance(datapoints, dict):
        for name, value in datapoints.items():
            if name not in input_datasets:
                raise InputValidationException(code="0-1-2-9", name=name)

            if isinstance(value, pd.DataFrame):
                # Store DataFrame for direct DuckDB registration
                df_dict[name] = value
                continue
            if not isinstance(value, (str, Path)):
                # Each value says where one dataset's Data Points are, and either kind
                # may sit beside the other, so what is refused is a value that names no
                # Data Points at all. Both engines say this (issues #1061 and #1072).
                raise InputValidationException(
                    f"Invalid datapoint for {name}. Must be DataFrame, Path, or string."
                )
            # A dictionary names one file per dataset, so a directory is no more a
            # datapoint file here than a missing path is, as the pandas engine reads it.
            path = _as_datapoint_path(value)
            if isinstance(path, Path):
                validate_input_path(path)
            add_path(path, name)
        return path_dict if path_dict else None, df_dict

    # Handle list of paths
    if isinstance(datapoints, list):
        for item in datapoints:
            for file_path in _datapoint_files(_as_datapoint_path(item)):
                add_path(file_path, None)
        return path_dict if path_dict else None, df_dict

    # Handle single path
    for file_path in _datapoint_files(_as_datapoint_path(datapoints)):
        add_path(file_path, None)
    return path_dict if path_dict else None, df_dict


def _carries_a_time(value: object) -> bool:
    """Whether a Date input value writes a time beside the date.

    A value is read the way the Date check reads it, rather than by looking for a
    separator at a fixed place in text: a month or a day written short moved it
    along, and a column pandas had already parsed carried no text to look at, so
    either one was stored as a DATE and lost the time it held.
    """
    if isinstance(value, str):
        return bool(_DATE_WITH_TIME_RE.match(value.strip()))
    if isinstance(value, datetime):
        return (value.hour, value.minute, value.second, value.microsecond) != (0, 0, 0, 0)
    return False


def _detect_date_type_overrides(
    df: pd.DataFrame, components: Dict[str, Component]
) -> Dict[str, str]:
    """Determine which Date columns need TIMESTAMP instead of DATE.

    A Date column holding a value that writes a time is stored as TIMESTAMP to keep
    that time; a column of bare dates is stored as DATE.
    """
    overrides: Dict[str, str] = {}
    for comp_name, comp in components.items():
        if comp.data_type != Date or comp_name not in df.columns:
            continue
        if any(_carries_a_time(val) for val in df[comp_name].dropna()):
            overrides[comp_name] = "TIMESTAMP"
    return overrides


def _is_string_like(source_type: str) -> bool:
    """A VARCHAR source column, or an ENUM one (a pandas categorical), holds text."""
    return "VARCHAR" in source_type or source_type.startswith("ENUM")


def _boolean_as_number(value: Any) -> Any:
    """A Python boolean as the number 1 or 0, any other value as it is."""
    return int(value) if pd.api.types.is_bool(value) else value


def _write_python_booleans(df: pd.DataFrame, components: Dict[str, Component]) -> None:
    """Write the Python booleans of a column of mixed values as its type reads them.

    DuckDB reads a column of booleans as BOOLEAN, which casts to true and false, and to
    1 and 0, but writes the booleans of a column of mixed values with str(), as True and
    False, which no number reads. A boolean is true or false in a String, and 1 or 0 in
    an Integer or a Number, on both engines (issue #1284). Only a column of mixed values
    is rewritten, so a column of text or of numbers is left as it is.
    """
    for comp_name, comp in components.items():
        if comp.data_type not in (String, Integer, Number) or comp_name not in df.columns:
            continue
        if pd.api.types.infer_dtype(df[comp_name], skipna=True).startswith("mixed"):
            convert = string_value if comp.data_type == String else _boolean_as_number
            df[comp_name] = df[comp_name].map(convert, na_action="ignore")


def _build_dataframe_select_columns(
    components: Dict[str, Component],
    dataset_name: str,
    df_columns: Optional[List[str]] = None,
    type_overrides: Optional[Dict[str, str]] = None,
    source_types: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Build SELECT expressions with explicit CAST for DataFrame → DuckDB table insertion.

    Each value is read by ``build_value_cast``, as the CSV loading path reads it
    (load_datapoints_duckdb), so a DataFrame, a Parquet file and a CSV file are read on
    the rules of the pandas loader: a plain cast rounded 1.5 into an Integer and read a
    boolean as a Number (issue #1284).
    A missing column is filled with NULL, and, when the component is not nullable,
    reported as missing the way the CSV path and the pandas loader report it: filling
    it left a DataFrame with no rows loading a structure it did not carry.
    ``source_types`` maps source column names to their DuckDB types; a column absent
    from it is assumed to be VARCHAR.
    """
    df_col_set = set(df_columns) if df_columns is not None else None
    overrides = type_overrides or {}
    src_types = source_types or {}
    exprs: List[str] = []
    for comp_name, comp in components.items():
        target_type = overrides.get(comp_name, get_column_sql_type(comp))
        if df_col_set is not None and comp_name not in df_col_set:
            if not comp.nullable:
                raise DataLoadError("0-3-1-5", name=dataset_name, comp_name=comp_name)
            exprs.append(f'CAST(NULL AS {target_type}) AS "{comp_name}"')
            continue
        source_type = src_types.get(comp_name, "VARCHAR").upper()
        value = f'"{comp_name}"'
        if _is_string_like(source_type):
            # Text is read as VARCHAR, a pandas categorical (ENUM) as well. An empty
            # string is a null for every type but String, as the pandas loader reads it
            # and as an empty CSV field loads.
            value = f"CAST({value} AS VARCHAR)"
            if comp.data_type != String:
                value = f"NULLIF({value}, '')"
            source_type = "VARCHAR"
        exprs.append(f'{build_value_cast(value, comp, target_type, source_type)} AS "{comp_name}"')
    return exprs


def register_dataframes(
    conn: duckdb.DuckDBPyConnection,
    dataframes: Dict[str, pd.DataFrame],
    input_datasets: Dict[str, Dataset],
) -> None:
    """
    Register DataFrames directly with DuckDB connection.

    Creates tables from DataFrames with proper schema based on dataset components.

    Args:
        conn: DuckDB connection
        dataframes: Dict mapping dataset names to DataFrames
        input_datasets: Dict of input dataset structures
    """
    for name, df in dataframes.items():
        if name not in input_datasets:
            continue

        components = input_datasets[name].components

        # Normalize the column names the way the pandas loader does (_validate_pandas):
        # labels become str and a leading UTF-8 BOM is dropped (a DataFrame built from a
        # BOM-encoded CSV without utf-8-sig decoding carries it on its first column).
        # A shallow copy keeps the caller's DataFrame untouched without copying its data.
        df = df.copy(deep=False)
        df.columns = pd.Index([str(col).removeprefix("\ufeff") for col in df.columns])

        # A DataFrame carries its columns as they are, so the SDMX markers are taken
        # out before what is left is checked against the DataStructure.
        check_extra_columns(handle_sdmx_columns(list(df.columns), components), components, name)

        _write_python_booleans(df, components)

        # Detect Date columns that contain time values → TIMESTAMP instead of DATE
        type_overrides = _detect_date_type_overrides(df, components)

        # Create table with proper schema
        conn.execute(build_create_table_sql(name, components, type_overrides))

        # Register DataFrame and insert data with explicit type casting
        temp_view = f"_temp_{name}"
        register_frame(conn, temp_view, df)
        select_exprs: List[str] = []
        try:
            source_types = {
                str(row[0]): str(row[1])
                for row in conn.execute(f'DESCRIBE "{temp_view}"').fetchall()
            }
            select_exprs = _build_dataframe_select_columns(
                components, name, list(df.columns), type_overrides, source_types
            )
            col_list = ", ".join(f'"{c}"' for c in components)
            conn.execute(
                f'INSERT INTO "{name}" ({col_list}) '
                f'SELECT {", ".join(select_exprs)} FROM "{temp_view}"'
            )
        except duckdb.Error as e:
            conn.execute(f'DROP TABLE IF EXISTS "{name}"')
            # The column a failed cast belongs to is found by reading each one on its
            # own, as the CSV path does: it was reported as "unknown" (issue #1284)
            probe = _cast_probe(conn, f'FROM "{temp_view}"', components, select_exprs)
            raise map_duckdb_error(e, name, components, probe)
        finally:
            conn.unregister(temp_view)

        # Post-load: normalize TimePeriod + validate constraints
        _validate_loaded_table(conn, name, components)
