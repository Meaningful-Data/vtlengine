"""
Internal validation helpers for DuckDB CSV and Parquet loading.

This module contains:
- Regex patterns for VTL temporal types
- Error mapping from DuckDB to VTL error codes
- Column type mapping functions
- Table creation and validation helpers
"""

import re
from pathlib import Path
from typing import Callable, Dict, List, Optional, Union

import duckdb

from vtlengine.DataTypes import (
    Boolean,
    Date,
    Duration,
    Integer,
    Number,
    TimeInterval,
    TimePeriod,
)
from vtlengine.DataTypes._time_checking import check_time, check_time_period
from vtlengine.DataTypes.TimeHandling import MAX_YEAR, MIN_YEAR
from vtlengine.Exceptions import DataLoadError, InputValidationException
from vtlengine.Model import Component, Role, component_type_name

# The characters around a value that the pandas loaders take off a Time_Period, a Time
# and a Date, the ones str.strip takes off: spaces, tabs and line breaks (issue #1352).
# DuckDB's TRIM takes off spaces only.
_WHITESPACE = (
    "\t\n\x0b\x0c\r\x1c\x1d\x1e\x1f \x85\xa0\u1680"
    + "".join(chr(c) for c in range(0x2000, 0x200B))
    + "\u2028\u2029\u202f\u205f\u3000"
)


def sql_trim(value_expr: str) -> str:
    """SQL of a text without the whitespace around it, as str.strip takes it off.

    TRIM with a set of characters is many times slower than without, so it runs only on a
    text that starts or ends with one of them.
    """
    edges = " OR ".join(
        f"strpos('{_WHITESPACE}', {side}({value_expr}, 1)) > 0" for side in ("left", "right")
    )
    return f"CASE WHEN {edges} THEN TRIM({value_expr}, '{_WHITESPACE}') ELSE {value_expr} END"


# =============================================================================
# Regex patterns for VTL temporal types (only these need explicit validation)
# =============================================================================

_MONTH = r"(0?[1-9]|1[0-2])"
_WEEK = r"(0?[1-9]|[1-4]\d|5[0-3])"
# A year of four digits, from 1000, which the pandas loader reads for a Time_Period, a Date and a
# Time (issue #1352)
_YEAR = r"[1-9]\d{3}"
_DAY_OF_YEAR = r"(0{0,2}[1-9]|0?[1-9]\d|[12]\d\d|3[0-5]\d|36[0-6])"

TIME_PERIOD_PATTERN = (
    rf"^{_YEAR}$|"  # Year - 2024
    rf"^{_YEAR}A$|"  # Annual - 2024A
    rf"^{_YEAR}[S][1-2]$|"  # Semester - 2024S1
    rf"^{_YEAR}[Q][1-4]$|"  # Quarter - 2024Q1
    rf"^{_YEAR}[M]{_MONTH}$|"  # Month - 2024M01, 2024M1
    rf"^{_YEAR}[W]{_WEEK}$|"  # Week - 2024W01, 2024W1
    rf"^{_YEAR}[D]{_DAY_OF_YEAR}$|"  # Day - 2024D001, 2024D01, 2024D1
    # SDMX Gregorian formats (hyphen-separated)
    rf"^{_YEAR}-{_MONTH}$|"  # Month numeric - 2024-01, 2024-1
    rf"^{_YEAR}-A1$|"  # Annual - 2024-A1
    rf"^{_YEAR}-S[1-2]$|"  # Semester - 2024-S1
    rf"^{_YEAR}-Q[1-4]$|"  # Quarter - 2024-Q1
    rf"^{_YEAR}-M{_MONTH}$|"  # Month - 2024-M01, 2024-M1
    rf"^{_YEAR}-W{_WEEK}$|"  # Week - 2024-W01, 2024-W1
    rf"^{_YEAR}-D{_DAY_OF_YEAR}$|"  # Day - 2024-D001, 2024-D01, 2024-D1
    rf"^{_YEAR}-{_MONTH}-(0?[1-9]|[1-2][0-9]|3[0-1])$"  # Full date - 2024-01-15, 2024-1-5
)

# A Time interval is written as a pair of dates, or as the year or the month it covers,
# which the pandas loader expands into that pair (issue #1066).
TIME_INTERVAL_PATTERN = (
    rf"^{_YEAR}-\d{{2}}-\d{{2}}(T\d{{2}}:\d{{2}}:\d{{2}})?/"
    rf"{_YEAR}-\d{{2}}-\d{{2}}(T\d{{2}}:\d{{2}}:\d{{2}})?$|"
    rf"^{_YEAR}$|"  # Year - 2020, covering it whole
    rf"^{_YEAR}-[0-1]?\d$"  # Month - 2020-05, 2020-5, covering it whole
)

DURATION_PATTERN = r"^(A|S|Q|M|W|D)$"  # Year, Semester, Quarter, Month, Week, Day

# Canonical Date/datetime input format shared by the CSV and DataFrame loaders and
# kept in sync with the pandas validator (_time_checking._STRICT_DATETIME_RE):
# a bare date, or a date + (T|space) + complete HH:MM:SS + optional fractional seconds
# + optional timezone (+HH:MM or Z). Month/day allow 1-2 digits (DuckDB casts them).
# A compact date, 20200115, is read as well, as the pandas loader reads it (issue #1284).
VALID_DATE_REGEX = (
    r"^\d{8}$|"
    r"^\d{4}-\d{1,2}-\d{1,2}"
    r"([ T]([01]\d|2[0-3]):[0-5]\d:[0-5]\d(\.\d+)?([+-]\d{2}:\d{2}|Z)?)?$"
)

# A Date runs from the year 1000 to 9999, which the pandas loader reads it under, and
# reports apart from a value of the wrong shape (issues #1065, #1352).
VALID_DATE_YEAR_REGEX = rf"^{_YEAR}(-|\d{{4}}$)"


# =============================================================================
# Error Mapping
# =============================================================================

_SQL_EXCERPT = re.compile(r"\n+LINE \d+:.*", re.DOTALL)
_COLUMN_MARKER = re.compile(r"Column ([^:]+):")


def _clean_duckdb_message(error: duckdb.Error) -> str:
    """What DuckDB reported, without the generated statement it reported it on."""
    return _SQL_EXCERPT.sub("", str(error)).strip()


def _failing_component(
    message: str,
    components: Dict[str, Component],
    probe: Optional[Callable[[str], bool]] = None,
) -> Optional[str]:
    """The component a value error belongs to.

    Read from the marker this engine's own checks write, then from what DuckDB
    reported, and, where neither names it, by reading each column on its own until
    one fails. Taking the first component name that appeared anywhere in the
    statement named a column that had nothing to do with the failure.
    """
    marker = _COLUMN_MARKER.search(message)
    if marker and marker.group(1) in components:
        return marker.group(1)
    lowered = message.lower()
    for comp_name in components:
        if comp_name.lower() in lowered:
            return comp_name
    if probe is not None:
        for comp_name in components:
            if probe(comp_name):
                return comp_name
    return None


def _value_error(
    message: str,
    dataset_name: str,
    components: Dict[str, Component],
    probe: Optional[Callable[[str], bool]] = None,
) -> DataLoadError:
    """A 0-3-1-6 naming the column that failed and the type it is declared as."""
    comp_name = _failing_component(message, components, probe)
    if comp_name is None:
        return DataLoadError(
            "0-3-1-6", name=dataset_name, column="unknown", type="unknown", error=message
        )
    comp = components[comp_name]
    return DataLoadError(
        "0-3-1-6",
        name=dataset_name,
        column=comp_name,
        type=component_type_name(comp.data_type, comp.value_domain),
        error=message,
    )


def map_duckdb_error(
    error: duckdb.Error,
    dataset_name: str,
    components: Dict[str, Component],
    probe: Optional[Callable[[str], bool]] = None,
) -> Exception:
    """
    Map DuckDB constraint errors to VTL error codes.

    DuckDB error patterns:
    - PRIMARY KEY violation: "Duplicate key" or "PRIMARY KEY"
    - NOT NULL violation: "NOT NULL constraint failed" or "cannot be null"
    - Type conversion: "Could not convert" or "Conversion Error"
    - Corrupt/invalid Parquet: "magic bytes" or "invalid input" in the message.

    ``probe`` tells whether reading one column on its own fails, which is how a
    failure DuckDB does not attribute is traced back to the column that caused it.
    """
    error_msg = str(error).lower()

    if "invalid unicode" in error_msg:
        return InputValidationException(code="0-1-2-5", file=dataset_name)

    # Corrupt or invalid Parquet file
    if "magic bytes" in error_msg or "no magic bytes" in error_msg:
        return DataLoadError(
            "0-3-1-16",
            name=dataset_name,
            error=str(error),
        )

    if "expected number of columns" in error_msg or "unterminated quote" in error_msg:
        match = re.search(r"CSV Error on Line: (\d+)", str(error))
        return DataLoadError("0-3-1-18", name=dataset_name, line=match.group(1) if match else "?")

    # Duplicate key (PRIMARY KEY violation)
    if "duplicate" in error_msg or "primary key" in error_msg:
        return DataLoadError("0-3-1-7", name=dataset_name, row_index="unknown")

    if "null" in error_msg and "constraint" in error_msg:
        violated = error_msg.rsplit(".", 1)[-1].strip()
        for comp_name, comp in components.items():
            if comp_name.lower() == violated:
                if comp.role == Role.IDENTIFIER:
                    return DataLoadError("0-3-1-3", null_identifier=comp_name, name=dataset_name)
                return DataLoadError("0-3-1-17", name=dataset_name, comp_name=comp_name)
        return DataLoadError("0-3-1-3", null_identifier="unknown", name=dataset_name)

    # Date/timestamp range error (e.g. 2014-02-31)
    if "timestamp field value out of range" in error_msg:
        match = re.search(r'"(\d{4}-\d{2}-\d{2})"', str(error))
        date_val = match.group(1) if match else "unknown"
        friendly_msg = f"Date {date_val} is out of range for the month."
        date_columns = [n for n, c in components.items() if c.data_type == Date]
        column = _failing_component(str(error), components, probe)
        if column not in date_columns:
            column = date_columns[0] if date_columns else "unknown"
        return DataLoadError(
            "0-3-1-6",
            name=dataset_name,
            column=column,
            type="Date",
            error=friendly_msg,
        )

    # A value DuckDB could not read as the type its column is declared as
    return _value_error(_clean_duckdb_message(error), dataset_name, components, probe)


# =============================================================================
# Column Type Mapping
# =============================================================================


def get_column_sql_type(comp: Component) -> str:
    """
    Get SQL type for a component with special handling for VTL types.

    - Integer → BIGINT
    - Number → DOUBLE (IEEE 754 float64, same as the pandas engine)
    - Boolean → BOOLEAN
    - Date → DATE (may be overridden to TIMESTAMP when values contain time)
    - TimePeriod, TimeInterval, Duration, String → VARCHAR
    """
    if comp.data_type == Integer:
        return "BIGINT"
    elif comp.data_type == Number:
        return "DOUBLE"
    elif comp.data_type == Boolean:
        return "BOOLEAN"
    elif comp.data_type == Date:
        return "DATE"
    else:
        # String, TimePeriod, TimeInterval, Duration → VARCHAR
        return "VARCHAR"


def get_csv_read_type(comp: Component) -> str:
    """
    Get type for CSV reading. DuckDB read_csv needs slightly different types.

    For temporal strings (TimePeriod, etc.) we read as VARCHAR.
    For Number, we let DuckDB parse directly.

    Note: Integer columns are read as VARCHAR so integer text casts exactly to
    BIGINT (a DOUBLE hop would corrupt values beyond 2^53, issue #985); the
    strict validation that rejects non-integer values (e.g., 1.5) happens in
    ``build_value_cast``.
    Date columns are read as VARCHAR to preserve original format (date-only vs datetime).
    Boolean columns are read as VARCHAR to handle quoted values (e.g., ``"TRUE"``).
    """
    if comp.data_type == Integer:
        return "VARCHAR"  # Exact BIGINT cast + strict validation in build_value_cast
    elif comp.data_type == Number:
        return "DOUBLE"  # float64, matching the pandas engine's parse
    elif comp.data_type == Boolean:
        return "VARCHAR"  # Read as VARCHAR to handle quoted values; cast during INSERT
    elif comp.data_type == Date:
        return "VARCHAR"  # Read as string; cast to DATE or TIMESTAMP during INSERT
    else:
        return "VARCHAR"


# =============================================================================
# Table Creation
# =============================================================================


def build_create_table_sql(
    table_name: str,
    components: Dict[str, Component],
    type_overrides: Optional[Dict[str, str]] = None,
) -> str:
    """
    Build CREATE TABLE statement with NOT NULL constraints only.

    No PRIMARY KEY - duplicate validation is done post-hoc via GROUP BY.
    This is more memory-efficient for large datasets.

    Args:
        table_name: Name of the table to create.
        components: Mapping of component names to Component definitions.
        type_overrides: Optional dict mapping column names to SQL types,
            used to override the default type (e.g. Date → TIMESTAMP when
            values contain time components).
    """
    col_defs: List[str] = []
    overrides = type_overrides or {}

    for comp_name, comp in components.items():
        sql_type = overrides.get(comp_name, get_column_sql_type(comp))

        if comp.role == Role.IDENTIFIER or not comp.nullable:
            col_defs.append(f'"{comp_name}" {sql_type} NOT NULL')
        else:
            col_defs.append(f'"{comp_name}" {sql_type}')

    return f'CREATE TABLE "{table_name}" ({", ".join(col_defs)})'


def validate_no_duplicates(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    id_columns: List[str],
) -> None:
    """
    Validate no duplicate rows exist using a memory-efficient approach.

    Uses COUNT vs COUNT DISTINCT comparison which is more memory-efficient
    than GROUP BY HAVING for large datasets with many unique values.
    DuckDB can use HyperLogLog approximation for COUNT DISTINCT internally.
    """
    if not id_columns:
        return  # DWI check handles this case

    id_list = ", ".join(f'"{c}"' for c in id_columns)

    # Compare total count with distinct count - memory efficient
    # DuckDB optimizes this better than GROUP BY HAVING for large datasets
    check_sql = f"""
        SELECT
            (SELECT COUNT(*) FROM "{table_name}") AS total,
            (SELECT COUNT(DISTINCT ({id_list})) FROM "{table_name}") AS distinct_count
    """

    result = conn.execute(check_sql).fetchone()
    if result and result[0] != result[1]:
        raise DataLoadError("0-3-1-7", name=table_name, row_index="(duplicate keys detected)")


def validate_value_domains(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    components: Dict[str, Component],
) -> None:
    """A component defined on a value domain takes only its values."""
    for comp_name, comp in components.items():
        value_domain = comp.value_domain
        if value_domain is None:
            continue
        row = conn.execute(
            f'SELECT "{comp_name}" FROM "{table_name}" WHERE "{comp_name}" IS NOT NULL AND NOT '
            f'list_contains(CAST(? AS {get_column_sql_type(comp)}[]), "{comp_name}") LIMIT 1',
            [value_domain.values()],
        ).fetchone()
        if row is not None:
            error = InputValidationException(
                code="0-1-1-36", value=row[0], value_domain=value_domain.name
            )
            raise DataLoadError(
                "0-3-1-6",
                name=table_name,
                column=comp_name,
                type=value_domain.name,
                error=error.args[0],
            )


# =============================================================================
# CSV Loading Helpers
# =============================================================================


def file_name(path: Union[Path, str]) -> str:
    """The name of a datapoints file: the last part of an S3 URI, which is kept as written."""
    return path.name if isinstance(path, Path) else path.rsplit("/", 1)[-1]


def validate_input_path(file_path: Path) -> None:
    """Validate that the input file exists."""
    if not file_path.exists() or not file_path.is_file():
        raise DataLoadError(code="0-3-1-1", file=file_path)


def build_csv_column_types(
    components: Dict[str, Component],
    csv_columns: List[str],
) -> Dict[str, str]:
    """
    Build column type mapping for CSV reading.
    Only include columns that exist in both CSV and components.
    """
    dtypes = {}
    for col in csv_columns:
        if col in components:
            dtypes[col] = get_csv_read_type(components[col])
    return dtypes


def handle_sdmx_columns(columns: List[str], components: Dict[str, Component]) -> List[str]:
    """
    Identify SDMX-CSV special columns to exclude.
    Returns list of columns to keep.

    A file is SDMX-CSV when its first column names the structure its rows belong to,
    and only then does it carry the columns around it. A plain CSV that happens to
    hold a column of one of those names holds a column of the Data Set, which the
    DataStructure has to define, as the pandas loader reads it.
    """
    exclude = set()

    # DATAFLOW - drop if first column and not in structure
    if columns and columns[0] == "DATAFLOW" and "DATAFLOW" not in components:
        exclude.add("DATAFLOW")

    # STRUCTURE columns, and the ones an SDMX-CSV file carries beside them
    if columns and columns[0] == "STRUCTURE" and "STRUCTURE" not in components:
        exclude.add("STRUCTURE")
        if "STRUCTURE_ID" in columns and "STRUCTURE_ID" not in components:
            exclude.add("STRUCTURE_ID")
        # ACTION is handled specially - the rows it marks deleted are filtered out
        if "ACTION" in columns and "ACTION" not in components:
            exclude.add("ACTION")

    return [c for c in columns if c not in exclude]


# =============================================================================
# Temporal Validation (only explicit validation needed)
# =============================================================================


def _time_interval_out_of_order(col_name: str) -> str:
    """Whether the interval a Time value writes starts after it ends.

    The two dates are read as text, as the pandas loader compares them.
    """
    value = sql_trim(f'"{col_name}"')
    return f"(CONTAINS({value}, '/') AND SPLIT_PART({value}, '/', 1) > SPLIT_PART({value}, '/', 2))"


def _time_period_day_out_of_range(col_name: str) -> str:
    """Whether the day a Time_Period carries is no day: a day of year past the days its year
    holds, or a date the calendar has not.

    Only the year tells 366 apart from an invalid day, so the regex cannot bound this
    one: 2024D366 is a day of a leap year and 2023D366 is no day at all.
    """
    value = sql_trim(f'"{col_name}"')
    day = f"TRY_CAST(regexp_extract({value}, 'D0*(\\d+)$', 1) AS INTEGER)"
    year = f"TRY_CAST(SUBSTR({value}, 1, 4) AS INTEGER)"
    # A date the calendar has no day for, such as 2020-02-30, is no day either; refused here, it
    # is told with the message of the pandas loader (issue #1352)
    no_date = (
        f"(regexp_matches({value}, '^[0-9]{{4}}-[0-9]{{1,2}}-[0-9]{{1,2}}$') "
        f"AND try_strptime({value}, '%Y-%m-%d') IS NULL)"
    )
    return (
        f"(({day} IS NOT NULL AND {year} IS NOT NULL "
        f"AND {day} > DAYOFYEAR(MAKE_DATE({year}, 12, 31))) OR {no_date})"
    )


def validate_temporal_columns(
    conn: duckdb.DuckDBPyConnection,
    table_name: str,
    components: Dict[str, Component],
) -> None:
    """
    Validate temporal type columns using SQL regex.

    This is the ONLY explicit validation needed because:
    - Integer/Number: DuckDB validates on CSV read
    - Date: DuckDB validates on CSV read
    - Boolean: DuckDB validates on CSV read
    - Duplicates: PRIMARY KEY constraint validates
    - Nulls in identifiers: NOT NULL constraint validates
    - TimePeriod/TimeInterval/Duration: Stored as VARCHAR, need regex validation
    """
    temporal_checks = []

    for comp_name, comp in components.items():
        if comp.data_type == TimePeriod:
            temporal_checks.append((comp_name, TIME_PERIOD_PATTERN, "Time_Period"))
        elif comp.data_type == TimeInterval:
            temporal_checks.append((comp_name, TIME_INTERVAL_PATTERN, "Time"))
        elif comp.data_type == Duration:
            temporal_checks.append((comp_name, DURATION_PATTERN, "Duration"))

    if not temporal_checks:
        return

    # Single query to check all temporal columns at once
    # Returns first invalid value found for any column
    case_expressions = []
    for col_name, pattern, type_name in temporal_checks:
        # A Time_Period and a Time interval are read with the space around them taken
        # off, and stored that way; a Duration is read as it was written, which is how
        # the pandas loader reads each of them (issue #1067).
        checked = f'"{col_name}"' if type_name == "Duration" else sql_trim(f'"{col_name}"')
        invalid = f"NOT regexp_matches({checked}, '{pattern}')"
        if type_name == "Time":
            invalid = f"({invalid} OR {_time_interval_out_of_order(col_name)})"
        if type_name == "Time_Period":
            invalid = f"({invalid} OR {_time_period_day_out_of_range(col_name)})"
        case_expressions.append(f"""
            CASE WHEN "{col_name}" IS NOT NULL AND "{col_name}" != ''
                 AND {invalid}
            THEN '{col_name}|{type_name}|' || "{col_name}"
            ELSE NULL END
        """)

    # Use COALESCE to get first non-null (first invalid)
    coalesce_expr = ", ".join(case_expressions)
    check_query = f"""
        SELECT COALESCE({coalesce_expr}) as invalid
        FROM "{table_name}"
        WHERE COALESCE({coalesce_expr}) IS NOT NULL
        LIMIT 1
    """

    result = conn.execute(check_query).fetchone()
    if result and result[0]:
        # Parse "column|type|value" format
        parts = result[0].split("|", 2)
        col_name, type_name, invalid_value = parts[0], parts[1], parts[2]
        error = f"Invalid format: '{invalid_value}'"
        if type_name == "Duration":
            # The message of the pandas loader (issue #1352)
            error = InputValidationException(
                code="0-1-1-35", value=invalid_value, type_1="String", type_2="Duration"
            ).args[0]
        elif type_name in ("Time_Period", "Time"):
            # The message of the pandas loader, which reads the value with check_time_period or
            # check_time (issue #1352)
            try:
                (check_time_period if type_name == "Time_Period" else check_time)(invalid_value)
            except InputValidationException as e:
                error = e.args[0]
        raise DataLoadError(
            "0-3-1-6", name=table_name, column=col_name, type=type_name, error=error
        )


def build_boolean_cast(value_expr: str, column_name: str) -> str:
    """SQL reading a Boolean input value on the documented set: "true"/"false"/"1"/"0"
    whatever the case, a real boolean, or a number, which is compared against zero.

    DuckDB's own VARCHAR->BOOLEAN cast reads "yes", "y" and "t" as well, so a value
    that arrives as text is mapped by hand here and anything outside the set is an
    error, the same answer the pandas loader gives. A column that is
    already a boolean or a number keeps DuckDB's cast, which reads it as pandas does.
    """
    text = f"lower(CAST({value_expr} AS VARCHAR))"
    err = (
        f"'Column {column_name}: value ' || CAST({value_expr} AS VARCHAR) || "
        f"' is not a Boolean, use true, false, 1 or 0'"
    )
    return f"""CASE
        WHEN {value_expr} IS NULL THEN NULL
        WHEN typeof({value_expr}) != 'VARCHAR' THEN CAST({value_expr} AS BOOLEAN)
        WHEN {text} IN ('true', '1') THEN TRUE
        WHEN {text} IN ('false', '0') THEN FALSE
        ELSE error({err})
    END"""


# The source types holding a number with a fractional part, which an Integer reads only
# where it is whole
_FRACTIONAL_SQL_TYPES = ("FLOAT", "DOUBLE", "DECIMAL")

# The source types DuckDB already holds a Date input value as, which are read as they are
_TEMPORAL_SQL_TYPES = ("DATE", "TIMESTAMP")

# A compact date, 20200115, and the same date written in full
_COMPACT_DATE_REGEX = r"^(\d{4})(\d{2})(\d{2})$"
_FULL_DATE_REPLACEMENT = r"\1-\2-\3"


def _integer_cast(value_expr: str, column_name: str, source_type: str) -> str:
    """SQL reading an Integer input value on the rules of the pandas loader.

    Text writing a whole number casts straight to BIGINT, so values beyond 2^53 stay
    exact (issue #985). Any other text, and a number held with a fractional part (the
    float column of a DataFrame), is read as a DOUBLE: NaN is no value, a value with
    decimals is refused, and so is text that writes no number, where DuckDB's own cast
    rounds 1.5 and reads hexadecimal text (issue #1284). A whole number or a boolean
    keeps DuckDB's cast.
    """
    is_text = source_type == "VARCHAR"
    if not is_text and not source_type.startswith(_FRACTIONAL_SQL_TYPES):
        return f"CAST({value_expr} AS BIGINT)"
    double = f"CAST({value_expr} AS DOUBLE)"
    decimal_msg = (
        f"'Column {column_name}: value ' || CAST({value_expr} AS VARCHAR) || "
        f"' has non-zero decimal component for Integer type'"
    )
    text_checks = ""
    if is_text:
        convert_msg = (
            f"'Column {column_name}: could not convert value ' || {value_expr} || "
            f"' to Integer type'"
        )
        text_checks = (
            f"WHEN regexp_matches(TRIM({value_expr}), '^[+-]?[0-9]+$') "
            f"THEN CAST({value_expr} AS BIGINT) "
            f"WHEN TRY_CAST({value_expr} AS DOUBLE) IS NULL THEN error({convert_msg}) "
        )
    return (
        f"CASE WHEN {value_expr} IS NULL THEN NULL {text_checks}"
        f"WHEN isnan({double}) THEN NULL "
        f"WHEN {double} <> FLOOR({double}) THEN error({decimal_msg}) "
        f"ELSE CAST({double} AS BIGINT) END"
    )


def _number_cast(value_expr: str) -> str:
    """SQL reading a Number input value on the rules of the pandas loader.

    NaN is no value: kept as a value, it was shown as a null that isnull read as not
    null (issue #1284). A boolean is read as 1.0 or 0.0, as DuckDB casts it.
    """
    double = f"CAST({value_expr} AS DOUBLE)"
    return f"CASE WHEN isnan({double}) THEN NULL ELSE {double} END"


def text_to_date(value_expr: str, target_type: str) -> str:
    """SQL of a String cast to Date, which reads the text as the loader reads a Date and
    raises VTL 2-1-19-8 for a text that is not one (issue #1349)."""
    error = f"'VTL 2-1-19-8 ' || {sql_trim(f'CAST({value_expr} AS VARCHAR)')}"
    return _date_sql(value_expr, target_type, error, error)


def _date_cast(value_expr: str, column_name: str, target_type: str) -> str:
    """SQL reading a Date input value as text, on the rules of the pandas loader.

    A date, or a date with a complete, in-range time (HH:MM:SS, optional fractional
    seconds and timezone), the month and the day allowed short, read with the space
    around it taken off (issue #1065). A compact date, 20200115, is the date it writes
    (issue #1284). Anything else is refused here with a clear message, where the cast
    truncated a partial time ("...T12:30") or failed with an out-of-range error.
    """
    text = sql_trim(f"CAST({value_expr} AS VARCHAR)")
    format_err = (
        f"'Column {column_name}: Date ' || {text} || ' is not in the correct format. "
        f"Use YYYY-MM-DD or YYYY-MM-DD HH:MM:SS.'"
    )
    year_err = (
        f"'Date ' || {text} || ' is invalid. Year must be between {MIN_YEAR} and {MAX_YEAR}.'"
    )
    return _date_sql(value_expr, target_type, format_err, year_err)


def _date_sql(value_expr: str, target_type: str, format_err: str, year_err: str) -> str:
    """SQL reading a Date written as text on the rules of the pandas loader, raising the
    errors given for a text of another shape or a year out of range."""
    text = sql_trim(f"CAST({value_expr} AS VARCHAR)")
    # DuckDB casts a date written in full only, and rewriting the value of the length of
    # a compact date alone keeps the regex off the others
    date = (
        f"CASE WHEN length({text}) = 8 "
        f"THEN regexp_replace({text}, '{_COMPACT_DATE_REGEX}', '{_FULL_DATE_REPLACEMENT}') "
        f"ELSE {text} END"
    )
    return (
        f"CASE WHEN {value_expr} IS NULL THEN NULL "
        f"WHEN NOT regexp_matches({text}, '{VALID_DATE_REGEX}') THEN error({format_err}) "
        f"WHEN NOT regexp_matches({text}, '{VALID_DATE_YEAR_REGEX}') THEN error({year_err}) "
        f"ELSE CAST({date} AS {target_type}) END"
    )


def build_value_cast(value_expr: str, comp: Component, target_type: str, source_type: str) -> str:
    """SQL reading one input value as the type its component declares, on the rules of
    the pandas loader, whether a CSV file, a DataFrame or a Parquet file holds it.

    ``source_type`` is the DuckDB type the value is held as, VARCHAR for text. A plain
    cast reads more than the pandas loader does: it rounds 1.5 into an Integer, reads
    hexadecimal text and a boolean as numbers, and keeps NaN as a value (issue #1284).
    """
    if comp.data_type == Integer:
        return _integer_cast(value_expr, comp.name, source_type)
    if comp.data_type == Number:
        return _number_cast(value_expr)
    if comp.data_type == Boolean:
        return build_boolean_cast(value_expr, comp.name)
    if comp.data_type == Date and not source_type.startswith(_TEMPORAL_SQL_TYPES):
        return _date_cast(value_expr, comp.name, target_type)
    return f"CAST({value_expr} AS {target_type})"


def build_select_columns(
    components: Dict[str, Component],
    keep_columns: List[str],
    csv_dtypes: Dict[str, str],
    dataset_name: str,
    type_overrides: Optional[Dict[str, str]] = None,
) -> List[str]:
    """Build SELECT column expressions with type casting and validation."""
    select_cols = []
    overrides = type_overrides or {}

    for comp_name, comp in components.items():
        table_type = overrides.get(comp_name, get_column_sql_type(comp))
        if comp_name not in keep_columns:
            # Missing column → NULL (only allowed for nullable)
            if not comp.nullable:
                raise DataLoadError("0-3-1-5", name=dataset_name, comp_name=comp_name)
            select_cols.append(f'NULL::{table_type} AS "{comp_name}"')
            continue
        csv_type = csv_dtypes.get(comp_name, "VARCHAR")
        value = f'"{comp_name}"'
        if comp.data_type == Boolean:
            # A Boolean is read without its double quotes (handles """TRUE""" from CSV)
            value = f"REPLACE({value}, '\"', '')"
        if csv_type == "VARCHAR" and comp.nullable:
            # An empty field is a null in a nullable column
            value = f"NULLIF({value}, '')"
        select_cols.append(
            f'{build_value_cast(value, comp, table_type, csv_type)} AS "{comp_name}"'
        )

    return select_cols


def check_extra_columns(
    columns: List[str],
    components: Dict[str, Component],
    dataset_name: str,
) -> None:
    """Reject the columns the DataStructure does not define.

    The SDMX marker columns are taken out by ``handle_sdmx_columns`` before this
    runs, so what is left is what the pandas loader rejects too.
    """
    extra_columns = sorted(set(columns) - set(components))
    if extra_columns:
        raise DataLoadError("0-3-1-15", name=dataset_name, extra_columns=", ".join(extra_columns))


def check_missing_identifiers(
    id_columns: List[str],
    keep_columns: List[str],
    csv_path: Union[Path, str],
) -> None:
    """Check if required identifier columns are present in CSV."""
    missing_ids = set(id_columns) - set(keep_columns)
    if missing_ids:
        raise InputValidationException(
            code="0-1-1-8",
            ids=", ".join(missing_ids),
            file=file_name(csv_path),
        )
