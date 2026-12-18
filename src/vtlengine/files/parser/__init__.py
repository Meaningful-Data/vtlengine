import contextlib
import csv
import re
import warnings
from csv import DictReader
from pathlib import Path
from typing import Any, Dict, List, Optional, SupportsInt, Type, Union, cast

import pandas as pd

from vtlengine.DataTypes import (
    Boolean,
    Date,
    Duration,
    Integer,
    Number,
    ScalarType,
    String,
    TimeInterval,
    TimePeriod,
)
from vtlengine.DataTypes._time_checking import (
    check_date,
    check_time,
    check_time_period,
)
from vtlengine.DataTypes.TimeHandling import PERIOD_IND_MAPPING
from vtlengine.Exceptions import DataLoadError, InputValidationException
from vtlengine.files.parser._rfc_dialect import register_rfc
from vtlengine.files.sdmx_handler import (
    is_sdmx_csv_file,
    is_sdmx_datapoint_file,
    load_sdmx_datapoints,
)
from vtlengine.Model import Component, Dataset, Role, Scalar, component_type_name
from vtlengine.Utils._duckdb import thread_settings

TIME_CHECKS_MAPPING: Dict[Type[ScalarType], Any] = {
    Date: check_date,
    TimePeriod: check_time_period,
    TimeInterval: check_time,
}

SEPARATORS = "".join([",", ";", ":", "|", "\t"])


def _detect_delimiter(file_path: Union[str, Path], num_bytes: int = 4096) -> str:
    try:
        if _is_remote_path(file_path):
            import fsspec  # type: ignore[import-untyped, import-not-found, unused-ignore]

            reader = fsspec.open
        else:
            reader = open

        with reader(file_path, "r", encoding="utf-8-sig", errors="replace") as f:
            sample = f.read(num_bytes)
        if sample:
            return csv.Sniffer().sniff(sample, delimiters=SEPARATORS).delimiter
    except Exception:
        return ","
    return ","


def _validate_csv_path(components: Dict[str, Component], csv_path: Path) -> None:
    # GE1 check if the file is empty
    if not csv_path.exists():
        raise DataLoadError(code="0-3-1-1", file=csv_path)
    if not csv_path.is_file():
        raise DataLoadError(code="0-3-1-1", file=csv_path)
    register_rfc()
    try:
        delimiter = _detect_delimiter(csv_path)
        with open(csv_path, "r", encoding="utf-8-sig") as f:
            reader = DictReader(f, delimiter=delimiter)
            csv_columns = reader.fieldnames
    except UnicodeDecodeError:
        raise InputValidationException(code="0-1-2-5", file=csv_path.name) from None
    except InputValidationException as ie:
        raise InputValidationException("{}".format(str(ie))) from None
    except Exception as e:
        raise InputValidationException(
            f"ERROR: {str(e)}, review file {str(csv_path.as_posix())}"
        ) from None

    if not csv_columns:
        raise InputValidationException(code="0-1-1-17", file=csv_path.name)

    if len(list(set(csv_columns))) != len(csv_columns):
        duplicates = list(set([item for item in csv_columns if csv_columns.count(item) > 1]))
        raise InputValidationException(
            code="0-1-2-3", element_type="Columns", element=f"{', '.join(duplicates)}"
        )

    comp_names = set([c.name for c in components.values() if c.role == Role.IDENTIFIER])
    comps_missing: Union[str, List[str]] = (
        [id_m for id_m in comp_names if id_m not in reader.fieldnames] if reader.fieldnames else []
    )
    if comps_missing:
        comps_missing = ", ".join(comps_missing)
        raise InputValidationException(code="0-1-1-8", ids=comps_missing, file=str(csv_path.name))


def _sanitize_pandas_columns(
    components: Dict[str, Component],
    csv_path: Union[str, Path],
    data: pd.DataFrame,
    dataset_name: str,
) -> pd.DataFrame:
    # Fast loading from SDMX-CSV
    if (
        "DATAFLOW" in data.columns
        and data.columns[0] == "DATAFLOW"
        and "DATAFLOW" not in components
    ):
        data.drop(columns=["DATAFLOW"], inplace=True)
    if "STRUCTURE" in data.columns and data.columns[0] == "STRUCTURE":
        if "STRUCTURE" not in components:
            data.drop(columns=["STRUCTURE"], inplace=True)
        if "STRUCTURE_ID" in data.columns:
            data.drop(columns=["STRUCTURE_ID"], inplace=True)
        if "ACTION" in data.columns:
            data = data[data["ACTION"] != "D"]
            data.drop(columns=["ACTION"], inplace=True)

    # Validate identifiers
    comp_names = set([c.name for c in components.values() if c.role == Role.IDENTIFIER])
    comps_missing: Union[str, List[str]] = [id_m for id_m in comp_names if id_m not in data.columns]
    if comps_missing:
        comps_missing = ", ".join(comps_missing)
        file = csv_path if isinstance(csv_path, str) else csv_path.name
        raise InputValidationException(code="0-1-1-7", ids=comps_missing, file=file)

    # Fill rest of components with null values
    for comp_name, comp in components.items():
        if comp_name not in data:
            if not comp.nullable:
                raise DataLoadError("0-3-1-5", name=dataset_name, comp_name=comp_name)
            data[comp_name] = None
    return data


def _is_remote_path(csv_path: Union[str, Path]) -> bool:
    return isinstance(csv_path, str) and "://" in csv_path


def _read_csv_threads() -> Any:
    """The threads pandas reads a CSV file on, from VTL_THREADS: pandas 3.1 or later reads a
    file of 5 MB or more on up to 6 threads unless its mode.max_threads option says otherwise."""
    if hasattr(pd.options.mode, "max_threads"):
        return pd.option_context("mode.max_threads", thread_settings()["threads"])
    return contextlib.nullcontext()


def _pandas_load_csv(
    components: Dict[str, Component], csv_path: Union[str, Path], dataset_name: str
) -> pd.DataFrame:
    obj_dtypes = dict.fromkeys(components, "string[pyarrow]")

    na_values: Union[Dict[str, List[str]], List[str]]
    if components:
        na_values = {
            comp_name: ["", '""'] if comp.data_type != String else [""]
            for comp_name, comp in components.items()
        }
    else:
        na_values = {}

    sep = _detect_delimiter(csv_path)

    try:
        with warnings.catch_warnings(), _read_csv_threads():
            # pandas truncates a first row with more fields than the header with a warning,
            # and would read the extra leading fields as the index without index_col=False
            warnings.simplefilter("error", pd.errors.ParserWarning)
            data = pd.read_csv(  # type: ignore[call-overload, unused-ignore]
                csv_path,
                dtype=obj_dtypes,
                engine="c",
                sep=sep,
                keep_default_na=False,
                na_values=na_values,
                encoding="utf-8-sig",
                index_col=False,
            )
    except UnicodeDecodeError:
        name = csv_path if isinstance(csv_path, str) else csv_path.name
        raise InputValidationException(code="0-1-2-5", file=name) from None
    except (pd.errors.ParserError, pd.errors.ParserWarning) as error:
        match = re.search(r"Expected \d+ fields in line (\d+)", str(error))
        if match is None and isinstance(error, pd.errors.ParserError):
            raise
        line = match.group(1) if match else 2
        raise DataLoadError("0-3-1-18", name=dataset_name, line=line) from None

    return _sanitize_pandas_columns(components, csv_path, data, dataset_name)


def _parse_boolean(value: Any) -> bool:
    """Read a Boolean input value on the set the Boolean type declares and the
    documentation states: "true"/"false"/"1"/"0" whatever the case, a real boolean,
    or a number, which is compared against zero. Anything else raises here so the
    loader reports 0-3-1-6, instead of the old mapping that turned every value it
    could not read -- "abc", "yes", "2" -- into a perfectly valid False."""
    if pd.api.types.is_bool(value):
        return bool(value)
    if pd.api.types.is_number(value):
        return bool(value != 0)
    # A quoted CSV value ("""TRUE""") reaches here with its quotes, which the other
    # types and the DuckDb engine's own Boolean reading take out the same way.
    text = str(value).replace('"', "")
    if not Boolean.check(text):
        raise InputValidationException(code="0-1-1-32", value=value)
    return bool(Boolean.cast(text))


def string_value(value: Any) -> str:
    """Read a String input value as text. A boolean is written true or false, as VTL
    writes it and as the DuckDb engine reads a column of booleans, rather than the
    True or False str() writes (issue #1284)."""
    if pd.api.types.is_bool(value):
        return "true" if value else "false"
    return str(value)


def _cast_number(value: Any) -> float:
    """Cast Number input through its text, as float() reads it. A boolean is read as
    1.0 or 0.0, the Number type's own reading of it and the DuckDb engine's, as an
    Integer reads it as 1 or 0 (issue #1284)."""
    if pd.api.types.is_bool(value):
        return float(value)
    return float(str(value))


_INT64_MIN = -(2**63)
_INT64_MAX = 2**63 - 1


def _cast_exact_integer(value: Any) -> Optional[int]:
    """Cast Integer input exactly: parsing through float would corrupt values
    beyond 2**53 (issue #985). Decimal-form text ("1.0", "1e5") keeps the float
    path and its non-integral validation ("1.5" raises). Values outside int64
    raise here so the loader reports 0-3-1-6 instead of a raw pyarrow error,
    like the DuckDB engine's BIGINT range error. A boolean is read as 1 or 0, the
    Integer type's own reading of it, and the DuckDb engine's."""
    if pd.api.types.is_bool(value):
        return int(value)
    text = str(value)
    try:
        result: Optional[int] = int(text)
    except ValueError:
        result = Integer.cast(float(text))
    if result is not None and not _INT64_MIN <= result <= _INT64_MAX:
        raise InputValidationException(code="0-1-1-33", value=text)
    return result


def _check_extra_columns(
    components: Dict[str, Component], data: pd.DataFrame, dataset_name: str
) -> None:
    extra_columns = sorted(set(data.columns) - set(components))
    if extra_columns:
        raise DataLoadError("0-3-1-15", name=dataset_name, extra_columns=", ".join(extra_columns))


def _check_non_nullable_components(
    components: Dict[str, Component], data: pd.DataFrame, dataset_name: str
) -> None:
    """A component the DataStructure declares as not nullable cannot carry a null,
    whatever its role: an empty value in one used to load as a null and leave the
    declared structure violated with no error. An Identifier keeps its own error.

    It runs on the values as their types read them, so a NaN, which a Number and an
    Integer read as no value, is a null here as well (issue #1284)."""
    for comp_name, comp in components.items():
        if comp.nullable or not data[comp_name].isnull().any():
            continue
        if comp.role == Role.IDENTIFIER:
            raise DataLoadError("0-3-1-3", null_identifier=comp_name, name=dataset_name)
        raise DataLoadError("0-3-1-17", name=dataset_name, comp_name=comp_name)


def _check_value_domain(element: Union[Component, Scalar], values: Any) -> None:
    """A component or a scalar defined on a value domain takes only its values."""
    if element.value_domain is None:
        return
    outside = element.value_domain.outside(values)
    if len(outside):
        raise InputValidationException(
            code="0-1-1-36", value=outside.iloc[0], value_domain=element.value_domain.name
        )


def _validate_pandas(
    components: Dict[str, Component], data: pd.DataFrame, dataset_name: str
) -> pd.DataFrame:
    warnings.filterwarnings("ignore", category=FutureWarning)

    # The DataFrame belongs to the caller: work on a shallow copy so the label
    # normalization, the columns added for missing components and the value
    # replacements below never reach it. No data is copied; every step that changes
    # values assigns a new column.
    data = data.copy(deep=False)

    # Strip UTF-8 BOM from column names (e.g. DataFrames read from BOM-encoded CSVs)
    bom_stripped = [str(col).removeprefix("\ufeff") for col in data.columns]
    data.columns = pd.Index(bom_stripped)

    # Identifier checking
    id_names = [comp_name for comp_name, comp in components.items() if comp.role == Role.IDENTIFIER]

    missing_columns = [name for name in components if name not in data.columns.tolist()]
    if missing_columns:
        for name in missing_columns:
            if components[name].nullable is False:
                raise DataLoadError("0-3-1-5", name=dataset_name, comp_name=name)
            data[name] = None

    _check_extra_columns(components, data, dataset_name)

    for id_name in id_names:
        if data[id_name].isnull().any():
            raise DataLoadError("0-3-1-3", null_identifier=id_name, name=dataset_name)

    if len(id_names) == 0 and len(data) > 1:
        raise DataLoadError("0-3-1-4", name=dataset_name)

    # Treat empty strings as null for non-String columns
    for comp_name, comp in components.items():
        if comp.data_type != String and comp_name in data.columns:
            data[comp_name] = data[comp_name].replace("", pd.NA)

    data = data.fillna(value=pd.NA)

    # Checking data types on all data types
    comp_name = ""
    try:
        for comp_name, comp in components.items():
            if comp.data_type in (Date, TimePeriod, TimeInterval):
                data[comp_name] = data[comp_name].map(
                    TIME_CHECKS_MAPPING[comp.data_type], na_action="ignore"
                )
            elif comp.data_type == Integer:
                data[comp_name] = data[comp_name].map(_cast_exact_integer, na_action="ignore")
            elif comp.data_type == Number:
                data[comp_name] = data[comp_name].map(_cast_number, na_action="ignore")
            elif comp.data_type == Boolean:
                data[comp_name] = data[comp_name].map(_parse_boolean, na_action="ignore")
            elif comp.data_type == Duration:
                values_correct = (
                    data[comp_name]
                    .map(
                        lambda x: Duration.validate_duration(x),
                        na_action="ignore",
                    )
                    .all()
                )
                if not values_correct:
                    try:
                        values_correct = (
                            data[comp_name]
                            .map(
                                lambda x: x.replace(" ", "") in PERIOD_IND_MAPPING,  # type: ignore[union-attr, unused-ignore]
                                na_action="ignore",
                            )
                            .all()
                        )
                        if not values_correct:
                            raise InputValidationException(code="0-1-1-34", comp_name=comp_name)
                    except ValueError:
                        raise InputValidationException(code="0-1-1-34", comp_name=comp_name)
            else:
                data[comp_name] = data[comp_name].map(string_value, na_action="ignore")
            data[comp_name] = data[comp_name].astype(comp.data_type.dtype())  # type: ignore[call-overload]
            _check_value_domain(comp, data[comp_name])

    except (ValueError, InputValidationException) as e:
        str_comp = component_type_name(comp.data_type, comp.value_domain)
        error = e.args[0] if isinstance(e, InputValidationException) else str(e)
        raise DataLoadError(
            "0-3-1-6", name=dataset_name, column=comp_name, type=str_comp, error=error
        ) from None

    _check_non_nullable_components(components, data, dataset_name)

    if id_names:
        check_identifiers_duplicity(data, id_names, dataset_name)

    return data


def check_identifiers_duplicity(data: pd.DataFrame, identifiers: List[str], name: str) -> None:
    dup_id_row = data.duplicated(subset=identifiers, keep=False)
    if dup_id_row.any():
        # The index label of the first duplicated row: an integer position on the
        # range index the loaders build, which pandas-stubs only knows as Hashable.
        first_duplicate = cast(SupportsInt, dup_id_row.idxmax())
        row_index = int(first_duplicate) + 1
        raise DataLoadError("0-3-1-7", name=name, row_index=row_index)


def load_datapoints(
    components: Dict[str, Component],
    dataset_name: str,
    csv_path: Optional[Union[Path, str]] = None,
) -> pd.DataFrame:
    """
    Load datapoints from a file into a pandas DataFrame.

    Supports multiple file formats:
    - Plain CSV: Standard comma-separated values
    - SDMX-CSV: CSV with SDMX structure columns (DATAFLOW, STRUCTURE, etc.)
    - SDMX-ML: XML files in SDMX format (.xml extension)

    Args:
        components: Expected components for validation.
        dataset_name: Name of the dataset for error messages.
        csv_path: Path to the data file (CSV or SDMX-ML).

    Returns:
        Validated pandas DataFrame with the loaded data.

    Raises:
        DataLoadError: If file cannot be read or parsed.
        InputValidationException: If csv_path is invalid type.
    """
    if csv_path is None or (isinstance(csv_path, Path) and not csv_path.exists()):
        return pd.DataFrame(columns=list(components.keys()))
    elif isinstance(csv_path, (str, Path)):
        # Convert string to Path for extension checking
        file_path = Path(csv_path) if isinstance(csv_path, str) else csv_path

        if is_sdmx_datapoint_file(file_path) or is_sdmx_csv_file(file_path, components):
            data = load_sdmx_datapoints(components, dataset_name, file_path)
        else:
            # CSV file (plain or SDMX-CSV)
            if isinstance(csv_path, Path):
                _validate_csv_path(components, csv_path)
            data = _pandas_load_csv(components, csv_path, dataset_name)
    else:
        raise InputValidationException(
            code="0-1-1-2", input=csv_path, message="Input must be a Path."
        )
    data = _validate_pandas(components, data, dataset_name)

    return data


def _fill_dataset_empty_data(dataset: Dataset) -> None:
    dataset.data = pd.DataFrame(columns=list(dataset.components.keys()))
