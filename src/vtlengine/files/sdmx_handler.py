"""
SDMX file handling utilities for VTL Engine.

This module consolidates all SDMX-related file operations including:
- Loading SDMX-ML (.xml) and SDMX-JSON (.json) datapoints
- Loading SDMX structure files
- Converting pysdmx objects to VTL JSON format
- Extracting dataset names from SDMX files
"""

import csv
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import pandas as pd
from pysdmx.io import get_datasets as sdmx_get_datasets
from pysdmx.io.format import Format
from pysdmx.io.input_processor import process_string_to_read
from pysdmx.io.pd import PandasDataset
from pysdmx.model import Codelist
from pysdmx.model.dataflow import Component as SDMXComponent
from pysdmx.model.dataflow import Dataflow, DataStructureDefinition, Schema
from pysdmx.model.dataflow import Role as SDMX_Role
from pysdmx.model.dataset import ActionType
from pysdmx.util import parse_urn

from vtlengine.Exceptions import DataLoadError, InputValidationException
from vtlengine.Model import Component, Role
from vtlengine.Utils import VTL_DTYPES_MAPPING, VTL_ROLE_MAPPING

# File extensions that trigger SDMX parsing when loading datapoints.
# .xml -> SDMX-ML (strict: raises error if parsing fails)
# .json -> SDMX-JSON (permissive: falls back to plain file if parsing fails)
SDMX_DATAPOINT_EXTENSIONS = {".xml", ".json"}

# File extensions that indicate SDMX structure files for data_structures parameter.
# .xml -> SDMX-ML structure (strict: raises error if parsing fails)
# .json -> SDMX-JSON structure (permissive: falls back to VTL JSON if parsing fails)
SDMX_STRUCTURE_EXTENSIONS = {".xml", ".json"}


# The SDMX-CSV flavours pysdmx reads data from.
SDMX_CSV_DATA_FORMATS = (
    Format.DATA_SDMX_CSV_1_0_0,
    Format.DATA_SDMX_CSV_2_0_0,
    Format.DATA_SDMX_CSV_2_1_0,
)

# The header column that names the structure, which a DataStructure may also define.
SDMX_CSV_STRUCTURE_COLUMNS = ("DATAFLOW", "STRUCTURE")


def is_sdmx_datapoint_file(file_path: Path) -> bool:
    """Check if a file should be treated as SDMX when loading datapoints."""
    return file_path.suffix.lower() in SDMX_DATAPOINT_EXTENSIONS


def is_sdmx_csv_file(file_path: Path, components: Dict[str, Component]) -> bool:
    """Whether pysdmx reads this CSV file as SDMX-CSV.

    A plain CSV file and an SDMX-CSV one share the .csv extension, so the format is
    read off the header, which names the structure the rows belong to. The verdict is
    the one pysdmx gives its own readers, so a file called SDMX-CSV here is a file
    pysdmx parses. It is taken on the header line alone, which is all the CSV branch
    of that detection reads. A DataStructure that defines a Component of the name
    carrying the structure keeps its file plain.

    SDMX-CSV opens the row with the column naming the structure, and pysdmx accepts
    that column wherever it sits, so the position is read here as well: a plain file
    holding a column called DATAFLOW somewhere along the row is a plain file with a
    column of that name, which is what the engines read it as (issue #1064).
    """
    if file_path.suffix.lower() != ".csv":
        return False
    try:
        with open(file_path, encoding="utf-8-sig", errors="replace") as file:
            header = file.readline()
        _, sdmx_format = process_string_to_read(header)
    except Exception:
        return False
    if sdmx_format not in SDMX_CSV_DATA_FORMATS:
        return False
    first_column = next(csv.reader([header]), [""])[0].strip()
    if first_column not in SDMX_CSV_STRUCTURE_COLUMNS:
        return False
    return not any(column in components for column in SDMX_CSV_STRUCTURE_COLUMNS)


def drop_undefined_columns(data: pd.DataFrame, components: Dict[str, Component]) -> pd.DataFrame:
    """Drop the columns the DataStructure does not define.

    SDMX-CSV lets implementers append custom columns, and pysdmx keeps them, so an
    SDMX input carries columns with no VTL meaning. They are dropped rather than
    rejected, which is what plain input gets.
    """
    undefined = [name for name in data.columns if name not in components]
    return data.drop(columns=undefined) if undefined else data


def is_sdmx_structure_file(file_path: Path) -> bool:
    """Check if a file should be treated as SDMX structure file."""
    return file_path.suffix.lower() in SDMX_STRUCTURE_EXTENSIONS


def _extract_name_from_structure(
    structure: Union[str, Schema],
    sdmx_mappings: Optional[Dict[str, str]] = None,
) -> str:
    """
    Extract VTL dataset name from SDMX structure reference.

    Args:
        structure: Either a string URN or a Schema object from pysdmx.
        sdmx_mappings: Optional mapping from SDMX URNs to VTL dataset names.

    Returns:
        The VTL dataset name to use.
    """
    if isinstance(structure, str):
        # Check if mapping exists for this URN
        if sdmx_mappings and structure in sdmx_mappings:
            return sdmx_mappings[structure]
        # Extract short name from URN like "DataStructure=BIS:BIS_DER(1.0)" -> "BIS_DER"
        if "=" in structure and ":" in structure:
            parts = structure.split(":")
            return parts[-1].split("(")[0] if len(parts) >= 2 else structure
        return structure
    else:
        # Schema object - check mapping by short_urn first
        if (
            sdmx_mappings
            and hasattr(structure, "short_urn")
            and structure.short_urn in sdmx_mappings
        ):
            return sdmx_mappings[structure.short_urn]
        return structure.id


def extract_sdmx_dataset_name(
    file_path: Path,
    explicit_name: Optional[str] = None,
    sdmx_mappings: Optional[Dict[str, str]] = None,
) -> str:
    """
    Get the dataset name for an SDMX file by parsing its structure.

    Args:
        file_path: Path to the SDMX file.
        explicit_name: If provided, use this name directly.
        sdmx_mappings: Optional mapping from SDMX URNs to VTL dataset names.

    Returns:
        The dataset name to use.

    Raises:
        DataLoadError: If file cannot be parsed or contains no datasets.
    """
    if explicit_name is not None:
        return explicit_name

    try:
        pandas_datasets = sdmx_get_datasets(data=file_path)
    except Exception as e:
        raise DataLoadError(
            code="0-3-1-8",
            file=str(file_path),
            error=str(e),
        )

    if not pandas_datasets:
        raise DataLoadError(
            code="0-3-1-9",
            file=str(file_path),
        )

    pd_dataset = pandas_datasets[0]
    return _extract_name_from_structure(pd_dataset.structure, sdmx_mappings)


def load_sdmx_datapoints(
    components: Dict[str, Component],
    dataset_name: str,
    file_path: Path,
) -> pd.DataFrame:
    """
    Load SDMX file (.xml or .json) and return DataFrame.

    Uses pysdmx to parse the file and extract data as a DataFrame.
    Handles SDMX-specific columns (DATAFLOW, STRUCTURE, ACTION, etc.)
    and validates that required identifiers are present.

    Args:
        components: Expected components for validation.
        dataset_name: Name of the dataset for error messages.
        file_path: Path to the SDMX file.

    Returns:
        pandas DataFrame with sanitized columns.

    Raises:
        DataLoadError: If file cannot be parsed or data is invalid.
        InputValidationException: If required identifiers are missing.
    """
    try:
        pandas_datasets = sdmx_get_datasets(data=file_path)
    except Exception as e:
        raise DataLoadError(
            "0-3-1-8",
            file=str(file_path),
            error=str(e),
        )

    if not pandas_datasets:
        raise DataLoadError(
            "0-3-1-9",
            file=str(file_path),
        )

    # Use the first dataset. pysdmx reads the rows to delete (ACTION=D) of an SDMX-CSV file
    # as a dataset of their own, which comes first when they open the file: it is not the data.
    pd_dataset: PandasDataset = next(
        (dataset for dataset in pandas_datasets if dataset.action != ActionType.Delete),
        pandas_datasets[0],
    )
    data = pd_dataset.data

    # Sanitize SDMX-specific columns
    data = _sanitize_sdmx_columns(components, dataset_name, file_path, data)
    return data


def _sanitize_sdmx_columns(
    components: Dict[str, Component],
    dataset_name: str,
    file_path: Path,
    data: pd.DataFrame,
) -> pd.DataFrame:
    """
    Remove SDMX-specific columns and validate identifiers.

    Handles DATAFLOW, STRUCTURE, STRUCTURE_ID, and ACTION columns that
    are present in SDMX-CSV and SDMX-ML files but not part of VTL data.

    Args:
        components: Expected components for validation.
        dataset_name: Name of the dataset for error messages.
        file_path: Path to file for error messages.
        data: DataFrame to sanitize.

    Returns:
        Sanitized DataFrame.

    Raises:
        InputValidationException: If required identifiers are missing.
    """
    # Remove DATAFLOW column if present and not in components
    if (
        "DATAFLOW" in data.columns
        and data.columns[0] == "DATAFLOW"
        and "DATAFLOW" not in components
    ):
        data.drop(columns=["DATAFLOW"], inplace=True)

    # Remove STRUCTURE-related columns if present
    if "STRUCTURE" in data.columns and data.columns[0] == "STRUCTURE":
        if "STRUCTURE" not in components:
            data.drop(columns=["STRUCTURE"], inplace=True)
        if "STRUCTURE_ID" in data.columns:
            data.drop(columns=["STRUCTURE_ID"], inplace=True)
        # Handle ACTION column - remove deleted rows
        if "ACTION" in data.columns:
            data = data[data["ACTION"] != "D"]
            data.drop(columns=["ACTION"], inplace=True)

    data = drop_undefined_columns(data, components)

    # Validate identifiers are present
    comp_names = {c.name for c in components.values() if c.role == Role.IDENTIFIER}
    comps_missing = [id_m for id_m in comp_names if id_m not in data.columns]
    if comps_missing:
        comps_missing_str = ", ".join(comps_missing)
        raise InputValidationException(
            code="0-1-1-7", ids=comps_missing_str, file=str(file_path.name)
        )

    # Fill missing nullable components with None
    for comp_name, comp in components.items():
        if comp_name not in data:
            if not comp.nullable:
                raise DataLoadError("0-3-1-5", name=dataset_name, comp_name=comp_name)
            data[comp_name] = None

    return data


def load_sdmx_structure(
    file_path: Path,
    sdmx_mappings: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """
    Load SDMX structure file and convert to VTL JSON format.

    Args:
        file_path: Path to SDMX structure file (.xml or .json).
        sdmx_mappings: Optional mapping from SDMX URNs to VTL dataset names.

    Returns:
        VTL JSON data structure dict with 'datasets' key.

    Raises:
        DataLoadError: If file cannot be parsed or contains no structures.
    """
    from pysdmx.io import read_sdmx

    try:
        msg = read_sdmx(file_path)
    except Exception as e:
        raise DataLoadError(code="0-3-1-11", file=str(file_path), error=str(e))

    # Extract DataStructureDefinitions from the message
    structures = msg.structures if hasattr(msg, "structures") else None
    if structures is None or not structures:
        raise DataLoadError(code="0-3-1-12", file=str(file_path))

    # Filter to only include DataStructureDefinition objects
    dsds = [s for s in structures if isinstance(s, DataStructureDefinition)]
    if not dsds:
        raise DataLoadError(code="0-3-1-12", file=str(file_path))

    # Convert each DSD to VTL JSON and merge
    all_datasets: List[Dict[str, Any]] = []
    for dsd in dsds:
        # Determine dataset name: use mapping if available, otherwise use DSD ID
        dataset_name = dsd.id
        if sdmx_mappings and hasattr(dsd, "short_urn") and dsd.short_urn in sdmx_mappings:
            dataset_name = sdmx_mappings[dsd.short_urn]
        vtl_structure = to_vtl_json(dsd, dataset_name=dataset_name)
        all_datasets.extend(vtl_structure["datasets"])

    return {"datasets": all_datasets}


def _enumeration_id(component: SDMXComponent) -> Optional[str]:
    """The id of the codelist or valuelist that represents an SDMX Component, resolved or only
    referenced by its URN, or None when no codelist or valuelist represents it."""
    enumeration = component.enumeration
    if isinstance(enumeration, Codelist):
        return enumeration.id
    if enumeration is None and component.enum_ref is not None:
        reference = parse_urn(component.enum_ref)
        if reference.sdmx_type in ("Codelist", "ValueList"):
            return reference.id
    return None


def _component_type(component: SDMXComponent, codelist_types: bool) -> str:
    """The VTL type of an SDMX Component: on a codelist or valuelist, its id when
    ``codelist_types`` is set, else String; otherwise the VTL basic type of its SDMX data type."""
    enumeration_id = _enumeration_id(component)
    if enumeration_id is not None:
        return enumeration_id if codelist_types else "String"
    return VTL_DTYPES_MAPPING[component.dtype]


def to_vtl_json(
    structure: Union[DataStructureDefinition, Schema, Dataflow],
    dataset_name: Optional[str] = None,
    codelist_types: bool = False,
) -> Dict[str, Any]:
    """
    Convert a pysdmx structure to VTL-compatible JSON representation.

    This function extracts and transforms the components (dimensions, measures,
    and attributes) from the given SDMX data structure and maps them into a
    dictionary format that conforms to the expected VTL data structure schema.

    Args:
        structure: An instance of DataStructureDefinition, Schema, or Dataflow.
        dataset_name: The name of the resulting VTL dataset. If not provided,
            uses the structure's ID (or Dataflow's ID for Dataflow objects).
        codelist_types: Type a Component on a codelist or valuelist by its id instead of
            String. Defaults to False.

    Returns:
        A dictionary representing the dataset in VTL format, with keys for
        dataset name and its components, including their name, role, data type,
        and nullability.

    Raises:
        InputValidationException: If a Dataflow has no associated DSD or if its
            structure is an unresolved reference.
    """
    # Handle Dataflow by extracting its DataStructureDefinition
    if isinstance(structure, Dataflow):
        if structure.structure is None:
            raise InputValidationException(
                f"Dataflow '{structure.id}' has no associated DataStructureDefinition."
            )
        if not isinstance(structure.structure, DataStructureDefinition):
            raise InputValidationException(
                f"Dataflow '{structure.id}' structure is a reference, not resolved. "
                "Please provide a resolved Dataflow with embedded DataStructureDefinition."
            )
        # Use Dataflow ID as dataset name if not provided
        if dataset_name is None:
            dataset_name = structure.id
        structure = structure.structure

    # Use structure ID if dataset_name not provided
    if dataset_name is None:
        dataset_name = structure.id

    components = []
    NAME = "name"
    ROLE = "role"
    TYPE = "type"
    NULLABLE = "nullable"

    _components: List[SDMXComponent] = []
    _components.extend(structure.components.dimensions)
    _components.extend(structure.components.measures)
    _components.extend(structure.components.attributes)

    for c in _components:
        _type = _component_type(c, codelist_types)
        _nullability = c.role != SDMX_Role.DIMENSION
        _role = VTL_ROLE_MAPPING[c.role]

        component = {
            NAME: c.id,
            ROLE: _role,
            TYPE: _type,
            NULLABLE: _nullability,
        }

        components.append(component)

    result = {"datasets": [{"name": dataset_name, "DataStructure": components}]}

    return result
