import copy
import pickle
import warnings
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple, Union, cast

import pandas as pd
from pysdmx.io.pd import PandasDataset
from pysdmx.model import TransformationScheme
from pysdmx.model.dataflow import Schema

from vtlengine._input_types import (
    DatapointsInput,
    DataStructureInput,
    DataStructuresInput,
    ExternalRoutinesInput,
    ScalarValuesInput,
    ScriptInput,
    SdmxMappingsInput,
    ValueDomainsInput,
)
from vtlengine.API._InternalApi import (
    _check_output_folder,
    _check_script,
    _fill_data,
    _handle_scalars_values,
    _handle_url_datapoints,
    _is_url,
    _load_inputs,
    _return_only_persistent_datasets,
    ast_to_sdmx,
    load_datasets,
    load_datasets_with_data,
    load_external_routines,
    load_value_domains,
    load_vtl,
)
from vtlengine.API._sdmx_utils import _build_mapping_dict, _convert_sdmx_mappings
from vtlengine.AST import Start
from vtlengine.AST.ASTConstructor import ASTVisitor
from vtlengine.AST.ASTString import ASTString
from vtlengine.AST.DAG import DAGAnalyzer
from vtlengine.AST.Grammar._cpp_parser import parser_lock, vtl_cpp_parser
from vtlengine.duckdb_transpiler.Config.config import configured_connection
from vtlengine.duckdb_transpiler.io import (
    execute_queries,
    extract_datapoint_paths,
    is_s3_uri,
    validate_datapoints,
)
from vtlengine.duckdb_transpiler.Transpiler import SQLTranspiler
from vtlengine.Exceptions import InputValidationException, VTLSyntaxError
from vtlengine.files.output import format_date_iso8601
from vtlengine.files.output._time_period_representation import (
    TimePeriodRepresentation,
    format_time_period_external_representation,
)
from vtlengine.files.sdmx_handler import to_vtl_json
from vtlengine.Interpreter import InterpreterAnalyzer
from vtlengine.Model import Dataset, ExternalRoutine, Scalar, ValueDomain
from vtlengine.Utils._recursion import recursion_headroom, with_recursion_headroom

if int(pd.__version__.split(".")[0]) < 3:
    pd.options.mode.chained_assignment = None


def _extract_input_datasets(script: ScriptInput) -> List[str]:
    if isinstance(script, TransformationScheme):
        vtl_script = _check_script(script)
    elif isinstance(script, (str, Path)):
        vtl_script = load_vtl(script)
    else:
        raise TypeError("Unsupported script type.")

    ast = create_ast(vtl_script)
    dag_inputs = DAGAnalyzer.ds_structure(ast).global_inputs

    return dag_inputs


def prettify(script: ScriptInput) -> str:
    """
    Function that prettifies the VTL script given.

    Args:
        script: VTL script as a string, a Transformation Scheme object or Path with the VTL script.

    Returns:
        A str with the prettified VTL script.
    """
    from vtlengine.AST.ASTComment import create_ast_with_comments

    checking = _check_script(script)
    vtl = load_vtl(checking)
    ast = create_ast_with_comments(vtl)
    return ASTString(pretty=True).render(ast)


def create_ast(text: str) -> Start:
    """
    Function that creates the AST object.

    Args:
        text: Vtl string expression that will be used to create the AST object.

    Returns:
        The ast object.

    Raises:
        Exception: When the vtl syntax expression is wrong.
    """
    text = text + "\n"
    # The C++ parser holds the parse tree in process-global state and hands Python
    # raw pointers into it, so parse() and the lazy tree traversal in visitStart()
    # must run under parser_lock to stay safe across threads (see parser_lock docs).
    with parser_lock:
        cst = vtl_cpp_parser.parse(text)
        error = vtl_cpp_parser.get_syntax_error()
        if error is not None:
            raise VTLSyntaxError(
                line=error["line"],
                column=error["column"] + 1,
                detail=error["message"],
                source_line=error["source_line"],
                underline_length=error["underline_length"],
            )
        visitor = ASTVisitor()
        with recursion_headroom():
            ast = visitor.visitStart(cst)
    # create_dag walks the materialised pure-Python AST: it holds no parser
    # pointers, so it runs outside the lock (still under recursion headroom).
    with recursion_headroom():
        DAGAnalyzer.create_dag(ast)
    return ast


def validate_dataset(
    data_structures: DataStructuresInput,
    datapoints: Optional[DatapointsInput] = None,
    scalar_values: Optional[ScalarValuesInput] = None,
    use_duckdb: bool = False,
    value_domains: Optional[ValueDomainsInput] = None,
) -> None:
    """
    Validate that datasets can be loaded from the given data_structures and optional datapoints.

    Args:
        data_structures: Dict, Path, str, pysdmx Schema, DataStructureDefinition or Dataflow, \
        or a List of them, with the data structures.
        datapoints: Optional Dict, Path, or List of Dict/Path objects representing datapoints.
        scalar_values: Optional Dict with scalar values to be used in the datasets.
        use_duckdb: If True, load the datapoints with the DuckDB engine, as \
        run(use_duckdb=True) loads them, instead of pandas. (default: False)
        value_domains: Dict or Path, or List of Dicts or Paths of the value domains \
        the type of a Component can name. (default: None)

    Raises:
        Exception: If the data structures or datapoints are invalid or cannot be loaded.
    """
    vd = load_value_domains(value_domains) if value_domains is not None else None
    if not use_duckdb:
        load_datasets_with_data(
            data_structures, datapoints, scalar_values, validate=True, value_domains=vd
        )
        return
    datasets, scalars = load_datasets(data_structures, value_domains=vd)
    _handle_scalars_values(scalars, scalar_values)
    _load_url_datapoints(datapoints, data_structures, None, datasets)
    path_dict, dataframe_dict = extract_datapoint_paths(datapoints, datasets)
    with configured_connection() as conn:
        validate_datapoints(conn, path_dict, dataframe_dict, datasets)


def validate_value_domain(
    input: ValueDomainsInput,
) -> None:
    """
    Validate ValueDomain(s) using JSON Schema.

    Args:
        input: Dict, Path or ValueDomain, or a List of them, with the value domain definitions.

    Raises:
        Exception: If the input file is invalid, does not exist,
                   or the JSON content does not follow the schema.
    """
    load_value_domains(input)


def validate_external_routine(
    input: ExternalRoutinesInput,
) -> None:
    """
    Validate External Routine(s) using JSON Schema and SQLGlot.

    Args:
        input: Dict, Path, or List of Dict/Path objects representing external routines.

    Raises:
        Exception: If JSON schema validation fails,
                   SQL syntax is invalid, or file type is wrong.
    """
    load_external_routines(input)


@with_recursion_headroom
def semantic_analysis(
    script: ScriptInput,
    data_structures: DataStructuresInput,
    value_domains: Optional[ValueDomainsInput] = None,
    external_routines: Optional[ExternalRoutinesInput] = None,
    sdmx_mappings: Optional[SdmxMappingsInput] = None,
    skip_value_domain_checks: bool = False,
) -> Dict[str, Dataset]:
    """
    Checks if the vtl scripts and its related datastructures are valid. As part of the compatibility
    with pysdmx library, the vtl script can be a Transformation Scheme object, which availability as
    input is going to be serialized as a string VTL script.

    Concepts you may need to know:

    - Vtl script: The script that shows the set of operations to be executed.

    - Data Structure: JSON file that contains the structure and the name for the dataset(s) \
    (and/or scalar) about the datatype (String, integer or number), \
    the role (Identifier, Attribute or Measure) and the nullability each component has.

    - Value domains: Collection of unique values on the same datatype.

    - External routines: SQL query used to transform a dataset.

    This function has the following params:

    Args:
        script: Vtl script as a string, Transformation Scheme object or Path to the folder \
        that holds the vtl script.
        data_structures: Dict or Path (file or folder), \
        or List of Dicts or Paths with the data structures JSON files.
        value_domains: Dict, Path or ValueDomain, or List of them, with the value domains. \
        (default:None) A Dict or a Path to a JSON file (or folder of JSON files) holds the \
        value domain definitions, one or a list of them per file; a ValueDomain object is \
        used as it is. \
        Check the following example: \
        :doc:`Extra Inputs <extra_inputs>`.

        external_routines: Dict or Path, or List of Dicts or Paths of the \
        external routines JSON files. (default: None) It is passed as an object, that can be read \
        from a Path or from a dictionary. Furthermore, a list of those objects can be passed. \
        A JSON file holds one routine or a list of them, each used under its name. \
        Check the following example: \
        :doc:`Extra Inputs <extra_inputs>`.

        sdmx_mappings: A dictionary or VtlDataflowMapping object that maps SDMX URNs \
        (e.g., "Dataflow=MD:TEST_DF(1.0)") to VTL dataset names. (default: None)

        skip_value_domain_checks: If True, the checks of the rulesets and the viral \
        propagation rules on value domains are skipped: a value domain of a ruleset signature \
        that is not given, the Components bound to a ruleset and their values, the code items \
        of a hierarchical ruleset and the constants of a viral propagation rule. The input data \
        and a cast into a value domain are still checked. (default: False)

    Returns:
        The computed datasets.

    Raises:
        Exception: If the files have the wrong format, or they do not exist, \
        or their Paths are invalid.
    """

    # Convert sdmx_mappings to dict format for internal use
    mapping_dict = _convert_sdmx_mappings(sdmx_mappings)

    # AST generation
    checking = _check_script(script)
    vtl = load_vtl(checking)
    ast = create_ast(vtl)

    # Handling of library items, the value domains first as a Component type can name one
    vd = None
    if value_domains is not None:
        vd = load_value_domains(value_domains)

    # Loading datasets from file/dict/pysdmx objects/URLs
    datasets, scalars = load_datasets(data_structures, mapping_dict, vd)

    ext_routines = None
    if external_routines is not None:
        ext_routines = load_external_routines(external_routines)

    # Running the interpreter
    interpreter = InterpreterAnalyzer(
        datasets=datasets,
        value_domains=vd,
        external_routines=ext_routines,
        scalars=scalars,
        only_semantic=True,
        skip_value_domain_checks=skip_value_domain_checks,
    )
    result = interpreter.visit(ast)
    return result


def _copy_ast(ast: Start) -> Start:
    """Return an independent copy of ``ast``, which the semantic analysis modifies.

    A pickle round trip copies the plain-data AST several times faster than
    ``copy.deepcopy``; an AST holding something pickle cannot handle is deep-copied.
    """
    try:
        # Only the bytes just produced from ``ast`` are loaded, never outside data
        payload = pickle.dumps(ast, protocol=pickle.HIGHEST_PROTOCOL)
        return cast(Start, pickle.loads(payload))  # noqa: S301
    except (pickle.PicklingError, TypeError, AttributeError):
        return copy.deepcopy(ast)


def _analyse_script(
    ast: Start,
    datasets: Dict[str, Dataset],
    value_domains: Optional[Dict[str, ValueDomain]],
    external_routines: Optional[Dict[str, ExternalRoutine]],
    scalars: Dict[str, Scalar],
    skip_value_domain_checks: bool = False,
) -> Tuple[Dict[str, Any], InterpreterAnalyzer]:
    """The semantic analysis of the whole script, over copies of the inputs, which both engines
    run before they read or compute any data, so a script with a structural error raises it
    whatever its data hold (issue #1352). The Scalars carry the values given to the run.

    Returns the structures of the results and the interpreter that analysed the script.
    """
    interpreter = InterpreterAnalyzer(
        datasets=copy.deepcopy(datasets),
        value_domains=value_domains,
        external_routines=external_routines,
        scalars=copy.deepcopy(scalars),
        only_semantic=True,
        return_only_persistent=False,
        skip_value_domain_checks=skip_value_domain_checks,
    )
    return interpreter.visit(_copy_ast(ast)), interpreter


def _load_url_datapoints(
    datapoints: Any,
    data_structures: Any,
    mapping_dict: Optional[Dict[str, str]],
    input_datasets: Dict[str, Dataset],
) -> None:
    """Load URL datapoints via pysdmx and merge them into datapoints as DataFrames.

    URL datapoints require data_structures to be a file path or URL string.
    """
    if isinstance(datapoints, dict) and isinstance(data_structures, (str, Path)):
        url_datapoints = {k: v for k, v in datapoints.items() if isinstance(v, str) and _is_url(v)}
        if url_datapoints:
            url_ds, _, url_dfs = _handle_url_datapoints(
                url_datapoints, data_structures, mapping_dict
            )
            input_datasets.update(url_ds)
            for url_name, url_df in url_dfs.items():
                datapoints[url_name] = url_df
            for url_name in url_datapoints:
                if url_name in datapoints and isinstance(datapoints[url_name], str):
                    del datapoints[url_name]


@with_recursion_headroom
def _run_with_duckdb(
    script: ScriptInput,
    data_structures: DataStructuresInput,
    datapoints: DatapointsInput,
    value_domains: Optional[ValueDomainsInput] = None,
    external_routines: Optional[ExternalRoutinesInput] = None,
    return_only_persistent: bool = True,
    scalar_values: Optional[ScalarValuesInput] = None,
    output_folder: Optional[Union[str, Path]] = None,
    time_period_output_format: str = "vtl",
    sdmx_mappings: Optional[SdmxMappingsInput] = None,
    output_format: Literal["csv", "parquet"] = "csv",
    skip_value_domain_checks: bool = False,
) -> Dict[str, Union[Dataset, Scalar]]:
    """
    Run VTL script using DuckDB as the execution engine.

    This function transpiles VTL to SQL and executes it using DuckDB.
    Always uses DAG analysis for efficient dataset loading/saving scheduling.
    When output_folder is provided, saves results to disk using ``output_format``
    (``"csv"`` by default, or ``"parquet"``).
    """
    # Convert sdmx_mappings to dict format for internal use
    mapping_dict = _convert_sdmx_mappings(sdmx_mappings)

    # AST generation
    script = _check_script(script)
    vtl = load_vtl(script)
    ast = create_ast(vtl)
    dag = DAGAnalyzer.create_dag(ast)

    # Load datasets structure (without data), after the value domains a Component type
    # can name
    loaded_vds = load_value_domains(value_domains) if value_domains else None
    input_datasets, input_scalars = load_datasets(data_structures, mapping_dict, loaded_vds)

    # The datapoints are checked after the structures and before the scalar values, the
    # external routines and the output folder, in the order of the pandas engine, so a bad
    # input is reported first and creates no output folder (issue #1349)
    _load_url_datapoints(datapoints, data_structures, mapping_dict, input_datasets)

    # Extract paths without pandas validation (DuckDB-optimized)
    # This avoids the double CSV read that load_datasets_with_data causes
    path_dict, dataframe_dict = extract_datapoint_paths(datapoints, input_datasets)

    # Apply scalar values if provided, casting them to the declared data type
    _handle_scalars_values(input_scalars, scalar_values)

    # Run semantic analysis to get output structures
    loaded_routines = load_external_routines(external_routines) if external_routines else None

    # Checking the output path to be a folder before the analysis, as the pandas engine does
    output_folder = _check_output_folder(output_folder, use_duckdb=True)

    semantic_results, interpreter = _analyse_script(
        ast, input_datasets, loaded_vds, loaded_routines, input_scalars, skip_value_domain_checks
    )

    # Separate output datasets and scalars
    output_datasets: Dict[str, Dataset] = {}
    output_scalars: Dict[str, Scalar] = {}
    for name, result in semantic_results.items():
        if isinstance(result, Dataset):
            output_datasets[name] = result
        elif isinstance(result, Scalar):
            output_scalars[name] = result

    # Get DAG analysis for efficient load/save scheduling
    ds_analysis = DAGAnalyzer.ds_structure(ast)

    # Create transpiler and generate SQL
    transpiler = SQLTranspiler(
        input_datasets=input_datasets,
        output_datasets=output_datasets,
        input_scalars=input_scalars,
        output_scalars=output_scalars,
        value_domains=loaded_vds or {},
        external_routines=loaded_routines or {},
        dag=dag,
        udo_results=interpreter.udo_results,
        time_period_output_format=time_period_output_format,
        skip_value_domain_checks=skip_value_domain_checks,
    )
    queries = transpiler.transpile(ast)

    # An S3 URI reaches DuckDB as written: as a Path, its "//" would collapse into a local folder
    output_folder_path: Optional[Union[str, Path]] = None
    if output_folder:
        output_folder_path = output_folder if is_s3_uri(output_folder) else Path(output_folder)

    # Create DuckDB connection and execute queries with DAG scheduling
    with configured_connection() as conn:
        results = execute_queries(
            conn=conn,
            queries=queries,
            ds_analysis=ds_analysis,
            path_dict=path_dict,
            dataframe_dict=dataframe_dict,
            input_datasets=input_datasets,
            output_datasets=output_datasets,
            output_scalars=output_scalars,
            output_folder=output_folder_path,
            return_only_persistent=return_only_persistent,
            time_period_output_format=time_period_output_format,
            output_format=output_format,
        )

    # Applying output format (Date ISO 8601 T separator, TimePeriod representation)
    if output_folder_path is None:
        time_period_representation = TimePeriodRepresentation.check_value(time_period_output_format)
        for obj in results.values():
            if isinstance(obj, (Dataset, Scalar)):
                format_date_iso8601(obj)
                format_time_period_external_representation(obj, time_period_representation)

    return results


@with_recursion_headroom
def run(
    script: ScriptInput,
    data_structures: DataStructuresInput,
    datapoints: DatapointsInput,
    value_domains: Optional[ValueDomainsInput] = None,
    external_routines: Optional[ExternalRoutinesInput] = None,
    time_period_output_format: str = "vtl",
    return_only_persistent: bool = True,
    output_folder: Optional[Union[str, Path]] = None,
    scalar_values: Optional[ScalarValuesInput] = None,
    sdmx_mappings: Optional[SdmxMappingsInput] = None,
    use_duckdb: bool = False,
    output_format: Literal["csv", "parquet"] = "csv",
    skip_value_domain_checks: bool = False,
) -> Dict[str, Union[Dataset, Scalar]]:
    """
    Run is the main function of the ``API``, which mission is to execute
    the vtl operation over the data.

    Concepts you may need to know:

    - Vtl script: The script that shows the set of operations to be executed.

    - Data Structure: JSON file that contains the structure and the name for the dataset(s) \
    (and/or scalar) about the datatype (String, integer or number), \
    the role (Identifier, Attribute or Measure) and the nullability each component has.

    - Data point: `Pandas Dataframe \
    <https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html>`_ \
    that holds the data related to the Dataset.

    - Value domains: Collection of unique values on the same datatype.

    - External routines: SQL query used to transform a dataset.

    .. important::
        The data structure and the data points must have the same dataset
        name to be loaded correctly.

    .. important::
        If pointing to a Path, dataset_name will be taken from the file name.
        Example: If the path is 'path/to/data.csv', the dataset name will be 'data'.

    .. important::
        S3 URIs (``s3://bucket-name/path/to/data.csv``) are only supported when
        ``use_duckdb=True``. The DuckDB backend handles S3 access via the
        `httpfs extension <https://duckdb.org/docs/extensions/httpfs/s3api.html>`_.

        The following environment variables must be set (from the AWS account):

        - ``AWS_ACCESS_KEY_ID``
        - ``AWS_SECRET_ACCESS_KEY``
        - ``AWS_DEFAULT_REGION`` (optional)

    Before the execution, the DAG analysis reviews if the VTL script is a direct acyclic graph.

    This function has the following params:

    Args:
        script: VTL script as a string, a Transformation Scheme object or Path with the VTL script.

        data_structures: Dict, Path, URL string, pysdmx object, or a List of these with the \
        data structures. Supports VTL JSON format (dict or .json file), SDMX structure files \
        (.xml or SDMX-JSON), HTTP/HTTPS URLs to SDMX structure endpoints, \
        or pysdmx objects (Schema, DataStructureDefinition, Dataflow). \
        When datapoints contains HTTP/HTTPS URLs, data_structures must be a file path or URL \
        pointing to an SDMX structure file.

        datapoints: Dict, Path or List of Paths with data. \
        Supports plain CSV files and SDMX files (.xml for SDMX-ML, .json for SDMX-JSON, \
        and .csv for SDMX-CSV with embedded structure). SDMX files are automatically \
        detected by extension and loaded using pysdmx. For SDMX files requiring \
        external structure files, use the :obj:`run_sdmx` function instead. \
        You can also use a custom name for the dataset by passing a dictionary with \
        the dataset name as key and the Path or DataFrame as value. \
        S3 URIs are supported when ``use_duckdb=True``. \
        Check the following example: \
        :doc:`Extra Inputs <extra_inputs>`.

        value_domains: Dict, Path or ValueDomain, or List of them, with the value domains. \
        (default:None) A Dict or a Path to a JSON file (or folder of JSON files) holds the \
        value domain definitions, one or a list of them per file; a ValueDomain object is \
        used as it is. \
        Check the following example: \
        :doc:`Extra Inputs <extra_inputs>`.

        external_routines: Dict or Path, or List of Dicts or Paths of the \
        external routines JSON files. (default: None) It is passed as an object, that can be read \
        from a Path or from a dictionary. Furthermore, a list of those objects can be passed. \
        A JSON file holds one routine or a list of them, each used under its name. \
        Check the following example: \
        :doc:`Extra Inputs <extra_inputs>`.

        time_period_output_format: String with the possible values \
        ("sdmx_gregorian", "sdmx_reporting", "vtl", "natural") for the representation of the \
        Time Period components.

        return_only_persistent: If True, run function will only return the results of \
        Persistent Assignments. (default: True)

        output_folder: Path to the output folder. A missing folder is created with its \
        parents when the first result is written; an existing file, or a missing path with \
        a file suffix (``result.csv``), raises ``0-3-1-2``. An empty string is no output \
        folder, as None is. S3 URIs are supported when ``use_duckdb=True``. (default: None)

        scalar_values: Dict with the scalar values to be used in the VTL script.

        sdmx_mappings: A dictionary or VtlDataflowMapping object that maps SDMX URNs \
        (e.g., "Dataflow=MD:TEST_DF(1.0)") to VTL dataset names. This parameter is \
        primarily used when calling run() from run_sdmx() to pass mapping configuration.

        use_duckdb: If True, use DuckDB as the execution engine instead of pandas. \
        This transpiles VTL to SQL and executes it using DuckDB, which can be more \
        efficient for large datasets. S3 URIs for datapoints and output_folder \
        are only supported with this option enabled. (default: False)

        output_format: Output file format used when ``output_folder`` is set.
            Either ``"csv"`` (default) or ``"parquet"``.

        skip_value_domain_checks: If True, the checks of the rulesets and the viral \
        propagation rules on value domains are skipped: a value domain of a ruleset signature \
        that is not given, the Components bound to a ruleset and their values, the code items \
        of a hierarchical ruleset and the constants of a viral propagation rule. The input data \
        and a cast into a value domain are still checked. (default: False)

    Returns:
       The datasets are produced without data if the output folder is defined.

    Raises:
        Exception: If the files have the wrong format, or they do not exist, \
        or their Paths are invalid.

    """
    if output_format == "parquet" and not use_duckdb:
        warnings.warn(
            "output_format='parquet' has no effect when use_duckdb=False; "
            "the pandas backend always writes CSV.",
            UserWarning,
            stacklevel=2,
        )

    # Use DuckDB execution engine if requested (check early to avoid unnecessary processing)
    if use_duckdb:
        return _run_with_duckdb(
            script=script,
            data_structures=data_structures,
            datapoints=datapoints,
            value_domains=value_domains,
            external_routines=external_routines,
            return_only_persistent=return_only_persistent,
            scalar_values=scalar_values,
            output_folder=output_folder,
            time_period_output_format=time_period_output_format,
            sdmx_mappings=sdmx_mappings,
            output_format=output_format,
            skip_value_domain_checks=skip_value_domain_checks,
        )

    # Convert sdmx_mappings to dict format for internal use
    mapping_dict = _convert_sdmx_mappings(sdmx_mappings)

    # AST generation
    script = _check_script(script)
    vtl = load_vtl(script)
    ast = create_ast(vtl)

    # Handling of library items, the value domains first as a Component type can name one
    vd = None
    if value_domains is not None:
        vd = load_value_domains(value_domains)

    # Loading datasets and the scalar values, and checking where the datapoints are (handles
    # URLs, file paths, DataFrames), without checking any data yet
    datasets, scalars, path_dict, dataframes = _load_inputs(
        data_structures, datapoints, scalar_values, mapping_dict, vd
    )

    ext_routines = None
    if external_routines is not None:
        ext_routines = load_external_routines(external_routines)

    # Checking the output path to be a directory; an empty string is no output folder
    output_folder = _check_output_folder(output_folder)

    # The semantic analysis of the whole script comes before any data is checked or computed,
    # in the order of the DuckDB engine
    _analyse_script(ast, datasets, vd, ext_routines, scalars, skip_value_domain_checks)

    # Checking time period output format value
    time_period_representation = TimePeriodRepresentation.check_value(time_period_output_format)

    # Checking the DataFrames given as datapoints
    _fill_data(datasets, dataframes)

    # VTL Efficient analysis
    ds_analysis = DAGAnalyzer.ds_structure(ast)

    # Running the interpreter
    interpreter = InterpreterAnalyzer(
        datasets=datasets,
        value_domains=vd,
        external_routines=ext_routines,
        ds_analysis=ds_analysis,
        datapoints_paths=cast(Optional[Dict[str, Path]], path_dict),
        output_path=output_folder,
        time_period_representation=time_period_representation,
        return_only_persistent=return_only_persistent,
        scalars=scalars,
        skip_value_domain_checks=skip_value_domain_checks,
    )
    result = interpreter.visit(ast)

    # Applying output format (Date ISO 8601 T separator, TimePeriod representation)
    for obj in result.values():
        if not isinstance(obj, (Dataset, Scalar)):
            continue
        if isinstance(obj, Dataset):
            obj.sort_components()
        if output_folder is None:
            format_date_iso8601(obj)
            format_time_period_external_representation(obj, time_period_representation)
        elif isinstance(obj, Scalar):
            format_time_period_external_representation(obj, time_period_representation)

    # Returning only persistent datasets
    if return_only_persistent:
        return _return_only_persistent_datasets(result, ast)
    return result


def run_sdmx(
    script: ScriptInput,
    datasets: Sequence[PandasDataset],
    mappings: Optional[SdmxMappingsInput] = None,
    value_domains: Optional[ValueDomainsInput] = None,
    external_routines: Optional[ExternalRoutinesInput] = None,
    time_period_output_format: str = "vtl",
    return_only_persistent: bool = True,
    output_folder: Optional[Union[str, Path]] = None,
    use_duckdb: bool = False,
    output_format: Literal["csv", "parquet"] = "csv",
    skip_value_domain_checks: bool = False,
) -> Dict[str, Union[Dataset, Scalar]]:
    """
    Executes a VTL script using a list of pysdmx `PandasDataset` objects.

    This function prepares the required VTL data structures and datapoints from
    the given list of pysdmx `PandasDataset` objects. It validates each
    `PandasDataset` uses a valid `Schema` instance as its structure. Each `Schema` is converted
    to the appropriate VTL JSON data structure, and the Pandas Dataframe is extracted.

    .. important::
        We recommend to use this function in combination with the
        `get_datasets <https://py.sdmx.io/howto/io_data.html>`_
        pysdmx method.

    .. important::
        When ``mappings`` is not provided, ``run_sdmx`` only accepts exactly one
        dataset, and the script must reference exactly one input — they are
        auto-matched (the script's input name becomes the alias for the
        dataset's `Schema`). For any other case, pass an explicit ``mappings``
        argument that maps each dataset's short-URN to the VTL alias used in
        the script. See `PandasDataset
        <https://py.sdmx.io/howto/io_data.html>`_ in the pysdmx documentation.

    The function then calls the :obj:`run <vtlengine.API>` function with the provided VTL
    script and prepared inputs.

    Before the execution, the DAG analysis reviews if the generated VTL script is a direct acyclic
    graph.

    Args:
        script: VTL script as a string, a Transformation Scheme object or Path with the VTL script.

        datasets: A list of PandasDataset.

        mappings: A dictionary or VtlDataflowMapping object that maps the dataset names.

        value_domains: Dict, Path or ValueDomain, or List of them, with the value domains. \
        (default:None) A Dict or a Path to a JSON file (or folder of JSON files) holds the \
        value domain definitions, one or a list of them per file; a ValueDomain object is \
        used as it is. \
        Check the following example: \
        :doc:`Extra Inputs <extra_inputs>`.

        external_routines: Dict or Path, or List of Dicts or Paths of the \
        external routines JSON files. (default: None) It is passed as an object, that can be read \
        from a Path or from a dictionary. Furthermore, a list of those objects can be passed. \
        A JSON file holds one routine or a list of them, each used under its name. \
        Check the following example: \
        :doc:`Extra Inputs <extra_inputs>`.

        time_period_output_format: String with the possible values \
        ("sdmx_gregorian", "sdmx_reporting", "vtl", "natural") for the representation of the \
        Time Period components.

        return_only_persistent: If True, run function will only return the results of \
        Persistent Assignments. (default: True)

        output_folder: Path to the output folder, checked as in :obj:`run`. (default: None)

        use_duckdb: If True, use DuckDB as the execution engine instead of pandas. \
        This transpiles VTL to SQL and executes it using DuckDB, which can be more \
        efficient for large datasets. (default: False)

        output_format: Output file format used when ``output_folder`` is set.
            Either ``"csv"`` (default) or ``"parquet"``.

        skip_value_domain_checks: If True, the checks of the rulesets and the viral \
        propagation rules on value domains are skipped: a value domain of a ruleset signature \
        that is not given, the Components bound to a ruleset and their values, the code items \
        of a hierarchical ruleset and the constants of a viral propagation rule. The input data \
        and a cast into a value domain are still checked. (default: False)

    Returns:
       The datasets are produced without data if the output folder is defined.

    Raises:
        SemanticError: If any dataset does not contain a valid `Schema` instance as its structure.

    """
    # Validate datasets input type
    if not isinstance(datasets, (list, tuple)) or any(
        not isinstance(ds, PandasDataset) for ds in datasets
    ):
        type_ = type(datasets).__name__
        if isinstance(datasets, (list, tuple)):
            object_typing = {type(o).__name__ for o in datasets}
            type_ = f"{type_}[{', '.join(object_typing)}]"
        raise InputValidationException(code="0-1-3-7", type_=type_)

    # Build mapping from SDMX URNs to VTL dataset names
    input_names = _extract_input_datasets(script)
    mapping_dict = _build_mapping_dict(datasets, mappings, input_names)

    # Validate all mapped names exist in the script
    for vtl_name in mapping_dict.values():
        if vtl_name not in input_names:
            raise InputValidationException(code="0-1-3-5", dataset_name=vtl_name)

    # Convert PandasDatasets to VTL data structures and datapoints
    datapoints_dict: Dict[str, Union[pd.DataFrame, str, Path]] = {}
    data_structures_list: List[DataStructureInput] = []
    for dataset in datasets:
        schema = dataset.structure
        if not isinstance(schema, Schema):
            raise InputValidationException(code="0-1-3-2", schema=schema)
        if schema.short_urn not in mapping_dict:
            raise InputValidationException(code="0-1-3-4", short_urn=schema.short_urn)
        dataset_name = mapping_dict[schema.short_urn]
        vtl_structure = to_vtl_json(schema, dataset_name)
        data_structures_list.append(vtl_structure)
        defined = {comp["name"] for comp in vtl_structure["datasets"][0]["DataStructure"]}
        undefined = [name for name in dataset.data.columns if name not in defined]
        datapoints_dict[dataset_name] = (
            dataset.data.drop(columns=undefined) if undefined else dataset.data
        )

    # Validate all script inputs are mapped
    missing = [name for name in input_names if name not in mapping_dict.values()]
    if missing:
        raise InputValidationException(code="0-1-3-6", missing=missing)

    return run(
        script=script,
        data_structures=data_structures_list,
        datapoints=datapoints_dict,
        value_domains=value_domains,
        external_routines=external_routines,
        time_period_output_format=time_period_output_format,
        return_only_persistent=return_only_persistent,
        output_folder=output_folder,
        sdmx_mappings=mappings,
        use_duckdb=use_duckdb,
        output_format=output_format,
        skip_value_domain_checks=skip_value_domain_checks,
    )


def generate_sdmx(
    script: Union[str, Path], agency_id: str, id: str, version: str = "1.0"
) -> TransformationScheme:
    """
    Function that generates a TransformationScheme object from a VTL script.

    The TransformationScheme object is the SDMX representation of the VTL script. \
    For more details please check the `SDMX IM VTL objects \
    <https://sdmx.org/wp-content/uploads/SDMX_3-0-0_SECTION_2_FINAL-1_0.pdf#page=146>`_, line 2266.

    Args:
        script: A string with the VTL script.
        agency_id: The Agency ID used in the generated `TransformationScheme` object.
        id: The given id of the generated `TransformationScheme` object.
        version: The Version used in the generated `TransformationScheme` object. (default: "1.0")

    Returns:
        The generated Transformation Scheme object.
    """
    vtl = load_vtl(script)
    ast = create_ast(vtl)
    result = ast_to_sdmx(ast, agency_id, id, version)
    return result
