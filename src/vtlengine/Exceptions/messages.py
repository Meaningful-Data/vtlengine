"""
Exceptions.messages.py
======================

Description
-----------
All exceptions exposed by the Vtl engine.
"""
# -------------- Codification --------------
#
# -------------- INPUT ERRORS --------------
# 0-1-X-X = Input Validation Errors
# 0-2-X-X = JSON Schema Errors
# 0-3-X-X = DataLoad Errors
# 0-4-X-X = Configuration Errors
# 0-5-X-X = Script Errors
#
# -------------- SEMANTIC ERRORS --------------
# 1-1-X-X = Operators Semantic Errors
# 1-2-X-X = Semantic Analyzer Errors
# 1-3-X-X = AST Errors
#
# -------------- RUNTIME ERRORS --------------
# 2-X-X-X = RunTime Operator Errors

centralised_messages = {
    # Input Validation errors
    "0-1-0-1": {
        "message": "Trying to redefine input Datasets {dataset}.",
        "description": "Raised when the user attempts to redefine an input Dataset "
        "that already exists.",
    },
    "0-1-1-1": {
        "message": "invalid script format type: {format_}. Input must be a string, "
        "TransformationScheme or Path object",
        "description": "Occurs when the script input type is not valid. It must be "
        "a string, TransformationScheme, or Path object.",
    },
    "0-1-1-2": {
        "message": "The provided input {input} can not be used in this instance.",
        "description": "Raised when an input Dataset or value cannot be used in "
        "the current context.",
    },
    "0-1-1-3": {
        "message": "Invalid file extension: expected {expected_ext}, got {ext}",
        "description": "Occurs when a file has an incorrect extension compared "
        "to the expected one.",
    },
    "0-1-1-6": {
        "message": "Duplicated records. Combination of Identifiers are repeated.",
        "description": "Raised when duplicate rows are detected based on the Identifiers "
        "combination.",
    },
    "0-1-1-7": {
        "message": "G1 - The provided CSV file is empty.",
        "description": "Occurs when the input CSV file does not contain any data.",
    },
    "0-1-1-8": {
        "message": "The following Identifiers {ids} were not found, review file {file}.",
        "description": "Raised when certain expected Identifiers are missing in the input Dataset.",
    },
    "0-1-1-9": {
        "message": "You have a problem related with commas, review rfc4180 standard, "
        "review file {file}.",
        "description": "Occurs when CSV formatting issues are detected, particularly with commas, "
        "violating RFC4180.",
    },
    "0-1-1-11": {
        "message": "Wrong data in the file for this Scalar/Dataset {name}.",
        "description": "Raised when a Scalar or Dataset contains invalid or inconsistent data.",
    },
    "0-1-1-13": {
        "message": "Invalid key on {field} field: {key}{closest_key}.",
        "description": "Occurs when a key provided in the Dataset does not exist in the field.",
    },
    "0-1-1-14": {
        "message": "Empty Datasets {dataset1} and {dataset2} shape missmatch.",
        "description": "Raised when two Datasets are empty or have incompatible shapes.",
    },
    "0-1-1-15": {
        "message": "Invalid time_period_output_format value: '{value}'. "
        "Allowed formats: {valid_options}.",
        "description": "Raised when the provided time period output format "
        "is not one of the supported representations.",
    },
    "0-1-1-16": {
        "message": "Invalid output_format value: '{value}'. Allowed formats: {valid_options}.",
        "description": "Raised when the provided output_format is not one "
        "of the supported file formats.",
    },
    "0-1-1-17": {
        "message": "File {file} is empty: no line naming its columns was found in it.",
        "description": "Raised when a datapoint file holds nothing at all. A file holding "
        "only the line that names its columns is a Data Set with no Data Points, and loads.",
    },
    "0-1-1-18": {
        "message": "Identifier {name} cannot be nullable.",
        "description": "Raised when an Identifier Component is declared nullable.",
    },
    "0-1-1-19": {
        "message": "The number of components must match the number of columns in the data of "
        "Dataset {name}.",
        "description": "Raised when the data of a Dataset does not have one column per Component.",
    },
    "0-1-1-20": {
        "message": "Component {comp_name} not found in the data of Dataset {name}.",
        "description": "Raised when the data of a Dataset has no column for one of its Components.",
    },
    "0-1-1-21": {
        "message": "The setlist of Value Domain {name} must have unique values. Duplicated values: "
        "{duplicated}",
        "description": "Raised when the setlist of a Value Domain repeats a value, also written "
        "in another form of its type, such as the time periods 2020Q1 and 2020-Q1.",
    },
    "0-1-1-22": {
        "message": "Empty JSON string for ValueDomain",
        "description": "Raised when a Value Domain is read from an empty JSON string.",
    },
    "0-1-1-23": {
        "message": "Invalid format for ValueDomain. Requires name, type and setlist.",
        "description": "Raised when a Value Domain lacks its name, type or setlist.",
    },
    "0-1-1-24": {
        "message": "Invalid data type {type} for ValueDomain {name}",
        "description": "Raised when a Value Domain declares a data type the engine does not know.",
    },
    "0-1-1-25": {
        "message": "Invalid SQL query in external routine '{name}': {error}",
        "description": "Raised when the query of an External Routine is not valid SQL.",
    },
    "0-1-1-26": {
        "message": "Value {value} is not a {type}.",
        "description": "Raised when a value does not belong to the data type it is checked "
        "against.",
    },
    "0-1-1-27": {
        "message": "Value {value} has decimals, cannot cast to integer",
        "description": "Raised when a value with decimals is read as an Integer.",
    },
    "0-1-1-28": {
        "message": "Invalid or incomplete time component in {value}",
        "description": "Raised when the time part of a date value is missing, truncated or out of "
        "range.",
    },
    "0-1-1-29": {
        "message": "Start date is greater than end date in Time {value}.",
        "description": "Raised when a Time value starts after it ends.",
    },
    "0-1-1-30": {
        "message": "Time {value} is not in the correct format. Use YYYY-MM-DD/YYYY-MM-DD or "
        "YYYY or YYYY-MM.",
        "description": "Raised when a Time value has none of the accepted formats.",
    },
    "0-1-1-31": {
        "message": "Time period '{value}' is not in a valid format. Accepted formats: {formats}.",
        "description": "Raised when a Time_Period value has none of the accepted formats.",
    },
    "0-1-1-32": {
        "message": "Value {value} is not a Boolean",
        "description": "Raised when a value read as a Boolean is not one.",
    },
    "0-1-1-33": {
        "message": "Value {value} is out of range for Integer (int64)",
        "description": "Raised when a value read as an Integer does not fit in 64 bits.",
    },
    "0-1-1-34": {
        "message": "Duration values are not correct in column {comp_name}",
        "description": "Raised when a column read as Duration holds a value that is not a "
        "duration.",
    },
    "0-1-1-35": {
        "message": "Impossible to cast {value} from type {type_1} to {type_2}.",
        "description": "Raised when a value given as Duration is not a duration code, or a "
        "value given as Time_Period is no period of its format, such as 2020M13.",
    },
    "0-1-1-36": {
        "message": "Value {value} is not one of the values of Value Domain {value_domain}.",
        "description": "Raised when a component defined on a Value Domain is given a value "
        "outside it.",
    },
    "0-1-1-37": {
        "message": "Value {value} of the setlist of Value Domain {name} is not a valid {type}.",
        "description": "Raised when a value of the setlist of a Value Domain is not a value of "
        "its type, such as a Date that does not exist.",
    },
    "0-1-1-38": {
        "message": "Value Domain {name} is defined more than once.",
        "description": "Raised when two of the Value Domains given have the same name.",
    },
    "0-1-1-39": {
        "message": "Value Domain {name} has the name of a basic scalar type.",
        "description": "Raised when a Value Domain is named as a basic scalar type of VTL "
        "(string, integer, number, boolean, date, time, time_period, duration, scalar), "
        "which a script cannot refer to as a Value Domain.",
    },
    "0-1-1-40": {
        "message": "File {file} is not valid JSON: {error}.",
        "description": "Raised when a JSON file given as data structures, value domains or "
        "external routines cannot be read as JSON.",
    },
    "0-1-1-41": {
        "message": "External Routine {name} is defined more than once.",
        "description": "Raised when two of the External Routines given have the same name.",
    },
    "0-1-2-3": {
        "message": "{element_type} '{element}' is/are duplicated.",
        "description": "Occurs when an element (e.g., Identifier or component) "
        "appears more than once.",
    },
    "0-1-2-5": {
        "message": "File {file} must be encoded in UTF-8.",
        "description": "Raised when a file is not valid UTF-8. A UTF-8 BOM is read "
        "transparently, but any other encoding is refused instead of read with the "
        "characters it holds replaced.",
    },
    "0-1-2-6": {
        "message": "Not found scalar {name} in datastructures",
        "description": "Occurs when a scalar value expected in the data structures is missing.",
    },
    "0-1-2-7": {
        "message": "Invalid value '{value}' for type {type_} {op_type} {name}.",
        "description": "Occurs when a value does not match the expected type or operation "
        "constraints.",
    },
    "0-1-2-8": {
        "message": "Cannot pass as inputs Datasets/Scalars defined as outputs of transformations "
        "in the script, please check: {names}",
        "description": "Raised when an output of a transformation is incorrectly used as an input.",
    },
    "0-1-2-9": {
        "message": "Not found dataset {name} in datastructures.",
        "description": "Raised when datapoints are given for a Dataset that the data structures "
        "do not define.",
    },
    # Run SDMX errors
    "0-1-3-1": {
        "message": "Expected exactly one input Dataset in the whole script, "
        "found: {number_datasets}",
        "description": "Raised when the script expects exactly one input Dataset but finds "
        "more than one.",
    },
    "0-1-3-2": {
        "message": "SDMX Dataset {schema} requires to have a Schema object defined as structure",
        "description": "Occurs when an SDMX Dataset is missing its required schema definition.",
    },
    "0-1-3-3": {
        "message": "If no mappings are provided, only one Dataset is allowed.",
        "description": "Raised when multiple Datasets are provided without mappings, "
        "but only one is allowed.",
    },
    "0-1-3-4": {
        "message": "Dataset {short_urn} not found in mapping dictionary.",
        "description": "Occurs when the Datasets short URN is does not exists in the "
        "mapping dictionary.",
    },
    "0-1-3-5": {
        "message": "Dataset {dataset_name} not found in the input Datasets.",
        "description": "Raised when a Dataset expected as input is missing from the "
        "provided Datasets.",
    },
    "0-1-3-6": {
        "message": "Input name {missing} not found in the input Datasets.",
        "description": "Occurs when a named input Dataset cannot be found among "
        "the available inputs.",
    },
    "0-1-3-7": {
        "message": "Invalid input Datasets type: {type_}. Expected a sequence of PandasDataset.",
        "description": "Raised when the type of input Datasets is incorrect; "
        "a sequence of PandasDataset is expected.",
    },
    # JSON Schema errors
    "0-2-1-1": {
        "message": "The JSON of {element} does not follow the required JSON Schema: {error}",
        "description": "Occurs when a JSON input does not comply with the expected schema.",
    },
    "0-2-1-2": {
        "message": "Dataset {dataset} is not valid according to JSON schema",
        "description": "Raised when the Dataset does not conform to the expected JSON schema.",
    },
    # DataLoad errors
    "0-3-1-1": {
        "message": "{file} file not found. Please verify that the file exists and the provided "
        "path is correct.",
        "description": "Occurs when the specified file cannot be located at the given path.",
    },
    "0-3-1-2": {
        "message": "Output folder {folder} not found or invalid. Must be a valid Path or "
        "S3 directory.",
        "description": "Raised when the output folder path is missing or not valid "
        "for saving results.",
    },
    "0-3-1-3": {
        "message": "On Dataset {name} loading:  An Identifier cannot have null values, "
        "found null values on {null_identifier}.",
        "description": "Occurs when a Dataset Identifier contains null values, which "
        "is not allowed.",
    },
    "0-3-1-4": {
        "message": "On Dataset {name} loading: Datasets without Identifiers "
        "must have 0 or 1 datapoints.",
        "description": "Raised when a Dataset without Identifiers has more than one datapoint.",
    },
    "0-3-1-5": {
        "message": "On Dataset {name} loading: Component {comp_name} is missing in Datapoints.",
        "description": "Occurs when a required component is missing from the Dataset datapoints.",
    },
    "0-3-1-6": {
        "message": "On Dataset {name} loading: not possible to cast column {column} to {type}. "
        'Error found: "{error}"',
        "description": "Raised when a Dataset column cannot be cast to the expected data type.",
    },
    "0-3-1-7": {
        "message": "On Dataset {name} loading: Duplicated Identifiers are not allowed, "
        "found on row {row_index}",
        "description": "Occurs when a Dataset contains duplicated Identifiers, "
        "which is not allowed.",
    },
    "0-3-1-8": {
        "message": "Failed to load SDMX file '{file}': {error}",
        "description": "Raised when an SDMX file cannot be parsed by pysdmx.",
    },
    "0-3-1-9": {
        "message": "No datasets found in SDMX file '{file}'",
        "description": "Raised when an SDMX file contains no datasets.",
    },
    "0-3-1-10": {
        "message": "SDMX file '{file}' requires external structure file: {error}. "
        "Use run_sdmx() with a structure file for this format.",
        "description": "Raised when an SDMX file lacks embedded structure and needs an external "
        "structure file. Use run_sdmx() instead of run() for these files.",
    },
    "0-3-1-11": {
        "message": "Failed to load SDMX structure file '{file}': {error}",
        "description": "Raised when an SDMX structure file cannot be parsed by pysdmx.",
    },
    "0-3-1-12": {
        "message": "No data structures found in SDMX structure file '{file}'",
        "description": "Raised when an SDMX structure file contains no DataStructureDefinitions.",
    },
    "0-3-1-13": {
        "message": "Failed to fetch SDMX data from URL '{url}': {error}",
        "description": "Raised when fetching SDMX data from an HTTP/HTTPS URL fails.",
    },
    "0-3-1-14": {
        "message": "Failed to fetch SDMX structure from URL '{url}': {error}",
        "description": "Raised when fetching SDMX structure from an HTTP/HTTPS URL fails.",
    },
    "0-3-1-15": {
        "message": "On Dataset {name} loading: Found columns not defined "
        "in the DataStructure: {extra_columns}.",
        "description": "Raised when the input data contains columns that are not "
        "defined in the DataStructure.",
    },
    "0-3-1-16": {
        "message": "On Dataset {name} loading: the Parquet file is corrupted or invalid. "
        'Error found: "{error}"',
        "description": "Raised when DuckDB cannot read a Parquet file because it is "
        "corrupted, truncated, or not a valid Parquet file (e.g. missing magic bytes).",
    },
    "0-3-1-17": {
        "message": "On Dataset {name} loading: Component {comp_name} is not nullable, "
        "found null values on it.",
        "description": "Raised when a component declared as not nullable in the DataStructure "
        "carries a null value in the datapoints. An Identifier reports 0-3-1-3 instead.",
    },
    "0-3-1-18": {
        "message": "On Dataset {name} loading: line {line} of the file does not split into the "
        "fields of its header.",
        "description": "Raised when a row of a CSV file has more fields than its header names, "
        "or a quote that leaves it unterminated.",
    },
    "0-3-1-19": {
        "message": "Could not write {file}: {error}",
        "description": "Raised when the DuckDB engine cannot write a result file to the output "
        "folder, such as an S3 URI without credentials, or without network access to install "
        "the httpfs extension.",
    },
    "0-3-1-20": {
        "message": "Could not read {file}: {error}",
        "description": "Raised when the DuckDB engine cannot read a datapoints file given as an "
        "S3 URI, such as one that does not exist, one without credentials, or without network "
        "access to install the httpfs extension.",
    },
    # Input validation errors for URL datapoints
    "0-1-3-8": {
        "message": "data_structures must be a file path or URL "
        "when datapoints contains HTTP/HTTPS URLs.",
        "description": "Raised when URL datapoints are provided but data_structures is not a "
        "file path or URL for fetching the SDMX structure definition.",
    },
    # Env var errors
    "0-4-1-1": {
        "message": "Invalid value for {env_var}: {value}. "
        "Expected an integer between {min_value} and {max_value}, "
        "or {disable_value} to disable.",
        "description": "Raised when the provided time period output format "
        "is not one of the supported representations.",
    },
    "0-5-1-1": {
        "message": "Syntax error.",
        "description": "Raised when the script has a construct the grammar accepts but the engine "
        "cannot read.",
    },
    "0-5-1-2": {
        "message": "No rules found for the ruleset {ruleset_name}",
        "description": "Raised when a hierarchical ruleset defines no rule.",
    },
    "0-5-1-3": {
        "message": "{op} requires an offset parameter.",
        "description": "Raised when lag or lead is called without its offset.",
    },
    "0-5-1-5": {
        "message": "Error code must be a string: {definition}.",
        "description": "Raised when the errorcode of a rule is not a string.",
    },
    "0-5-1-6": {
        "message": "Cannot have 2 preceding clauses with unbounded in analytic clause {window}.",
        "description": "Raised when both bounds of an analytic window are unbounded preceding.",
    },
    "0-5-1-7": {
        "message": "Cannot have 2 following clauses with unbounded in analytic clause {window}.",
        "description": "Raised when both bounds of an analytic window are unbounded following.",
    },
    "0-5-1-9": {
        "message": "Dataset Priority input mode on HR is not implemented",
        "description": "Raised when a hierarchy operator uses the dataset_priority input mode, "
        "which the engine does not support.",
    },
    "0-5-1-10": {
        "message": "Invalid parameter type definition {definition}.",
        "description": "Raised when a user defined operator declares a parameter type that is "
        "not a scalar type.",
    },
    "0-5-1-11": {
        "message": "Unknown AST class {name} in the JSON AST.",
        "description": "Raised when a JSON AST names a class that the AST does not define.",
    },
    "0-5-1-12": {
        "message": "Invalid fields for the AST class {name} in the JSON AST: {error}",
        "description": "Raised when a JSON AST gives an AST class fields that it does not take.",
    },
    # ------------Operators-------------
    # General Semantic errors
    "1-1-1-1": {
        "message": "Invalid implicit cast from {type_1} to {type_2}.",
        "description": "Raised when an implicit type conversion from {type_1} to {type_2} "
        "is not allowed.",
    },
    "1-1-1-2": {
        "message": "Invalid implicit cast from {type_1} and {type_2} to {type_check}.",
        "description": "Occurs when the combination of types {type_1} and {type_2} "
        "cannot be implicitly cast to {type_check}.",
    },
    "1-1-1-3": {
        "message": "At op {op}: {entity} {name} cannot be promoted to {target_type}.",
        "description": "Raised when a Dataset or Scalar cannot be promoted to "
        "the required target type in the operation {op}.",
    },
    "1-1-1-4": {
        "message": "At op {op}: Operation not allowed for multimeasure Datasets.",
        "description": "Occurs when an operation is attempted on a Dataset with multiple Measures, "
        "which is not permitted.",
    },
    "1-1-1-5": {
        "message": "At op {op}: Invalid type {type}.",
        "description": "Raised when an operand or component has an invalid type for "
        "the operation {op}.",
    },
    "1-1-1-8": {
        "message": "At op {op}: Invalid Dataset {name}, no Measures defined.",
        "description": "Occurs when a Dataset is expected to have Measures but none are defined.",
    },
    "1-1-1-9": {
        "message": "At op {op}: Invalid Dataset {name}, all Measures must have "
        "the same type: {type}.",
        "description": "Raised when Measures in a Dataset have different types each other.",
    },
    "1-1-1-10": {
        "message": "Component {comp_name} not found in Dataset {dataset_name}.",
        "description": "Occurs when a referenced component is missing from the Dataset.",
    },
    "1-1-1-11": {
        "message": "At op {op}: Sub comparison is not allowed between components. "
        "Please check sub comparison in Dataset {dataset_name} is between a Component and a "
        "Scalar/Constant.",
        "description": "Occurs when a sub operation attempts to compare components.",
    },
    "1-1-1-13": {
        "message": "At op {op}: Component {comp_name} role must be '{role_1}', found '{role_2}'.",
        "description": "Raised when a Dataset component has an unexpected role for the operation.",
    },
    "1-1-1-15": {
        "message": "At op {op}: Datasets {name_1} and {name_2} does not contain the same "
        "number of {type}.",
        "description": "Occurs when two Datasets expected to have the same number of a "
        "specific type of components do not match.",
    },
    "1-1-1-16": {
        "message": "Identifier {comp_name} cannot be calculated from an expression that is "
        "declared nullable.",
        "description": "Raised when an Identifier is calculated from an expression whose "
        "structure allows null values, such as a nullable Component or the null literal. "
        "Use nvl, or a Component declared not nullable.",
    },
    "1-1-1-20": {
        "message": "At op {op}: Only applies to Datasets, instead of this a Scalar was provided.",
        "description": "Occurs when a Scalar is provided to an operation "
        "that only supports Datasets.",
    },
    "1-1-1-21": {
        "message": "At op eval: Query contains forbidden command: {command}.",
        "description": "Raised when an eval query contains a forbidden SQL command "
        "such as INSTALL or LOAD.",
    },
    "1-1-1-22": {
        "message": "At op eval: Query contains forbidden URL in FROM clause.",
        "description": "Raised when an eval query attempts to access an external URL "
        "in the FROM clause.",
    },
    "1-1-1-23": {
        "message": "At op {op}: Error running the External Routine query on the structures "
        "of its operands: {error}.",
        "description": "Raised when the query of an External Routine cannot run on the "
        "structures of the Data Sets it reads.",
    },
    "1-1-1-24": {
        "message": "At op {op}: External Routine dataset {ds_name} is not present in Eval "
        "operands.",
        "description": "Raised when the query of an External Routine reads a Dataset the eval "
        "does not pass to it.",
    },
    # Aggregate errors
    "1-1-2-2": {
        "message": "At op {op}: Only Identifiers are allowed for grouping, "
        "found {id_name} - {id_type}.",
        "description": "Raised when a non-Identifier component is used in a grouping operation.",
    },
    "1-1-2-3": {
        "message": "Having component output type must be boolean, found {type}.",
        "description": "Occurs when the output of a component in a HAVING clause "
        "is not boolean as required.",
    },
    "1-1-2-4": {
        "message": "Having condition must invoke aggregate operators.",
        "description": "Raised when the condition of a HAVING clause is a constant or "
        "does not invoke any aggregate operator, so it is not evaluated for each group.",
    },
    # Analytic errors
    "1-1-3-1": {
        "message": "At op {op}: An analytic operator cannot be used in a having clause, "
        "which must invoke aggregate operators.",
        "description": "Raised when an analytic operator is invoked inside a having "
        "clause, as an analytic invocation cannot be nested in an aggregate one.",
    },
    "1-1-3-2": {
        "message": "At op {op}: Only Identifiers are allowed for partitioning, "
        "found {id_name} - {id_type}.",
        "description": "Raised when a non-Identifier component is used as a "
        "partitioning key in an analytic operation.",
    },
    "1-1-3-3": {
        "message": "At op {op}: A range window with a limit other than unbounded or current "
        "data point needs one order by Component, found {number}.",
        "description": "Raised when a range window measures its limits on no order by "
        "Component or on more than one, as its limits are distances between the values of "
        "one Component.",
    },
    "1-1-3-4": {
        "message": "Invalid analytic window {window}: the window starts after it ends.",
        "description": "Raised when an analytic window starts after it ends: a following "
        "start before a preceding or current data point end, or a current data point start "
        "before a preceding end.",
    },
    "1-1-3-5": {
        "message": "Invalid limit {limit} of an analytic window: a limit cannot be negative.",
        "description": "Raised when a limit of an analytic window is a negative number, which "
        "is neither a number of data points nor a distance.",
    },
    "2-1-1-1": {
        "message": "At op {op}: DuckDB runtime error during query execution: {error}.",
        "description": "Raised when DuckDB encounters an unexpected runtime error "
        "during query execution.",
    },
    "2-1-1-16": {
        "message": "Found null values in a structure that is not nullable.",
        "description": "Raised when a component that is not nullable holds null values, "
        "which the data shows and the structure alone cannot.",
    },
    "2-1-1-17": {
        "message": "At op {op}: Error merging datasets on Binary Operator: {error}.",
        "description": "Raised when the data points of two Datasets cannot be merged while "
        "computing a binary operation.",
    },  # RunTimeError.
    "2-1-1-18": {
        "message": "At op {op}: From and To must have the same length.",
        "description": "Raised when the bounds of a between hold a different number of values "
        "than its operand.",
    },  # RunTimeError.
    "2-1-3-1": {
        "message": "At op {op}: Division by zero or a value beyond the range of a Number "
        "produced infinite values.",
        "description": "Raised when a division by zero, or a result too large for a Number "
        "(as power or exp can give), produces infinite floating-point values.",
    },
    # Cast errors
    "1-1-5-1": {
        "message": "Type {type_1}, cannot be cast to {type_2}.",
        "description": "Occurs when an explicit or implicit cast between incompatible types "
        "is attempted.",
    },
    "1-1-5-3": {
        "message": "Impossible to cast from type {type_1} to {type_2}, without providing a mask.",
        "description": "Raised when a cast requires a mask to resolve ambiguities, "
        "but none is provided.",
    },
    "1-1-5-4": {
        "message": "Invalid mask to cast from type {type_1} to {type_2}.",
        "description": "Occurs when the mask provided for casting is invalid or incompatible "
        "with the types.",
    },
    "1-1-5-5": {
        "message": "A mask can't be provided to cast from type {type_1} to {type_2}. "
        "Mask provided: {mask_value}.",
        "description": "Raised when a mask is provided in a context where it should not be used "
        "for the cast.",
    },
    "1-1-5-6": {
        "message": "Impossible to cast {value} from type {type_1} to {type_2}.",
        "description": "Raised when a literal written in the script cannot be cast to the "
        "target type.",
    },
    "1-1-5-7": {
        "message": "At op {op}: {op} mask must be a string",
        "description": "Raised when the mask of a cast is not a string.",
    },
    "2-1-5-1": {
        "message": "Impossible to cast {value} from type {type_1} to {type_2}.",
        "description": "Occurs when a value cannot be converted between the specified types.",
    },
    "2-1-5-2": {
        "message": "Value {value} has decimals, cannot cast to integer",
        "description": "Raised when attempting to cast a decimal value to an integer, "
        "which is not allowed.",
    },
    "2-1-5-3": {
        "message": "Impossible to cast {value} from type {type_1} to {type_2} using mask {mask}.",
        "description": "Occurs when a value cannot be converted between the specified types.",
    },
    "2-1-5-4": {
        "message": "At op {op}: Cannot cast {value} of {type} to Value Domain {value_domain}.",
        "description": "Raised when the values of a basic type are converted into a Value "
        "Domain of that type (downcast), as cast does, and one of them is not a value of the "
        "Value Domain.",
    },
    # Clause errors
    "1-1-6-2": {
        "message": "At op {op}: The Identifier {name} in Dataset {dataset} could not be included "
        "in the {op} op.",
        "description": "Raised when an Identifier cannot be included in the specified operation.",
    },
    "1-1-6-4": {
        "message": "At op {op}: Alias symbol cannot have the name of a "
        "component symbol: {symbol_name} - {comp_name}.",
        "description": "Occurs when an alias uses a name that conflicts with an "
        "existing component symbol.",
    },
    "1-1-6-5": {
        "message": "At op {op}: Scalar values are not allowed at sub operator, found {name}.",
        "description": "Raised when a Scalar is used where only Dataset components are allowed.",
    },
    "1-1-6-6": {
        "message": "Membership is not allowed inside a clause, found {dataset_name}#{comp_name}.",
        "description": "Occurs when a membership operation is attempted inside a clause, "
        "which is invalid.",
    },
    "1-1-6-7": {
        "message": "Cannot use component {comp_name} as it was generated in another "
        "calc expression.",
        "description": "Raised when trying to reuse a component generated in a "
        "different calculation expression.",
    },
    "1-1-6-8": {
        "message": "Cannot use component {comp_name} for rename, it is already in the "
        "Dataset {dataset_name}.",
        "description": "Occurs when attempting to rename a component that already "
        "exists in the Dataset.",
    },
    "1-1-6-9": {
        "message": "At op {op}: The following components are repeated: {from_components}.",
        "description": "Raised when duplicate components are detected in the operation.",
    },
    "1-1-6-10": {
        "message": "At op {op}: Component {operand} in Dataset {dataset_name} is not an Identifier",
        "description": "Occurs when a component expected to be an Identifier is not.",
    },
    "1-1-6-11": {
        "message": "Ambiguity for this variable {comp_name}, exists as a Scalar and component.",
        "description": "Raised when a variable name exists both as a Scalar and component, "
        "creating ambiguity.",
    },
    "1-1-6-12": {
        "message": "At op {op}: Not allowed to drop the last element.",
        "description": "Occurs when attempting to remove the last element, which is not permitted.",
    },
    "1-1-6-13": {
        "message": "At op {op}: Not allowed to overwrite an Identifier: {comp_name}",
        "description": "Raised when an operation attempts to overwrite an existing Identifier.",
    },
    "1-1-6-14": {
        "message": "At op {op}: The component {name} in Dataset {dataset} could not be "
        "included in the {op} op.",
        "description": "Raised when a component cannot be included in the specified operation "
        "because its name collides with a component already present in the result.",
    },
    "1-1-6-15": {
        "message": "At op {op}: {op} clause requires at least one operand.",
        "description": "Raised when a keep clause names no Component.",
    },
    "1-1-6-16": {
        "message": "At op {op}: {op} clause requires at most one dataset operand.",
        "description": "Raised when a keep clause outside a join receives more than one Dataset.",
    },
    "1-1-6-17": {
        "message": "At op {op}: {op} clause requires two operands.",
        "description": "Raised when a pivot or unpivot clause does not name its identifier and "
        "its measure.",
    },
    "1-1-6-18": {
        "message": "At op {op}: The Identifier {name} is not defined on a value domain, whose "
        "values give the Measures of the result.",
        "description": "Raised when a pivot clause pivots an Identifier that is not defined on "
        "a value domain: the Measures it creates are named after the values of the value "
        "domain.",
    },
    "1-1-6-19": {
        "message": "At op {op}: Invalid Component name {name}, a Component name cannot contain "
        "{characters}.",
        "description": "Raised when a script names a new Component (rename, calc, aggr, unpivot, "
        "the Measures of pivot, the result of eval) with a name that contains a character "
        "that the names of the Components of the input structures cannot contain: a quote, a "
        "double quote, #, NUL or a carriage return. # only separates the alias of a join "
        "operand from the name of its Component.",
    },
    # Comparison errors
    "1-1-7-1": {
        "message": "At op {op}: Value in {left_name} of type {left_type} is not comparable "
        "to value {right_name} of type {right_type}.",
        "description": "Occurs when attempting to compare values of incompatible types.",
    },
    # Conditional errors
    "1-1-9-1": {
        "message": "At op {op}: The evaluation condition must result in a Boolean expression, "
        "found '{type}'.",
        "description": "Raised when the condition in a conditional operation does not evaluate "
        "to Boolean.",
    },
    "1-1-9-2": {
        "message": "At op {op}: The applicable operand cannot be a {right_type} when the "
        "operand is a {left_type}.",
        "description": "Raised when the applicable operand of nvl is at a level that cannot "
        "be combined with the level of the first operand.",
    },
    "1-1-9-3": {
        "message": "At op {op}: Then clause {then_name} and else clause {else_name}, "
        "both must be Scalars.",
        "description": "Occurs when then/else clauses are not both Scalars, which it is required.",
    },
    "1-1-9-4": {
        "message": "At op {op}: The condition Dataset {name} must contain an unique Measure.",
        "description": "Raised when the condition Dataset has multiple Measures "
        "instead of a single one.",
    },
    "1-1-9-5": {
        "message": "At op {op}: The condition Dataset Measure must be a Boolean, found '{type}'.",
        "description": "Occurs when the Measure in the condition Dataset is not Boolean.",
    },
    "1-1-9-6": {
        "message": "At op {op}: Then-else Datasets have different number of Identifiers compared "
        "with condition Dataset.",
        "description": "Raised when the then-else Datasets do not match the Identifier "
        "count of the condition Dataset.",
    },
    "1-1-9-9": {
        "message": "At op {op}: {clause} component {clause_name} role must be {role_1}, "
        "found {role_2}.",
        "description": "Occurs when a component in a clause has an incorrect role type.",
    },
    "1-1-9-10": {
        "message": "At op {op}: The Identifiers of {clause} ({ids}) are not the Identifiers of "
        "the condition ({condition_ids}).",
        "description": "Raised when a Data Set operand or condition of if-then-else or case does "
        "not have the Identifiers of the condition, with the same names and basic types.",
    },
    "1-1-9-11": {
        "message": "At op {op}: Condition component {name} must be Boolean, found {type}.",
        "description": "Occurs when a condition component is not Boolean.",
    },
    "1-1-9-12": {
        "message": "At op {op}: then clause {then_symbol} and else clause {else_symbol}, "
        "both must be Datasets or at least one of them a Scalar.",
        "description": "Raised when then/else clauses do not meet required "
        "type rules (Dataset/Scalar).",
    },
    "1-1-9-13": {
        "message": "At op {op}: then {then} and else {else_clause} Datasets must contain "
        "the same number of components.",
        "description": "Occurs when then and else Datasets have differing numbers of components.",
    },
    "1-1-9-14": {
        "message": "At op {op}: Condition operators must have the same operator type.",
        "description": "Raised when condition operators differ in type, which is invalid.",
    },
    "1-1-9-15": {
        "message": "At op {op}: Condition {name} it's not a boolean.",
        "description": "Occurs when a condition variable is not Boolean.",
    },
    "1-1-9-16": {
        "message": "At op {op}: All then and else operands must be Scalars.",
        "description": "Raised when then/else operands are not all Scalars.",
    },
    "1-1-9-17": {
        "message": "At op {op}: Condition {name} must be boolean type.",
        "description": "Occurs when the condition variable is not of Boolean type.",
    },
    "1-1-9-18": {
        "message": "At op {op}: Condition Dataset {name} Measure must be Boolean.",
        "description": "Raised when the Measure in a condition Dataset is not Boolean.",
    },
    "1-1-9-19": {
        "message": "At op {op}: At least a then or else operand must be Dataset.",
        "description": "Occurs when neither then nor else operands are Datasets.",
    },
    "1-1-9-20": {
        "message": "At op {op}: All Dataset operands must have the same components.",
        "description": "Raised when Dataset operands have mismatched components.",
    },
    # Data Validation errors
    "1-1-10-1": {
        "message": "At op {op}: The {op_type} operand must have exactly one Measure "
        "of type {me_type}",
        "description": "Raised when an operand does not have exactly one Measure "
        "of the required type.",
    },
    "1-1-10-2": {
        "message": "At op {op}: Number of variable has to be equal between the call and signature.",
        "description": "Occurs when the number of variables in the call does not match the "
        "function signature.",
    },
    "1-1-10-3": {
        "message": "At op {op}: Name in the call {found} has to be equal to variable rule "
        "in signature {expected}.",
        "description": "Raised when a variable name in the call differs "
        "from the expected signature.",
    },
    "1-1-10-4": {
        "message": "At op {op}: When a hierarchical ruleset is defined for value domain, "
        "it is necessary to specify the component with the rule clause on call.",
        "description": "Occurs when a hierarchical ruleset defined for value domain,"
        "requires a component but it is missing in the call.",
    },
    "1-1-10-5": {
        "message": "No rules to analyze on Hierarchy Roll-up as rules have no = operator.",
        "description": "Raised when there are no applicable rules in a Hierarchy Roll-up "
        "due to missing '=' operators.",
    },
    "1-1-10-6": {
        "message": "At op {op}: Name in the call {found} has to be equal to variable condition "
        "in signature {expected} .",
        "description": "Occurs when a variable name in the call does not match the "
        "expected condition in the signature.",
    },
    "1-1-10-7": {
        "message": "Not found component {comp_name} on signature.",
        "description": "Raised when a component referenced in the call is not found in the "
        "signature.",
    },
    "1-1-10-8": {
        "message": "At op {op}: Measures involved have to be numerical, other types found {found}.",
        "description": "Occurs when operands involve non-numerical Measures "
        "where numerical are required.",
    },
    "1-1-10-10": {
        "message": "Code item {code_item} is defined by more than one rule of the Hierarchy "
        "Roll-up {ruleset} and at least one of them has no condition.",
        "description": "Raised when several '=' rules define the same code item in a hierarchy "
        "operation and one of them has no when condition, so their results always overlap.",
    },
    "1-1-10-12": {
        "message": "At op {op}: Component {comp_name} of type {type} is not defined on the Value "
        "Domain {value_domain} of the ruleset {ruleset}, nor of its basic type {basic_type}.",
        "description": "Raised when a ruleset defined on value domains is called with a "
        "component that is neither defined on the value domain it is bound to nor of its basic "
        "type, plain or on another value domain, such as an Integer component bound to a Number "
        "value domain or a component on a value domain of Strings bound to a Number one.",
    },
    "1-1-10-14": {
        "message": "At op {op}: The ruleset {ruleset} is defined on value domains, so the call "
        "must list the components bound to them.",
        "description": "Raised when check_datapoint calls a ruleset defined on value domains "
        "without the components clause.",
    },
    "1-1-10-15": {
        "message": "At op {op}: The ruleset {ruleset} is defined on {expected} value domains, "
        "but the call lists {found} components.",
        "description": "Raised when check_datapoint calls a ruleset defined on value domains "
        "with another number of components than the value domains of its signature.",
    },
    "1-1-10-16": {
        "message": "At op {op}: The condition of the ruleset {ruleset} is defined on {expected} "
        "value domains, but the call lists {found} condition components.",
        "description": "Raised when check_hierarchy or hierarchy calls a ruleset defined on value "
        "domains with another number of condition components than the value domains of its "
        "condition.",
    },
    "1-1-10-13": {
        "message": "The {element} {value} of {where} is not one of the values of the Value "
        "Domain {value_domain}.",
        "description": "Raised when an error code or an error level is not a value of "
        "errorcode_vd or errorlevel_vd, given as value domains, also when it is a literal of "
        "another type, which is not converted, when a constant of a viral propagation rule "
        "on a value domain is not one of its values, or when a code item of a hierarchical "
        "ruleset on a value domain is not one of its values.",
    },
    "1-1-10-11": {
        "message": "At op {op}: The validation and imbalance operands must have the same "
        "identifiers.",
        "description": "Raised when the imbalance of a check does not have the Identifiers of its "
        "validation.",
    },
    "2-1-10-1": {
        "message": "More than one rule of the Hierarchy Roll-up {ruleset} computes code item "
        "{code_item} for the same data point, with different values.",
        "description": "Raised when the conditions of several rules that define the same code "
        "item hold on the same data point of a hierarchy operation and the rules compute "
        "different values for it, in the measure or in a viral attribute. Rules that compute "
        "the same values, Numbers within the COMPARISON_ABSOLUTE_THRESHOLD tolerance, give the "
        "data point once.",
    },  # RunTimeError.
    # General Operators
    "1-1-12-1": {
        "message": "At op {op}: Create a null Measure without a Scalar type is not allowed. "
        "Please use Cast operator.",
        "description": "Raised when attempting to create a null Measure without specifying a "
        "Scalar type; a Cast operator must be used.",
    },
    # Join Operators
    "1-1-13-1": {
        "message": "At op {op}: Duplicated name {duplicates} among the join operands.",
        "description": "Raised when two operands of a join have the same name inside it: the "
        "same alias, or an alias equal to the Data Set name of an operand without one.",
    },
    "1-1-13-2": {
        "message": "At op {op}: the operand {operand} needs an alias. Aliases are mandatory for "
        "the result of a sub-expression and for a Data Set that appears more than once in the "
        "join.",
        "description": "Raised when a join operand that is the result of a sub-expression, or a "
        "Data Set that appears more than once in the join, has no alias.",
    },
    "1-1-13-3": {
        "message": "At op {op}: Join conflict with duplicated names for "
        "column {name} from original Datasets.",
        "description": "Raised when a Join operation encounters column "
        "name conflicts across input Datasets.",
    },
    "1-1-13-5": {
        "message": "At op {op}: Invalid subcase B1, All the Datasets must share as "
        "Identifiers the using ones.",
        "description": "Raised when not all Datasets in subcase B1 share the declared 'using' "
        "Identifiers.",
    },
    "1-1-13-6": {
        "message": "At op {op}: Invalid subcase B2, All the declared using components "
        "'{using_components}' must be present as components in the reference Dataset"
        " '{reference}'.",
        "description": "Occurs when components declared in 'using' are missing from the "
        "reference Dataset in subcase B2.",
    },
    "1-1-13-7": {
        "message": "At op {op}: Invalid subcase B2, the using component '{using_component}' "
        "must be an Identifier of the Dataset '{dataset}', as of every operand except the "
        "left-most one.",
        "description": "Raised when a using component of an inner_join or a left_join is not "
        "an Identifier of an operand other than the left-most one, which alone may have it as "
        "a Measure or an Attribute.",
    },
    "1-1-13-8": {
        "message": "At op {op}: No available using clause.",
        "description": "Occurs when a join operation requires a 'using' clause but none "
        "is provided.",
    },
    "1-1-13-22": {
        "message": "At op apply: {operand} does not name a joined Data Set that shares its "
        "Measures with another operand of the join.",
        "description": "Raised when a side of the apply expression of a join, such as a constant "
        "or the only operand of the join, names no Measures shared between the joined Data Sets.",
    },
    "1-1-13-23": {
        "message": "At op apply: {expression} is not supported, the apply expression must be a "
        "binary operation between operands of the join, such as d1 + d2.",
        "description": "Raised when the apply expression of a join is not a binary operation, "
        "such as a function call or an if-then-else.",
    },
    "1-1-13-24": {
        "message": "At op {op}: Identifier {name} of {dataset} is not in the using clause and "
        "has no nvl rule.",
        "description": "Raised when an identifier of a left_join or full_join operand is neither "
        "a join key of the using clause nor given a value by a nvl rule.",
    },
    "1-1-13-25": {
        "message": "At op {op}: The nvl rule of {name} gives a constant of type {type_1} to a "
        "component of type {type_2}.",
        "description": "Raised when the constant of a nvl rule of a join does not have the type "
        "of the component it gives a value to.",
    },
    "1-1-13-26": {
        "message": "At op {op}: The operands cannot be ordered so that each one has an "
        "identifier in common with one before it, as {dataset} has none in common with the "
        "others.",
        "description": "Raised when the operands of an inner_join without using cannot be "
        "ordered so that each one shares an identifier with an operand before it.",
    },
    "1-1-13-27": {
        "message": "At op {op}: The nvl rule of {name} gives null to an Identifier, which "
        "cannot be null.",
        "description": "Raised when a nvl rule of a join gives the null constant to an Identifier.",
    },
    "1-1-13-28": {
        "message": "At op {op}: Invalid name {name} of a join operand, the alias of a join "
        "operand, or else its Data Set name, cannot be empty or contain {characters}.",
        "description": "Raised when the alias of a join operand, or the name of a Data Set "
        "joined without an alias, is empty or contains a character that a Component name "
        "cannot contain: the join names the Components of its operands alias#comp.",
    },
    "1-1-13-9": {
        "message": "Ambiguity for this variable {comp_name} inside a Join clause.",
        "description": "Raised when a component name is ambiguous in a Join operation.",
    },
    "1-1-13-10": {
        "message": "The join operator does not perform Scalar/component operations.",
        "description": "Occurs when attempting Scalar or component operations directly with "
        "a Join operator.",
    },
    "1-1-13-11": {
        "message": "At op {op}: Invalid subcase A, {dataset_reference} should be a superset but "
        "{component} not found.",
        "description": "Raised when a subcase A join expects a superset but a required component "
        "is missing.",
    },
    "1-1-13-12": {
        "message": "At op {op}: Invalid subcase A. There are different Identifiers for the "
        "provided Datasets",
        "description": "Occurs when Datasets involved in subcase A have differing Identifiers.",
    },
    "1-1-13-13": {
        "message": "At op {op}: Invalid subcase A. There are not same number of Identifiers "
        "for the provided Datasets",
        "description": "Raised when Datasets in subcase A do not have the same number of "
        "Identifiers.",
    },
    "1-1-13-14": {
        "message": "Cannot perform a join over a Dataset Without Identifiers: {name}.",
        "description": "Occurs when attempting to join a Dataset that lacks Identifiers.",
    },
    "1-1-13-15": {
        "message": "At op {op}: {comp_name} has to be a Measure for all the provided Datasets "
        "inside the Join clause",
        "description": "Raised when a component is not a Measure in all Datasets required "
        "for the Join clause.",
    },
    "1-1-13-16": {
        "message": "At op {op}: Invalid use, please review : {msg}.",
        "description": "Occurs for general invalid use cases in join operations.",
    },
    "1-1-13-17": {
        "message": "At op {op}: {comp_name} not present in the Dataset(result from join VDS) "
        "at the time it is called",
        "description": "Raised when a component is missing from the join result Dataset "
        "when it is referenced.",
    },
    "1-1-13-18": {
        "message": "At op {op}: Incompatible types for common identifier {id_name}: "
        "{type_1} and {type_2}.",
        "description": "Raised when datasets in a join or a binary operation have a common "
        "identifier with incompatible types.",
    },
    "1-1-13-19": {
        "message": "At op {op}: Join operator requires at least 1 dataset.",
        "description": "Raised when a join receives no Dataset.",
    },
    # Operators general errors
    "1-1-14-1": {
        "message": "At op {op}: Measure names don't match: {left} - {right}.",
        "description": "Occurs when Measure names do not match across Datasets in an operation.",
    },
    "1-1-14-3": {
        "message": "At op {op}: Invalid Scalar types for Identifiers at Dataset {dataset}. "
        "One {type} Identifier expected, {count} found.",
        "description": "Raised when the Dataset has an unexpected number or type of Identifiers.",
    },
    "1-1-14-5": {
        "message": "At op {op}: {names} with type/s {types} is not compatible with {op}",
        "description": "Occurs when the specified components/types are incompatible "
        "with the operation.",
    },
    "1-1-14-6": {
        "message": "At op {op}: {comp_name} with type {comp_type} and Scalar_set with "
        "type {Scalar_type} is not compatible with {op}",
        "description": "Raised when a component and a Scalar set have incompatible "
        "types for an operation.",
    },
    "1-1-14-9": {
        "message": "At op {op}: {names} with type/s {types} is not compatible with {op} on "
        "Datasets {datasets}.",
        "description": "Occurs when components/types across multiple Datasets are incompatible "
        "with the operation.",
    },
    # Numeric Operators
    "1-1-15-8": {
        "message": "At op {op}: {op} operator cannot have a {comp_type} as parameter.",
        "description": "Raised when an operator receives a component type that "
        "is not allowed as a parameter.",
    },
    "1-1-15-9": {
        "message": "At op {op}: Value {value} could not be negative.",
        "description": "Raised when a literal parameter of an operator is negative but must be "
        "non-negative.",
    },
    "2-1-15-1": {
        "message": "At op {op}: Component {comp_name} from Dataset {dataset_name} "
        "contains negative values.",
        "description": "Runtime error raised when a Dataset component contains negative "
        "values that are not allowed.",
    },  # RunTimeError.
    "2-1-15-2": {
        "message": "At op {op}: Value {value} could not be negative.",
        "description": "Runtime error when a value is negative but must be non-negative.",
    },  # RunTimeError.
    "2-1-15-3": {
        "message": "At op {op}: Base value {value} must be greater than 0 and other than 1.",
        "description": "Runtime error when a logarithm base is less than or equal to zero, "
        "or 1, which have no logarithm.",
    },  # RunTimeError.
    "2-1-15-4": {
        "message": "At op {op}: Invalid values in Component {name}.",
        "description": "Runtime error when a component contains invalid values.",
    },  # RunTimeError.
    "2-1-15-5": {
        "message": "At op {op}: Invalid values in {name_1} and {name_2}.",
        "description": "Runtime error when two components contain invalid values.",
    },  # RunTimeError.
    "2-1-15-6": {
        "message": "At op {op}: Scalar division by Zero.",
        "description": "Runtime error when attempting to divide a Scalar by zero.",
    },  # RunTimeError.
    "2-1-15-7": {
        "message": "At op {op}: {op} operator cannot be a Dataset.",
        "description": "Runtime error when an operator is incorrectly applied to a Dataset "
        "instead of allowed types.",
    },  # RunTimeError.
    "2-1-15-8": {
        "message": "At op {op}: Value {value} must be greater than 0.",
        "description": "Runtime error when a value is less than or equal to zero for an "
        "operator that requires a strictly positive input (e.g. log, ln).",
    },  # RunTimeError.
    # Set Operators
    "1-1-17-1": {
        "message": "At op {op}: Datasets {dataset_1} and {dataset_2} have different number "
        "of components",
        "description": "Raised when set operations are performed on Datasets with differing "
        "numbers of components.",
    },
    "1-1-17-2": {
        "message": "At op {op}: Component {comp_name} of dataset {dataset_1} not found "
        "in dataset {dataset_2}",
        "description": "Raised when set operations are performed on Datasets whose components "
        "do not match by name.",
    },
    "1-1-17-3": {
        "message": "At op {op}: Component {comp_name} has different roles in datasets "
        "{dataset_1} and {dataset_2}",
        "description": "Raised when set operations are performed on Datasets where a common "
        "component holds a different role in each Dataset.",
    },
    # String Operators
    "1-1-18-1": {
        "message": "At op {op}: Invalid Dataset {name}. Dataset with one Measure expected.",
        "description": "Raised when a string operation expects a Dataset with exactly one Measure.",
    },
    "1-1-18-2": {
        "message": "At op {op}: Composition of Dataset and Component is not allowed.",
        "description": "Occurs when attempting to combine a Dataset and a component in an "
        "unsupported way.",
    },
    "1-1-18-3": {
        "message": "At op {op}: Invalid parameter position: {pos}.",
        "description": "Raised when a parameter is supplied at an invalid position.",
    },
    "1-1-18-4": {
        "message": "At op {op}: {param_type} parameter should be {correct_type}.",
        "description": "Occurs when a parameter type does not match the expected type.",
    },
    "1-1-18-6": {
        "message": "At op {op}: Datasets have different Measures.",
        "description": "Raised when Datasets involved in a string operation "
        "do not have matching Measures.",
    },
    "1-1-18-7": {
        "message": "At op {op}: Invalid number of parameters {number}, {expected} expected.",
        "description": "Occurs when the number of parameters supplied is incorrect.",
    },
    "1-1-18-8": {
        "message": "At op {op}: {msg} in regexp: {regexp},  in position {pos}.",
        "description": "Raised when a string pattern or regex fails at a specific position.",
    },
    "1-1-18-10": {
        "message": "At op {op}: Cannot have a Dataset as parameter",
        "description": "Occurs when a Dataset is incorrectly used as a parameter in a "
        "string operation.",
    },
    "2-1-18-1": {
        "message": "At op {op}: {param_type} parameter should be {correct_type}.",
        "description": "Runtime error when a parameter value read from the data does not "
        "match what the operator expects.",
    },  # RunTimeError.
    "2-1-18-2": {
        "message": "At op {op}: Hamming distance requires both strings to have the same length, "
        "got lengths {len1} and {len2}.",
        "description": "Raised when the hamming method of string_distance is invoked on two "
        "strings of unequal length.",
    },  # RunTimeError.
    # Time operators
    "1-1-19-1": {
        "message": "At op {op}: {op} must have a {data_type} type on {comp}.",
        "description": "Raised when a Time operator is applied to a component "
        "with an incorrect data type.",
    },
    "1-1-19-2": {
        "message": "At op {op}: Unknown Date type for {op}.",
        "description": "Occurs when the Date type of a component is unknown or "
        "unsupported for the operation.",
    },
    "1-1-19-3": {
        "message": "At op {op}: Invalid {param} for {op}.",
        "description": "Raised when a parameter value for a Time operator is invalid.",
    },
    "1-1-19-4": {
        "message": "At op {op}: Invalid values {value_1} and {value_2}, periodIndTo parameter "
        "must be a larger Duration value than periodIndFrom parameter.",
        "description": "Occurs when periodIndTo is not greater than periodIndFrom "
        "in a Time aggregation.",
    },
    "1-1-19-5": {
        "message": "At op {op}: periodIndTo parameter must be a larger duration value than "
        "the values to aggregate.",
        "description": "Raised when the periodIndTo parameter is too short compared "
        "with the values to aggregate.",
    },
    "1-1-19-6": {
        "message": "At op {op}: Time type used in the component {comp} is not supported.",
        "description": "Occurs when a component has a time type that is unsupported "
        "for the operation.",
    },
    "1-1-19-7": {
        "message": "At op {op}: can be applied only on Data Sets (of time series) and returns "
        "a Data Set (of time series).",
        "description": "Raised when a time operation is applied to an unsupported type; only "
        "Time series Datasets are allowed.",
    },
    "1-1-19-8": {
        "message": "At op {op}: {op} can only be applied to a {comp_type}",
        "description": "Occurs when the time operator is applied to a component of the wrong type.",
    },
    "1-1-19-9": {
        "message": "At op {op}: {op} can only be applied to a {comp_type} with a {param}",
        "description": "Raised when a time operator requires a component with a specific "
        "additional parameter type.",
    },
    "1-1-19-10": {
        "message": "{op} can only be applied to operands with data type as Date or Time Period",
        "description": "Occurs when operands of a time operator are not of type Date or "
        "Time Period.",
    },
    "1-1-19-11": {
        "message": "At op time_agg: If used over a Date, first/last parameter must be declared.",
        "description": "Raised when the first/last parameter is missing in a time aggregation "
        "over a Date type.",
    },
    "1-1-19-12": {
        "message": "At op {op}: Time data type is not supported for {context} operations.",
        "description": "Raised when a Time data type is used in an Analytic or "
        "Aggregate operation, which does not support it.",
    },
    "1-1-19-13": {
        "message": "At op {op}: RANGE window is not supported for {data_type} "
        "data type in component {comp_name}.",
        "description": "Raised when a RANGE window is applied to a component with an "
        "incompatible data type (String, Duration, TimePeriod, Time).",
    },
    "1-1-19-14": {
        "message": "At op {op}: Invalid param type {type} for param {name}, expected {expected}.",
        "description": "Raised when a parameter has a type different from what is expected.",
    },
    "1-1-19-15": {
        "message": "At op {op}: Invalid param data_type {type} for param {name}, "
        "expected {expected}.",
        "description": "Occurs when a parameter has an invalid data type for the operation.",
    },
    "1-1-19-16": {
        "message": "At op {op}: Invalid Dataset {name}, requires at least one "
        "Date/Time_Period Measure.",
        "description": "Raised when a Dataset lacks required Date/Time_Period Measures.",
    },
    "1-1-19-17": {
        "message": "Invalid period indicator {period}.",
        "description": "Occurs when the specified period indicator is not recognized or valid.",
    },
    "1-1-19-18": {
        "message": "At op {op}: Time operators comparison are only support = and <> "
        "comparison operations",
        "description": "Occurs when a time operator comparison uses unsupported operators "
        "like < or >.",
    },
    # ---------Semantic Analyzer Common----
    "1-2-1": {
        "message": "Please don't use twice {alias} like var_to.",
        "description": "Raised when the same alias is used more than once in a variable "
        "assignment.",
    },
    "1-2-2": {
        "message": "Overwriting a Dataset/variable is not allowed, trying it with {varId_value}.",
        "description": "Occurs when an attempt is made to overwrite an existing "
        "Dataset or variable.",
    },
    "1-2-3": {
        "message": "{node_op} not found or not valid for {op_type}.",
        "description": "Occurs when an operator node is not recognized or incompatible with the "
        "operation type.",
    },
    "1-2-4": {
        "message": "Defined Operator {node_value} not previously defined.",
        "description": "Raised when a user-defined operator is used before being defined.",
    },
    "1-2-5": {
        "message": "Operations without output assigned are not available.",
        "description": "Occurs when attempting to execute operations that require an assigned "
        "output but none is provided.",
    },
    "1-2-6": {
        "message": "No {node_type} {node_value} found.",
        "description": "Raised when a required node of a specific type is missing.",
    },
    "1-2-7": {
        "message": "RuleComp of Hierarchical Ruleset can only be an Identifier, "
        "{name} is a {role}.",
        "description": "Occurs when a rule component in a hierarchical ruleset "
        "is not an Identifier.",
    },
    "1-2-8": {
        "message": "Missing value domain '{name}' definition, please provide an structure.",
        "description": "Raised when a required value domain is missing its definition.",
    },
    "1-2-9": {
        "message": "Value domain {name} not found.",
        "description": "Raised when a specified value domain cannot be found.",
    },
    "1-2-10": {
        "message": "Dataset without Identifiers are not allowed in {op} operator.",
        "description": "Occurs when an operator is applied to a Dataset lacking Identifiers.",
    },
    "1-2-11": {
        "message": "At op {op}: invalid number of parameters: received {received}, "
        "expected at least: {expected}",
        "description": "Raised when the number of parameters provided to an operation is "
        "less than expected.",
    },
    "1-2-12": {
        "message": "At op {op}: can not use user defined operator that returns a component outside "
        "Clause operator or Rule",
        "description": "Occurs when a user-defined operator returning a component is used outside "
        "an allowed context.",
    },
    "1-2-13": {
        "message": "Having clause is not permitted if group by clause is not present.",
        "description": "Occurs when a HAVING clause is used without a corresponding "
        "GROUP BY clause.",
    },
    "1-2-14": {
        "message": "At op {op}: Cannot perform an aggregation inside this clause.",
        "description": "Occurs when an aggregation operation is attempted inside a clause "
        "that is evaluated for each Data Point, such as calc or filter.",
    },
    "1-2-15": {
        "message": "At op {op}: incompatible identifier sets between datasets {left_name} {left} "
        "and {right_name} {right}: the operands must have the same identifiers, or one set must "
        "be a subset of the other.",
        "description": "Raised when a binary dataset operator is applied to two datasets whose "
        "identifier sets are neither equal nor in a subset relationship.",
    },
    "1-2-16": {
        "message": "At op {op}: The condition must be a Component expression, found a Scalar.",
        "description": "Raised when the condition of a filter clause does not depend on the "
        "Components of the operand, so it cannot be evaluated for each Data Point.",
    },
    "1-2-17": {
        "message": "{op} operator must have a {comp}",
        "description": "Occurs when a required component is missing for the operator.",
    },
    "1-2-18": {
        "message": "Expected {param_type}, got {type_name} on UDO {op}, parameter {param_name}.",
        "description": "Raised when a user-defined operator receives a parameter of "
        "an unexpected type.",
    },
    "1-2-19": {
        "message": "Dataset or Scalar {dataset_name} not found, please check input datastructures.",
        "description": "Occurs when an input Dataset or Scalar is missing.",
    },
    "1-2-20": {
        "message": "Ruleset Dataset not found, please check the ruleset definition.",
        "description": "Occurs when the Ruleset Dataset is missing.",
    },
    "1-2-21": {
        "message": "{comp_type} {comp_name} not found in {param}.",
        "description": "Raised when a component is not found within a specified parameter.",
    },
    "1-2-22": {
        "message": "No {comp_type} have been defined.",
        "description": "Occurs when no components of the required type have been defined.",
    },
    "1-2-23": {
        "message": "{pos} operand must be a Dataset.",
        "description": "Raised when an operand expected to be a Dataset is not a Dataset.",
    },
    "1-2-24": {
        "message": "{element_type} {name} already exists.",
        "description": "Raised when a user defined operator or a ruleset is defined twice.",
    },
    "1-2-25": {
        "message": "All elements in a set must be of the same type.",
        "description": "Raised when a set literal mixes values of different types.",
    },
    "1-2-26": {
        "message": "A set must contain at least one element.",
        "description": "Raised when a set literal is empty.",
    },
    "1-2-27": {
        "message": "A set must not contain duplicates, found {duplicates}.",
        "description": "Raised when a set literal repeats a value.",
    },
    # AST Helpers
    "1-3-1-1": {
        "message": "At op {op}: User defined {option} declared as {type_1}, found {type_2}.",
        "description": "Occurs when a user-defined option has a type mismatch in its declaration.",
    },
    "1-3-1-2": {
        "message": "Using variable {value}, not defined at {op} definition.",
        "description": "Raised when a variable is used without being defined in "
        "the operation's context.",
    },
    "1-3-1-3": {
        "message": "At op {op}: using variable {value}, not defined as an argument.",
        "description": "Occurs when a variable is referenced but not declared as an argument.",
    },
    "1-3-1-4": {
        "message": "Found duplicates at arguments naming, please review {type} definition {op}.",
        "description": "Raised when duplicate argument names are found in a definition.",
    },
    "1-3-1-5": {
        "message": "Found duplicates at rule naming: {names}. "
        "Please review {type} {ruleset_name} definition.",
        "description": "Occurs when multiple rules share the same name in a ruleset.",
    },
    "1-3-1-6": {
        "message": "At op {op}: Arguments incoherence, {defined} defined {passed} passed.",
        "description": "Raised when the number of defined arguments and passed arguments "
        "do not match.",
    },
    "1-3-1-7": {
        "message": "All rules must be named or not named, but found mixed criteria at "
        "{type} definition {name}.",
        "description": "Occurs when some rules are named and others are not in the same ruleset.",
    },
    "1-3-1-9": {
        "message": "At op check_datapoint: {name} has an invalid datatype expected Dataset, "
        "found Scalar.",
        "description": "Occurs when a datapoint has an invalid datatype; a Dataset is expected "
        "but a Scalar was found.",
    },
    "1-3-1-10": {
        "message": "Component {comp_name} used in a condition of Hierarchical Ruleset "
        "{ruleset_name} is not declared in the condition of its signature.",
        "description": "Raised when a hierarchical ruleset condition refers to a component "
        "that is not declared in the condition of the ruleset signature.",
    },
    "1-3-1-11": {
        "message": "At op {op}: {element} has no component {name}, which its type {type} requires.",
        "description": "Raised when the Data Set passed to or returned by a user defined operator "
        "lacks a component that its dataset type names.",
    },
    "1-3-1-12": {
        "message": "At op {op}: component {name} of {element} is {found}, but its type {type} "
        "declares it as {declared}.",
        "description": "Raised when a component that the dataset type of a user defined operator "
        "names has another role or a data type that does not promote to the declared one.",
    },
    "1-3-1-13": {
        "message": "At op {op}: {element} has no {component} component for the {modifier} of "
        "its type {type}.",
        "description": "Raised when no component of the Data Set passed to or returned by a "
        "user defined operator has the role and data type that a _ or _+ component of its "
        "dataset type requires at least once.",
    },
    "1-3-1-14": {
        "message": "At op {op}: {element} has {components}, which its type {type} does not allow.",
        "description": "Raised when the Data Set passed to or returned by a user defined operator "
        "has components of a role its dataset type restricts that neither a named component "
        "nor a _, _+ or _* component of the type takes.",
    },
    "1-3-12": {
        "message": "Default arguments cannot be followed by non-default arguments.",
        "description": "Occurs when a function definition places non-default parameters "
        "after default ones.",
    },
    "1-3-13": {
        "message": "Unsupported VTL construct: {construct}.",
        "description": "Raised when the script uses a VTL construct that the engine does not "
        "support.",
    },
    # AST Creation
    "1-3-2-0": {
        "message": "Error creating DAG.",
        "description": "Raised when the DAG (Directed Acyclic Graph) creation fails.",
    },
    "1-3-2-1": {
        "message": "Eval could not be called without a {option} type definition.",
        "description": "Occurs when an evaluation is attempted without a necessary "
        "type definition.",
    },
    "1-3-2-3": {
        "message": "At op {op}: Vtl Script contains Cycles, no DAG established. "
        "Nodes involved: {nodes}.",
        "description": "Raised when cyclic dependencies are detected in a VTL script, "
        "preventing DAG creation.",
    },
    "1-3-2-7": {
        "message": "At op {op}: recursive user defined operators are not supported, found the "
        "calls {calls}.",
        "description": "Raised when a user defined operator calls itself, directly or through "
        "other user defined operators.",
    },
    "1-3-2-4": {
        "message": "The Time aggregation operand has to be defined if not used inside an "
        "aggregation.",
        "description": "Raised when a Time aggregation operator is missing the operand "
        "definition outside an aggregation context.",
    },
    "1-3-2-5": {
        "message": "At op eval: Eval in component execution is not supported, it only applies "
        "to Data Sets.",
        "description": "Raised when eval is used inside a clause, on Components, as it only "
        "applies to Data Sets.",
    },
    "1-3-2-8": {
        "message": "At op {op}: the operand can only be omitted inside a clause.",
        "description": "Raised when period_indicator is written without its operand outside a "
        "clause, where there is no Data Set whose time_period Identifier it could read.",
    },
    # ---------- Viral Propagation ----------
    "1-3-3-1": {
        "message": "Duplicate viral propagation rule for variable {name}.",
        "description": "Raised when two define viral propagation statements "
        "target the same variable.",
    },
    "1-3-3-3": {
        "message": "Cannot mix enumerated and aggregate clauses in viral "
        "propagation definition {name}.",
        "description": "Raised when a viral propagation definition contains both "
        "enumerated (when/then) and aggregate clauses.",
    },
    "1-3-3-4": {
        "message": "Duplicate enumeration combination {values} in viral "
        "propagation definition {name}.",
        "description": "Raised when the same value pair is described more than "
        "once in an enumerated viral propagation.",
    },
    "1-3-3-5": {
        "message": "Viral propagation rule for {name} uses aggregate '{function}', which "
        "requires a numeric attribute, but {name} has type {type}.",
        "description": "Raised when an aggregate viral propagation rule using sum or avg "
        "targets a viral attribute whose data type is not "
        "Number or Integer.",
    },
    "1-3-3-6": {
        "message": "Viral attribute {name} has no viral propagation rule; declare a "
        "'define viral propagation' rule for it.",
        "description": "Raised when a viral attribute is combined -- in an operation over "
        "two or more datasets, an aggregation/analytic group-by, or a hierarchy roll-up -- "
        "without a 'define viral propagation' rule. A rule on a value domain applies only "
        "when the viral attribute is on it in every operand combined. Viral attributes that "
        "are only copied through row-preserving operators do not require a rule.",
    },
    "1-3-3-7": {
        "message": "Viral attribute {name} uses a reserved component name; "
        "reserved names are: {reserved}.",
        "description": "Raised when a viral attribute is declared or renamed with one of "
        "the component names the engine reserves for automatically named measures "
        "(str_var, num_var, int_var, time_var, time_period_var, date_var, duration_var, "
        "bool_var, null_var), which would collide with a promoted measure of the same name.",
    },
    "1-3-3-9": {
        "message": "Viral propagation rule {rule} for {name} uses the constant {value}, which "
        "is not a value of the {type} type of the viral attribute.",
        "description": "Raised when a constant of an enumerated viral propagation rule does "
        "not match the data type of the viral attribute the rule is applied to.",
    },
    # ---------- Interpreter ----------
    "1-3-5": {
        "message": "{node_op} not found or not valid for {op_type}.",
        "description": "Occurs when an operator is undefined or incompatible with "
        "the given operation type.",
    },
    "1-3-6": {
        "message": "Language {language} not supported on Eval operator. Only"
        " SQL language is supported.",
        "description": "Raised when an unsupported language is specified in an Eval operation.",
    },
    # ---------- RunTimeErrors ----------
    "2-1-19-1": {
        "message": "At op time_agg: Invalid value {value} to aggregate to "
        "periodIndTo {new_indicator} , "
        "periodIndTo parameter must be a larger duration value than the values to aggregate.",
        "description": "Raised when the periodIndTo parameter is smaller than "
        "the values being aggregated.",
    },
    "2-1-19-2": {
        "message": "Invalid period indicator {period}.",
        "description": "Occurs when the specified period indicator is not recognized or valid.",
    },
    "2-1-19-3": {
        "message": "Only same period indicator allowed for both parameters "
        "({period1} != {period2}).",
        "description": "Raised when two parameters have different period indicators where "
        "the same indicator is required.",
    },
    "2-1-19-4": {
        "message": "Date setter, ({value} > {date}). Cannot set date1 with a "
        "value higher than date2.",
        "description": "Occurs when date1 is set to a value greater than date2, which is invalid.",
    },
    "2-1-19-5": {
        "message": "Date setter, ({value} < {date}). Cannot set date2 with a value lower "
        "than date1.",
        "description": "Occurs when date2 is set to a value less than date1, which is invalid.",
    },
    "2-1-19-6": {
        "message": "Invalid period format, must be YYYY-(L)NNN: {period_format}",
        "description": "Raised when a period string does not match the expected format.",
    },
    "2-1-19-7": {
        "message": "Period Number must be between 1 and {periods} for "
        "period indicator {period_indicator}.",
        "description": "Occurs when the period number is outside the valid range "
        "for the given period indicator.",
    },
    "2-1-19-8": {
        "message": "Invalid date format, must be YYYY-MM-DD: {date}",
        "description": "Raised when a date does not follow the required YYYY-MM-DD format.",
    },
    "2-1-19-9": {
        "message": "Invalid day {day} for year {year}.",
        "description": "Occurs when the day value is invalid for the given year.",
    },
    "2-1-19-10": {
        "message": "Invalid year {year}, must be between {min_year} and 9999.",
        "description": "Raised when a time operator gives a Time_Period or a Date out of the "
        "years 1000 to 9999, the years each type holds.",
    },
    "2-1-19-11": {
        "message": "{op} operator is not compatible with time values",
        "description": "Occurs when a time operator is applied to incompatible values.",
    },
    "2-1-19-15": {
        "message": "{op} can only be applied according to the iso 8601 format mask",
        "description": "Occurs when the operator is applied to values not conforming to "
        "ISO 8601 format.",
    },
    "2-1-19-16": {
        "message": "{op} can only be positive numbers",
        "description": "Raised when the operator is applied to non-positive numbers.",
    },
    "2-1-19-17": {
        "message": "At op {op}: Time operators comparison are only support = and <> comparison "
        "operations",
        "description": "Occurs when a time operator comparison uses unsupported operators "
        "like < or >.",
    },
    "2-1-19-19": {
        "message": "Time Period comparison (>, <, >=, <=) with different period indicator "
        "is not supported, found {value1} {op} {value2}",
        "description": "Occurs when comparing two time periods with different indicators "
        "using unsupported Comparison operators.",
    },
    "2-1-19-20": {
        "message": "Time Period operands with different period indicators do not support < and > "
        "Comparison operations, unable to get the {op}",
        "description": "Raised when < or > comparisons are attempted between operands "
        "with different period indicators.",
    },
    "2-1-19-21": {
        "message": "SDMX Gregorian representation is not supported for period indicator "
        "'{period}'. Only Annual (A), Month (M), and Day (D) are supported.",
        "description": "Raised when trying to convert a time period with Semester (S), "
        "Quarter (Q), or Week (W) indicator to SDMX Gregorian format.",
    },
    "2-1-19-22": {
        "message": "At op {op}: Invalid ISO 8601 duration format '{value}', expected {expected}",
        "description": "Raised when a duration string does not match the expected "
        "format for the operator.",
    },
    "2-1-19-23": {
        "message": "At op {op}: {op} can only be applied to a {comp_type} with a {param}",
        "description": "Raised when the time values of the operand hold more than one frequency.",
    },
    "2-1-19-24": {
        "message": "At op {op}: The {scalar} has no value.",
        "description": "Raised when the scalar that gives time_agg its period indicator or "
        "timeshift its shift number holds a null.",
    },
    "2-1-19-25": {
        "message": "At op {op}: {op} can only be applied to a {comp_type}",
        "description": "Raised when datediff reads a Time value, which holds two dates.",
    },
    "2-1-19-26": {
        "message": "At op time_agg: Invalid values {value_1} and {value_2}, the period read from "
        "a scalar must be a larger Duration value than periodIndFrom.",
        "description": "Raised when the period a scalar gives time_agg to aggregate to is not "
        "coarser than the period to aggregate from.",
    },
    # ----------- Interpreter Common ------
    "2-3-8": {
        "message": "At op {op}: Data conversion error: {msg}.",
        "description": "Raised when DuckDB encounters a data conversion error during "
        "aggregation query execution.",
    },
    "2-3-9": {
        "message": "At op {op}: {element} has the value {value}, which its type constraint "
        "{constraint} does not allow.",
        "description": "Raised when a value of the data, passed to or returned by a user defined "
        "operator, is null for a not null type, or breaks the condition or the allowed values "
        "of its type.",
    },
}
