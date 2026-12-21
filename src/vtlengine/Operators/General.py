import re
from typing import Any, Dict, List, Optional, Union

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from vtlengine.AST.Grammar.tokens import AS
from vtlengine.DataTypes import (
    COMP_NAME_MAPPING,
    SCALAR_TYPES_CLASS_REVERSE,
    Date,
    Integer,
    Number,
)
from vtlengine.Exceptions import RunTimeError, SemanticError
from vtlengine.Model import Component, DataComponent, Dataset, ExternalRoutine, Role, Scalar
from vtlengine.Operators import Binary, Unary, check_component_name
from vtlengine.Utils.__Virtual_Assets import VirtualCounter
from vtlengine.Utils._duckdb import register_frame, thread_settings


class Membership(Binary):
    """Membership operator class.

    It inherits from Binary class and has the following class methods:

    Class methods:
        Validate: Checks if str right operand is actually within the Dataset.
        Evaluate: Checks validate operation and return the dataset to perform it.
    """

    @classmethod
    def validate(cls, left_operand: Any, right_operand: Any) -> Union[Dataset, Scalar]:
        dataset_name = VirtualCounter._new_ds_name()
        if right_operand not in left_operand.components:
            raise SemanticError(
                "1-1-1-10",
                op=cls.op,
                comp_name=right_operand,
                dataset_name=left_operand.name,
            )

        component = left_operand.components[right_operand]
        if len(left_operand.get_identifiers()) == 0:
            return Scalar(
                name=dataset_name,
                data_type=component.data_type,
                value=None,
                value_domain=component.value_domain,
            )

        promote_to_measure = component.role != Role.MEASURE
        result_components = {
            name: comp
            for name, comp in left_operand.components.items()
            if comp.role == Role.IDENTIFIER
            or comp.role == Role.VIRAL_ATTRIBUTE
            or (not promote_to_measure and comp.name == right_operand)
        }
        if promote_to_measure:
            measure_name = COMP_NAME_MAPPING[component.data_type]
            result_components[measure_name] = Component(
                name=measure_name,
                data_type=component.data_type,
                role=Role.MEASURE,
                nullable=component.nullable,
                value_domain=component.value_domain,
            )
        return Dataset(name=dataset_name, components=result_components, data=None)

    @classmethod
    def evaluate(
        cls,
        left_operand: Dataset,
        right_operand: str,
        is_from_component_assignment: bool = False,
    ) -> Union[DataComponent, Dataset, Scalar]:
        result = cls.validate(left_operand, right_operand)
        if left_operand.data is None:
            return result

        component = left_operand.components[right_operand]
        if is_from_component_assignment:
            return DataComponent(
                name=right_operand,
                data_type=component.data_type,
                role=Role.MEASURE,
                nullable=component.nullable,
                data=left_operand.data[right_operand],
                value_domain=component.value_domain,
            )

        if isinstance(result, Scalar):
            data = left_operand.data
            raw_value = data[component.name].iloc[0] if len(data) else None
            result.value = component.data_type.cast(raw_value)
            return result

        result_dataset = result
        promoted_name = None
        if component.role != Role.MEASURE:
            promoted_name = COMP_NAME_MAPPING[component.data_type]
        result_data = pd.DataFrame()
        for name in result_dataset.components:
            # The promoted measure always carries the target component's data, even
            # when its alias collides with an existing (viral attribute) column.
            source_name = component.name if name == promoted_name else name
            result_data[name] = left_operand.data[source_name]
        result_dataset.data = result_data.reset_index(drop=True)
        return result_dataset


class Alias(Binary):
    """Alias operator class
    It inherits from Binary class, and has the following class methods:

    Class methods:
        Validate: Ensures the name given in the right operand is different from the
        name of the Dataset. Evaluate: Checks if the data between both operators are the same.
    """

    @classmethod
    def validate(cls, left_operand: Dataset, right_operand: Union[str, Dataset]) -> Dataset:
        new_name = right_operand if isinstance(right_operand, str) else right_operand.name
        if new_name != left_operand.name and new_name in left_operand.get_components_names():
            raise SemanticError("1-1-6-4", op=AS, symbol_name=new_name, comp_name=new_name)
        return Dataset(name=new_name, components=left_operand.components, data=None)

    @classmethod
    def evaluate(cls, left_operand: Dataset, right_operand: Union[str, Dataset]) -> Dataset:
        result = cls.validate(left_operand, right_operand)
        result.data = left_operand.data
        return result


class Eval(Unary):
    """Eval operator class
    It inherits from Unary class and has the following class methods

    Class methods:
        Validate: checks if the external routine name is the same as the operand name,
        which must be a Dataset.
        Evaluate: Checks if the operand and the output is actually a Dataset.

    """

    @staticmethod
    def _execute_query(
        query: str,
        dataset_names: List[str],
        data: Dict[str, pd.DataFrame],
        on_structures: bool = False,
    ) -> pd.DataFrame:
        def query_error(error: Exception) -> Exception:
            # Run on the empty operands of the validation, the query only meets the
            # structures, so its failure is a structure error (issue #1192)
            if on_structures:
                return SemanticError("1-1-1-23", op="eval", error=error)
            return RunTimeError("2-1-1-1", op="eval", error=error)

        for forbidden in ["INSTALL", "LOAD"]:
            if re.search(rf"\b{forbidden}\b", query, re.IGNORECASE):
                raise SemanticError("1-1-1-21", command=forbidden)
        if re.search(r"FROM\s+'https?://", query, re.IGNORECASE):
            raise SemanticError("1-1-1-22")
        try:
            conn = duckdb.connect(
                database=":memory:", read_only=False, config={**thread_settings()}
            )
            conn.execute("SET enable_external_access = false")
            conn.execute("SET allow_unsigned_extensions = false")
            conn.execute("SET allow_community_extensions = false")
            conn.execute("SET autoinstall_known_extensions = false")
            conn.execute("SET autoload_known_extensions = false")
            conn.execute("SET lock_configuration = true")

            try:
                for ds_name in dataset_names:
                    df = data[ds_name]
                    register_frame(conn, ds_name, df)
                df_result = conn.execute(query).fetchdf()
            except Exception as e:
                raise query_error(e)
            finally:
                conn.close()
            # Checked out of the query handling, which would report it as a query error
            for col_name in df_result.columns:
                arr = pa.array(df_result[col_name])
                if pa.types.is_floating(arr.type) and pc.any(pc.is_inf(arr)).as_py():
                    raise RunTimeError("2-1-3-1", op="eval")
        except (RunTimeError, SemanticError):
            raise
        except Exception as e:
            raise query_error(e)
        return df_result

    @classmethod
    def validate(  # type: ignore[override]
        cls,
        operands: Dict[str, Dataset],
        external_routine: ExternalRoutine,
        output: Dataset,
    ) -> Dataset:
        for comp_name in output.components:
            check_component_name("eval", comp_name)
        empty_data_dict = {}
        for ds_name in external_routine.dataset_names:
            if ds_name not in operands:
                raise SemanticError("1-1-1-24", op="eval", ds_name=ds_name)
            # The columns have the types of the Components, as at run time, so that the query
            # is checked on what it will read (issue #1356)
            components = operands[ds_name].components
            empty_data = pd.DataFrame(
                {name: pd.Series(dtype=comp.data_type.dtype()) for name, comp in components.items()}
            )
            empty_data_dict[ds_name] = cls.normalize_dates(empty_data, components)

        df = cls._execute_query(
            external_routine.query_on(operands.values()),
            external_routine.dataset_names,
            empty_data_dict,
            on_structures=True,
        )
        component_names = df.columns.tolist()
        for comp_name in component_names:
            if comp_name not in output.components:
                raise SemanticError(
                    "1-1-1-10", op=cls.op, comp_name=comp_name, dataset_name=output.name
                )

        for comp_name in output.components:
            if comp_name not in component_names:
                raise SemanticError(
                    "1-1-1-10", comp_name=comp_name, dataset_name=external_routine.name
                )

        output.name = external_routine.name

        return output

    @classmethod
    def evaluate(  # type: ignore[override]
        cls,
        operands: Dict[str, Dataset],
        external_routine: ExternalRoutine,
        output: Dataset,
    ) -> Dataset:
        result: Dataset = cls.validate(operands, external_routine, output)
        operands_data = {}
        for ds_name in operands:
            operands_data[ds_name] = cls.normalize_dates(
                operands[ds_name].data, operands[ds_name].components
            )

        result.data = cls._checked_result(
            cls._execute_query(
                external_routine.query_on(operands.values()),
                external_routine.dataset_names,
                operands_data,
            ),
            result,
        )
        return result

    @staticmethod
    def _number(value: Any, data_type: Any) -> Any:
        """A value of the result read as a Number or an Integer: a value that is no number
        raises 2-1-5-1, and a number with decimals for an Integer 2-1-5-2 (issue #1356)."""
        try:
            number = float(value)
        except (TypeError, ValueError):
            raise RunTimeError(
                "2-1-5-1",
                value=value,
                type_1="String",
                type_2=SCALAR_TYPES_CLASS_REVERSE[data_type],
            ) from None
        if data_type is Number:
            return number
        if not number.is_integer():
            raise RunTimeError("2-1-5-2", value=value)
        return Integer.in_range(value if isinstance(value, int) else number, Number)

    @classmethod
    def _checked_result(cls, data: pd.DataFrame, output: Dataset) -> pd.DataFrame:
        """The result of the query holds values of the Components returns declares, as the
        DuckDB engine checks: a value of another type raises 2-1-5-1 or 2-1-5-2, a null
        Identifier 2-1-1-16 and duplicated Identifiers 2-1-15-4 (issue #1356)."""
        for name, comp in output.components.items():
            if comp.data_type in (Integer, Number):
                data[name] = data[name].map(
                    lambda value, data_type=comp.data_type: cls._number(value, data_type),
                    na_action="ignore",
                )
        ids = output.get_identifiers_names()
        if ids and data[ids].isnull().any().any():
            raise RunTimeError("2-1-1-16")
        if ids and data.duplicated(subset=ids).any():
            raise RunTimeError("2-1-15-4", op="eval", name=", ".join(ids))
        return data

    @classmethod
    def normalize_dates(
        cls, data: Optional[pd.DataFrame], components: Dict[str, Component]
    ) -> pd.DataFrame:
        if data is None:
            return pd.DataFrame(columns=[comp.name for comp in components.values()])
        elif any(comp.data_type is Date for comp in components.values()):
            data = data.copy()
            for comp_name, comp in components.items():
                if comp.data_type is Date:
                    data[comp_name] = data[comp_name].astype("date64[pyarrow]")
        return data
