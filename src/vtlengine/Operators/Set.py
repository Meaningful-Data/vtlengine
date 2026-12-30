from typing import Dict, List

import pandas as pd

from vtlengine.AST.Grammar.tokens import INTERSECT, SETDIFF, SYMDIFF, UNION
from vtlengine.DataTypes import binary_implicit_promotion
from vtlengine.Exceptions import SemanticError
from vtlengine.Model import Component, Dataset
from vtlengine.Operators import Operator, promoted, share_value_domains
from vtlengine.Utils._dataframe import concat_frames, merge_frames


class Set(Operator):
    @classmethod
    def check_same_structure(cls, dataset_1: Dataset, dataset_2: Dataset) -> None:
        if len(dataset_1.components) != len(dataset_2.components):
            raise SemanticError(
                "1-1-17-1",
                op=cls.op,
                dataset_1=dataset_1.name,
                dataset_2=dataset_2.name,
            )

        for comp in dataset_1.components.values():
            if comp.name not in dataset_2.components:
                raise SemanticError(
                    "1-1-17-2",
                    op=cls.op,
                    comp_name=comp.name,
                    dataset_1=dataset_1.name,
                    dataset_2=dataset_2.name,
                )
            second_comp = dataset_2.components[comp.name]
            binary_implicit_promotion(
                comp.data_type,
                second_comp.data_type,
                cls.type_to_check,
                cls.return_type,
            )
            if comp.role != second_comp.role:
                raise SemanticError(
                    "1-1-17-3",
                    op=cls.op,
                    comp_name=comp.name,
                    dataset_1=dataset_1.name,
                    dataset_2=dataset_2.name,
                )

    @staticmethod
    def _promoted_operands(operands: List[Dataset], result: Dataset) -> List[Dataset]:
        """The operands with their Components cast to their type in the result, the common type
        of the operands, so that their values and the matching of their Data Points are values
        of it: an Integer is a Number, a Boolean a String, a Date or a Time_Period a Time
        (issues #1352 and #1353)."""
        return [promoted(operand, result, operand.get_components_names()) for operand in operands]

    @classmethod
    def validate(cls, operands: List[Dataset]) -> Dataset:
        if any(len(operand.get_identifiers()) == 0 for operand in operands):
            # The Data Points are matched by their Identifiers, as in a join (issue #1356)
            raise SemanticError("1-2-10", op=cls.op)
        base_operand = operands[0]
        for operand in operands[1:]:
            cls.check_same_structure(base_operand, operand)

        # Copy the components so the promoted data_type and nullable are written
        # on the result structure, never back onto the first operand (#1057).
        result_components: Dict[str, Component] = {
            comp_name: comp.copy() for comp_name, comp in base_operand.components.items()
        }
        for operand in operands[1:]:
            for comp_name, comp in operand.components.items():
                current_comp = result_components[comp_name]
                current_comp.data_type = binary_implicit_promotion(
                    current_comp.data_type, comp.data_type
                )
                current_comp.nullable = current_comp.nullable or comp.nullable
        share_value_domains(result_components, operands)

        result = Dataset(name="result", components=result_components, data=None)
        return result


class Union(Set):
    op = UNION

    @classmethod
    def evaluate(cls, operands: List[Dataset]) -> Dataset:
        result = cls.validate(operands)
        operands = cls._promoted_operands(operands, result)
        all_datapoints = [ds.data for ds in operands]
        result.data = concat_frames(all_datapoints, sort=True, ignore_index=True)
        identifiers_names = result.get_identifiers_names()
        result.data = result.data.drop_duplicates(
            subset=identifiers_names, keep="first", ignore_index=True
        )
        return result


class Intersection(Set):
    op = INTERSECT

    @classmethod
    def evaluate(cls, operands: List[Dataset]) -> Dataset:
        result = cls.validate(operands)
        operands = cls._promoted_operands(operands, result)
        all_datapoints = [ds.data for ds in operands]
        for data in all_datapoints:
            if result.data is None:
                result.data = data
            else:
                if data is None:
                    result.data = pd.DataFrame(columns=result.get_identifiers_names())
                    break
                result.data = merge_frames(
                    result.data, data, how="inner", on=result.get_identifiers_names()
                )

                not_identifiers = (
                    result.get_measures_names()
                    + result.get_attributes_names()
                    + result.get_viral_attributes_names()
                )

                for col in not_identifiers:
                    result.data[col] = result.data[col + "_x"]
                result.data = result.data[result.get_identifiers_names() + not_identifiers]
        if result.data is not None:
            result.data = result.data.reset_index(drop=True)
        return result


class Symdiff(Set):
    op = SYMDIFF

    @classmethod
    def evaluate(cls, operands: List[Dataset]) -> Dataset:
        result = cls.validate(operands)
        operands = cls._promoted_operands(operands, result)
        id_names = result.get_identifiers_names()
        not_identifiers = (
            result.get_measures_names()
            + result.get_attributes_names()
            + result.get_viral_attributes_names()
        )
        for ds in operands:
            data = ds.data
            if data is None:
                data = pd.DataFrame(columns=id_names + not_identifiers)
            if result.data is None:
                result.data = data
                continue
            merged = merge_frames(
                result.data,
                data,
                how="outer",
                on=id_names,
                suffixes=("_x", "_y"),
                indicator=True,
            )
            merged = merged[merged["_merge"] != "both"]
            from_left = merged["_merge"] == "left_only"
            for col in not_identifiers:
                merged[col] = merged[f"{col}_y"].where(~from_left, merged[f"{col}_x"])
            result.data = merged[id_names + not_identifiers]
        if result.data is not None:
            result.data = result.data.reset_index(drop=True)
        return result


class Setdiff(Set):
    op = SETDIFF

    @classmethod
    def evaluate(cls, operands: List[Dataset]) -> Dataset:
        result = cls.validate(operands)
        operands = cls._promoted_operands(operands, result)
        all_datapoints = [ds.data for ds in operands]
        for data in all_datapoints:
            if result.data is None:
                result.data = data
            else:
                if data is None:
                    data = pd.DataFrame(columns=result.get_identifiers_names())
                id_names = result.get_identifiers_names()
                result.data = merge_frames(
                    result.data,
                    data[id_names].drop_duplicates(),
                    how="left",
                    on=id_names,
                    indicator=True,
                )
                result.data = result.data[result.data["_merge"] == "left_only"]
                result.data = result.data.drop(columns=["_merge"])
        if result.data is not None:
            result.data = result.data.reset_index(drop=True)
        return result
