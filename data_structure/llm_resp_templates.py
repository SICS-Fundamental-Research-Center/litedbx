import json

from pydantic import BaseModel, field_validator, model_validator
from typing import Literal


class PopulationSpec(BaseModel):
    source_col: str
    source_modality: Literal["Text", "Image", "VectorText", "VectorImage", "Audio", "VectorAudio"]
    target_col: str
    prompt: str
    feature_type: Literal["bool", "float", "int", "undefined"]


class PopulationSpecs(BaseModel):
    value: list[PopulationSpec]


class BooleanFeatureResponse(BaseModel):
    """Response model for boolean feature extraction."""
    value: bool


class IntFeatureResponse(BaseModel):
    """Response model for int feature extraction."""
    value: int


class FloatFeatureResponse(BaseModel):
    """Response model for float feature extraction."""
    value: float

class StringListFeatureResponse(BaseModel):
    """Response model for list of strings feature extraction."""
    value: list[str]


class FeatureRefinementResponse(BaseModel):
    """Response model for feature space refinement."""
    to_add: list[PopulationSpec]
    to_remove: list[str]


class SemanticDedupResponse(BaseModel):
    """Response model for cross-branch semantic dedup review.

    ``groups`` lists target columns that extract the SAME semantic
    concept; every listed column must appear in the reviewed pool.
    """
    groups: list[list[str]]

    @field_validator("groups")
    @classmethod
    def drop_trivial_groups(cls, value):
        """Keep only groups that actually merge two or more columns."""
        return [group for group in value if isinstance(group, list)
                and len(set(group)) > 1]

    @model_validator(mode="before")
    @classmethod
    def drop_unsupported_feature_types(cls, data):
        """Ignore generated features the executor cannot materialize."""
        if not isinstance(data, dict):
            return data
        allowed = {"bool", "float", "int", "undefined"}
        to_add = data.get("to_add")
        if isinstance(to_add, list):
            data = dict(data)
            # Some backends serialize nested specs as JSON strings.
            coerced = []
            for item in to_add:
                if isinstance(item, str):
                    try:
                        item = json.loads(item)
                    except ValueError:
                        print("[WARNING] INVALID FEATURE SPEC during the parsing.")
                        continue
                if item is not None:
                    coerced.append(item)
            data["to_add"] = [
                item
                for item in coerced
                if not isinstance(item, dict)
                or item.get("feature_type") in allowed
            ]
        return data


class PredicateResponse(BaseModel):
    field: list[str]  # Merged/grouped fields from semantic grouping
    op: Literal[">", ">=", "<", "<=", "==", "!="]
    value: list[str | int | float | bool]

    @field_validator('field')
    @classmethod
    def validate_field_not_empty(cls, v):
        """Validate that the field list is not empty."""
        if len(v) == 0:
            raise ValueError("Field list cannot be empty")
        return v

    @field_validator('value')
    @classmethod
    def validate_value_length(cls, v, info):
        """
        Validate that the value list length matches the operator.

        - For == and != operators: value list can have length >= 1 (disjunctive equality)
        - For all other operators (>, >=, <, <=): value list must have length == 1
        """
        op = info.data.get('op')

        if op in ['==', '!=']:
            # For equality operators, allow multiple values (disjunctive case)
            if len(v) == 0:
                raise ValueError(f"Value list cannot be empty for operator '{op}'")
        else:
            # For comparison operators, only allow single value
            if len(v) != 1:
                raise ValueError(
                    f"Operator '{op}' requires exactly one value, but got {len(v)} values. "
                    f"Multiple values are only supported for '==' and '!=' operators."
                )
        return v


class PredicateResponses(BaseModel):
    value: list[list[PredicateResponse]]
    can_exact_match: bool = False


class RelevantFieldsResponse(BaseModel):
    """Response model for identifying query-relevant fields with categories."""
    value: dict[str, list[str]]
