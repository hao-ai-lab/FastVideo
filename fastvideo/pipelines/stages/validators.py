# SPDX-License-Identifier: Apache-2.0
"""Reusable validators for pipeline stage input/output verification."""

from collections.abc import Callable
from typing import Any

import torch


def _nan_count(value: Any) -> int:
    if isinstance(value, torch.Tensor) and torch.isnan(value).any().item():
        return torch.isnan(value).sum().item()
    return 0


class StageValidators:
    """Common validators for pipeline stages. Every tensor validator also rejects NaN values.

    Failure messages are derived from a validator's ``__name__``, its qualified name and its first closure cell, so
    the factory methods below must keep returning a nested ``validator`` that closes over their single argument.
    """

    @staticmethod
    def not_none(value: Any) -> bool:
        return value is not None

    @staticmethod
    def positive_int(value: Any) -> bool:
        return isinstance(value, int) and value > 0

    @staticmethod
    def non_negative_int(value: Any) -> bool:
        return isinstance(value, int) and value >= 0

    @staticmethod
    def positive_float(value: Any) -> bool:
        return isinstance(value, int | float) and value > 0

    @staticmethod
    def non_negative_float(value: Any) -> bool:
        return isinstance(value, int | float) and value >= 0

    @staticmethod
    def divisible_by(value: Any, divisor: int) -> bool:
        return isinstance(value, int) and value % divisor == 0

    @staticmethod
    def is_tensor(value: Any) -> bool:
        return isinstance(value, torch.Tensor) and not torch.isnan(value).any().item()

    @staticmethod
    def tensor_with_dims(value: Any, dims: int) -> bool:
        return isinstance(value, torch.Tensor) and value.dim() == dims and StageValidators.is_tensor(value)

    @staticmethod
    def tensor_min_dims(value: Any, min_dims: int) -> bool:
        if not isinstance(value, torch.Tensor) or value.dim() < min_dims:
            return False
        return StageValidators.is_tensor(value)

    @staticmethod
    def tensor_shape_matches(value: Any, expected_shape: tuple) -> bool:
        """Check the shape of a tensor; None in expected_shape matches any size."""
        return (isinstance(value, torch.Tensor) and len(value.shape) == len(expected_shape)
                and all(expected is None or actual == expected
                        for actual, expected in zip(value.shape, expected_shape, strict=True))
                and StageValidators.is_tensor(value))

    @staticmethod
    def list_not_empty(value: Any) -> bool:
        return isinstance(value, list) and len(value) > 0

    @staticmethod
    def list_length(value: Any, length: int) -> bool:
        return isinstance(value, list) and len(value) == length

    @staticmethod
    def list_min_length(value: Any, min_length: int) -> bool:
        return isinstance(value, list) and len(value) >= min_length

    @staticmethod
    def string_not_empty(value: Any) -> bool:
        return isinstance(value, str) and len(value.strip()) > 0

    @staticmethod
    def string_or_list_strings(value: Any) -> bool:
        return isinstance(value, str) or (isinstance(value, list) and all(isinstance(item, str) for item in value))

    @staticmethod
    def bool_value(value: Any) -> bool:
        return isinstance(value, bool)

    @staticmethod
    def generator_or_list_generators(value: Any) -> bool:
        return isinstance(value, torch.Generator) or (isinstance(value, list)
                                                      and all(isinstance(item, torch.Generator) for item in value))

    @staticmethod
    def is_list(value: Any) -> bool:
        return isinstance(value, list)

    @staticmethod
    def is_tuple(value: Any) -> bool:
        return isinstance(value, tuple)

    @staticmethod
    def none_or_tensor(value: Any) -> bool:
        return value is None or StageValidators.is_tensor(value)

    @staticmethod
    def list_of_tensors_with_dims(value: Any, dims: int) -> bool:
        return StageValidators.list_not_empty(value) and all(
            StageValidators.tensor_with_dims(item, dims) for item in value)

    @staticmethod
    def list_of_tensors(value: Any) -> bool:
        return StageValidators.list_not_empty(value) and all(StageValidators.is_tensor(item) for item in value)

    @staticmethod
    def list_of_tensors_with_min_dims(value: Any, min_dims: int) -> bool:
        return StageValidators.list_not_empty(value) and all(
            StageValidators.tensor_min_dims(item, min_dims) for item in value)

    @staticmethod
    def none_or_tensor_with_dims(dims: int) -> Callable[[Any], bool]:

        def validator(value: Any) -> bool:
            return value is None or StageValidators.tensor_with_dims(value, dims)

        return validator

    @staticmethod
    def none_or_list(value: Any) -> bool:
        return value is None or isinstance(value, list)

    @staticmethod
    def none_or_positive_int(value: Any) -> bool:
        return value is None or StageValidators.positive_int(value)

    @staticmethod
    def with_dims(dims: int) -> Callable[[Any], bool]:

        def validator(value: Any) -> bool:
            return StageValidators.tensor_with_dims(value, dims)

        return validator

    @staticmethod
    def min_list_length(min_length: int) -> Callable[[Any], bool]:

        def validator(value: Any) -> bool:
            return StageValidators.list_min_length(value, min_length)

        validator.__name__ = f"list_min_length_{min_length}"
        return validator

    @staticmethod
    def min_dims(min_dims: int) -> Callable[[Any], bool]:

        def validator(value: Any) -> bool:
            return StageValidators.tensor_min_dims(value, min_dims)

        return validator

    @staticmethod
    def divisible(divisor: int) -> Callable[[Any], bool]:

        def validator(value: Any) -> bool:
            return StageValidators.divisible_by(value, divisor)

        return validator

    @staticmethod
    def positive_int_divisible(divisor: int) -> Callable[[Any], bool]:

        def validator(value: Any) -> bool:
            return StageValidators.positive_int(value) and StageValidators.divisible_by(value, divisor)

        return validator

    @staticmethod
    def list_of_tensors_dims(dims: int) -> Callable[[Any], bool]:

        def validator(value: Any) -> bool:
            return StageValidators.list_of_tensors_with_dims(value, dims)

        return validator

    @staticmethod
    def list_of_tensors_min_dims(min_dims: int) -> Callable[[Any], bool]:

        def validator(value: Any) -> bool:
            return StageValidators.list_of_tensors_with_min_dims(value, min_dims)

        return validator


_EXPECTED_BY_NAME = {
    "is_tensor": "torch.Tensor without NaN values",
    "positive_int": "positive integer",
    "non_negative_int": "non-negative integer",
    "not_none": "non-None value",
    "list_not_empty": "non-empty list",
    "bool_value": "boolean value",
    "is_list": "list",
    "none_or_tensor": "None or tensor without NaN values",
    "list_of_tensors": "non-empty list of tensors without NaN values",
}


class ValidationFailure:
    """Details about a specific validation failure."""

    def __init__(self,
                 validator_name: str,
                 actual_value: Any,
                 expected: str | None = None,
                 error_msg: str | None = None):
        self.validator_name = validator_name
        self.actual_value = actual_value
        self.expected = expected
        self.error_msg = error_msg

    def __str__(self) -> str:
        parts = [f"Validator '{self.validator_name}' failed"]
        if self.error_msg:
            parts.append(f"Error: {self.error_msg}")
        parts.append(f"Actual: {self._format_value(self.actual_value)}")
        if self.expected:
            parts.append(f"Expected: {self.expected}")
        return ". ".join(parts)

    def _format_value(self, value: Any) -> str:
        if value is None:
            return "None"
        if isinstance(value, torch.Tensor):
            return f"tensor(shape={list(value.shape)}, dtype={value.dtype})"
        if isinstance(value, list):
            if len(value) <= 3:
                return f"[{', '.join(self._format_value(item) for item in value)}]"
            return f"list(length={len(value)}, first_item={self._format_value(value[0])})"
        if isinstance(value, str):
            return f"'{value[:47]}...'" if len(value) > 50 else f"'{value}'"
        return f"{type(value).__name__}({value})"


class VerificationResult:
    """Wrapper class for stage verification results."""

    def __init__(self) -> None:
        self._checks: dict[str, bool] = {}
        self._failures: dict[str, list[ValidationFailure]] = {}

    def add_check(self, field_name: str, value: Any,
                  validators: Callable[[Any], bool] | list[Callable[[Any], bool]]) -> 'VerificationResult':
        """Check a field against one validator or a list of validators that must all pass; returns self for chaining.

        Example: ``result.add_check("latents", batch.latents, [V.is_tensor, V.with_dims(5)])``
        """
        failures = []
        for validator in validators if isinstance(validators, list) else [validators]:
            try:
                if not validator(value):
                    failures.append(self._create_validation_failure(validator, value))
            except Exception as e:
                # A validator that raises counts as a failed check.
                failures.append(
                    ValidationFailure(validator_name=getattr(validator, '__name__', str(validator)),
                                      actual_value=value,
                                      error_msg=f"Exception during validation: {str(e)}"))

        self._checks[field_name] = not failures
        if failures:
            self._failures[field_name] = failures
        return self

    def _create_validation_failure(self, validator: Callable, value: Any) -> ValidationFailure:
        name = getattr(validator, '__name__', str(validator))
        expected = None
        error_msg = None

        closure = getattr(validator, '__closure__', None)
        if closure:
            if 'dims' in name or 'with_dims' in str(validator):
                expected = (f"tensor with {closure[0].cell_contents} dimensions"
                            if isinstance(value, torch.Tensor) else "tensor with specific dimensions")
            elif 'divisible' in str(validator):
                expected = f"integer divisible by {closure[0].cell_contents}"
        expected = _EXPECTED_BY_NAME.get(name, expected)

        if name in ('is_tensor', 'none_or_tensor'):
            if nan_count := _nan_count(value):
                error_msg = f"tensor contains {nan_count} NaN values"
        elif 'tensor_with_dims' in name or 'tensor_min_dims' in name:
            if isinstance(value, torch.Tensor):
                error_msg = f"tensor has {value.dim()} dimensions"
                if nan_count := _nan_count(value):
                    error_msg += f" but contains {nan_count} NaN values"
        elif name == 'list_of_tensors' or 'list_of_tensors_with_dims' in name:
            if name != 'list_of_tensors':
                expected = "non-empty list of tensors with specific dimensions and no NaN values"
            if isinstance(value, list) and (nan_count := sum(_nan_count(item) for item in value)):
                error_msg = f"list contains tensors with total {nan_count} NaN values"

        return ValidationFailure(validator_name=name, actual_value=value, expected=expected, error_msg=error_msg)

    def is_valid(self) -> bool:
        return all(self._checks.values())

    def get_failed_fields(self) -> list[str]:
        return [field for field, passed in self._checks.items() if not passed]

    def get_detailed_failures(self) -> dict[str, list[ValidationFailure]]:
        return self._failures.copy()

    def get_failure_summary(self) -> str:
        if self.is_valid():
            return "All validations passed"
        summary = "Validation failures:"
        for field_name, failures in self._failures.items():
            summary += f"\n  Field '{field_name}':"
            for i, failure in enumerate(failures, 1):
                summary += f"\n    {i}. {failure}"
        return summary

    def to_dict(self) -> dict:
        """Convert to dictionary for backward compatibility."""
        return self._checks.copy()


V = StageValidators
