# SPDX-License-Identifier: Apache-2.0

import pytest

from fastvideo.configs.configs import PreprocessConfig
from fastvideo.utils import FlexibleArgumentParser


@pytest.mark.parametrize("use_equals", [False, True], ids=["space", "equals"])
def test_registered_preprocess_flags_accept_both_spellings(use_equals: bool):
    def flag_args(option: str, value: str) -> list[str]:
        return [f"{option}={value}"] if use_equals else [option, value]

    parser = PreprocessConfig.add_cli_args(FlexibleArgumentParser())
    parser.add_argument("--model-path")
    parser.add_argument("--preprocess.custom_value", dest="exact_value")
    parser.add_argument("--preprocess.custom-value", dest="dashed_value")
    sample_path = "sample_data=part_one"
    override_args = flag_args("--generator.engine.num_gpus", "2")

    model_args = flag_args("--model_path", sample_path)
    exact_args = flag_args("--preprocess.custom_value", sample_path)
    parsed, unknown = parser.parse_known_args(model_args + exact_args + override_args)
    assert parsed.model_path == sample_path
    assert parsed.exact_value == sample_path
    assert parsed.dashed_value is None
    assert unknown == override_args
    assert parsed._provided == {"model_path", "preprocess.custom_value", "generator.engine.num_gpus"}

    for dataset_type_arg, dataset_path_arg in (
        ("--preprocess.dataset-type", "--preprocess.dataset-path"),
        ("--preprocess.dataset_type", "--preprocess.dataset_path"),
    ):
        parsed = parser.parse_args(flag_args(dataset_type_arg, "merged") + flag_args(dataset_path_arg, sample_path))
        assert vars(parsed)["preprocess.dataset_type"] == "merged"
        assert vars(parsed)["preprocess.dataset_path"] == sample_path
        assert parsed._provided == {"preprocess.dataset_type", "preprocess.dataset_path"}
