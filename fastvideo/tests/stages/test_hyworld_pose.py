# SPDX-License-Identifier: Apache-2.0
import torch

from fastvideo.models.dits.hyworld.pose import pose_string_to_json, pose_to_input


def test_whole_number_intrinsics_match_decimals():
    # JSON parses 1000 as an int, which must not truncate the normalized values.
    whole = [[1000, 0, 960], [0, 1000, 540], [0, 0, 1]]
    decimal = [[float(value) for value in row] for row in whole]

    _, whole_intrinsics, _ = pose_to_input(pose_string_to_json("w-3", intrinsic=whole), latent_num=4)
    _, decimal_intrinsics, _ = pose_to_input(pose_string_to_json("w-3", intrinsic=decimal), latent_num=4)

    expected = torch.tensor([[1000 / 1920, 0, 0.5], [0, 1000 / 1080, 0.5], [0, 0, 1]], dtype=torch.float64)
    torch.testing.assert_close(decimal_intrinsics[0], expected)
    torch.testing.assert_close(whole_intrinsics, decimal_intrinsics)
