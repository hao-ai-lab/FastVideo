# HY-WorldPlay/hyvideo/utils/data_utils.py

# Licensed under the TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5/blob/main/LICENSE
#
# Unless and only to the extent required by applicable law, the Tencent Hunyuan works and any
# output and results therefrom are provided "AS IS" without any express or implied warranties of
# any kind including any warranties of title, merchantability, noninfringement, course of dealing,
# usage of trade, or fitness for a particular purpose. You are solely responsible for determining the
# appropriateness of using, reproducing, modifying, performing, displaying or distributing any of
# the Tencent Hunyuan works or outputs and assume any and all risks associated with your or a
# third party's use or distribution of any of the Tencent Hunyuan works or outputs and your exercise
# of rights and permissions under this agreement.
# See the License for the specific language governing permissions and limitations under the License.

import numpy as np
from PIL import Image


def resize_and_center_crop(image, target_width, target_height):
    if target_height == image.shape[0] and target_width == image.shape[1]:
        return image

    pil_image = Image.fromarray(image)
    scale_factor = max(target_width / pil_image.width, target_height / pil_image.height)
    resized_width = int(round(pil_image.width * scale_factor))
    resized_height = int(round(pil_image.height * scale_factor))
    resized_image = pil_image.resize((resized_width, resized_height), Image.LANCZOS)
    left, top = (resized_width - target_width) / 2, (resized_height - target_height) / 2
    right, bottom = (resized_width + target_width) / 2, (resized_height + target_height) / 2
    return np.array(resized_image.crop((left, top, right, bottom)))


def get_closest_ratio(height: float, width: float, ratios: list, buckets: list):
    """Return the bucket (from `generate_crop_size_list`) closest to height / width, and its ratio."""
    ratios_array = np.array(ratios)
    closest_ratio_id = np.abs(ratios_array - float(height) / float(width)).argmin()
    return buckets[closest_ratio_id], ratios_array[closest_ratio_id]


def generate_crop_size_list(base_size=256, patch_size=16, max_ratio=4.0):
    num_patches = round((base_size / patch_size)**2)
    assert max_ratio >= 1.0
    crop_size_list = []
    wp, hp = num_patches, 1
    while wp > 0:
        if max(wp, hp) / min(wp, hp) <= max_ratio:
            crop_size_list.append((wp * patch_size, hp * patch_size))
        if (hp + 1) * wp <= num_patches:
            hp += 1
        else:
            wp -= 1
    return crop_size_list
