import numpy as np

from color_match.color_masks import accent_mask, skin_mask, skin_mask_in_box
from color_match.color_space import join_luma_chroma, protect_highlights, split_luma_chroma, turn_hue

BRIGHTENS_HIGHLIGHTS = 1.06


def blend_halves(halves, item, progress):
    second_share = float(np.clip((progress - 0.25) / 0.5, 0, 1))
    first, second = [np.array(half[item], np.float32) for half in halves]
    return first * (1 - second_share) + second * second_share


def both_halves_have(halves, item):
    return all(half.get(item) for half in halves)


def finish_picture(luma, blue_difference, red_difference):
    return np.clip(join_luma_chroma(luma, blue_difference, red_difference), 0, 1).astype(np.float32)


def match_room_light(picture, gain):
    picture = picture * gain
    return protect_highlights(picture) if gain.max() > BRIGHTENS_HIGHLIGHTS else picture


def match_accent(blue_difference, red_difference, accent, degrees, saturation):
    mask = accent_mask(blue_difference, red_difference, accent)
    return turn_hue(blue_difference, red_difference, degrees * mask, 1 + (saturation - 1) * mask)


def match_clip_colors(picture, progress, halves, settings):
    picture = match_room_light(picture, blend_halves(halves, "room", progress))
    luma, blue, red = split_luma_chroma(picture)
    if both_halves_have(halves, "accent"):
        blue, red = match_accent(blue, red, settings["accent"], *blend_halves(halves, "accent", progress))
    if both_halves_have(halves, "skin"):
        gain = 1 + (blend_halves(halves, "skin", progress)[0] - 1) * skin_mask(luma, blue, red)
        luma, blue, red = luma * gain, blue * gain, red * gain
    return finish_picture(luma, blue, red)


def grade_other_scene(picture, tone):
    luma, blue, red = split_luma_chroma(picture)
    new_luma = np.power(np.clip(luma, 0, 1), tone.get("gamma", 1))
    gain = new_luma / np.maximum(luma, 1e-4)
    skin = skin_mask(luma, blue, red)
    if tone.get("box"):
        skin = np.maximum(skin, skin_mask_in_box(luma, blue, red, tone["box"]))
    blue, red = turn_hue(blue, red, tone.get("skin_hue", 0) * skin, 1)
    return finish_picture(new_luma, blue * gain, red * gain)
