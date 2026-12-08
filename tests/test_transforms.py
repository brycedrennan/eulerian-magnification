import numpy as np

from eulerian_magnification.base import show_frequencies
from eulerian_magnification.io import (
    _load_video,
    load_image,
    load_video_float,
    play_vid_data,
)
from eulerian_magnification.transforms import (
    float_to_uint8,
    temporal_bandpass_filter,
    uint8_to_float,
)
from tests.base import DISPLAY_RESULTS

from .base import TEST_IMAGE_NAME, TEST_VIDEO_NAME, get_test_media_filepath


def test_uint8_to_float_and_back():
    img = load_image(get_test_media_filepath(TEST_IMAGE_NAME))
    img_float = uint8_to_float(img)
    img_uint8 = float_to_uint8(img_float)
    img_diff = img - img_uint8

    assert img_diff.max() <= 1


def test_uint8_to_float_and_back_for_video():
    vid_data, _fps = _load_video(get_test_media_filepath(TEST_VIDEO_NAME))
    vid_float = uint8_to_float(vid_data)
    vid_unit8 = float_to_uint8(vid_float)
    vid_diff = vid_data - vid_unit8

    if DISPLAY_RESULTS:
        play_vid_data(vid_float)

    assert vid_diff.max() <= 1
    del vid_float


def test_fourier_transform_video():
    vid_data, fps = load_video_float(get_test_media_filepath(TEST_VIDEO_NAME))
    if DISPLAY_RESULTS:
        show_frequencies(vid_data, fps)


def test_bandpass_keeps_only_requested_band():
    fps, n = 30, 300
    t = np.arange(n) / fps
    keep = np.sin(2 * np.pi * 1.0 * t)
    drop = np.sin(2 * np.pi * 5.0 * t) + 0.5
    data = np.stack([keep + drop, 2 * (keep + drop)], axis=1)

    out = temporal_bandpass_filter(
        data, fps, freq_min=0.8, freq_max=1.2, amplification_factor=3
    )

    np.testing.assert_allclose(out[:, 0], 3 * keep, atol=1e-9)
    np.testing.assert_allclose(out[:, 1], 6 * keep, atol=1e-9)


def test_float_to_uint8_clips():
    img = np.array([-0.5, 0.0, 0.5, 1.0, 1.7])
    assert float_to_uint8(img).tolist() == [0, 0, 128, 255, 255]
