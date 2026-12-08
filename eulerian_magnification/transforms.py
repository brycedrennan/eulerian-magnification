import numpy as np


def uint8_to_float(img):
    result = np.ndarray(shape=img.shape, dtype="float")
    result[:] = img * (1.0 / 255)
    return result


def float_to_uint8(img):
    return (np.clip(img, 0, 1) * 255).round().astype("uint8")


def float_to_int8(img):
    result = np.ndarray(shape=img.shape, dtype="uint8")
    result[:] = (img * 255) - 127
    return result


def temporal_bandpass_filter(
    data, fps, freq_min=0.833, freq_max=1, axis=0, amplification_factor=1
):
    """Keep only frequencies in [freq_min, freq_max] Hz along `axis` (ideal filter)."""
    n = data.shape[axis]
    fft = np.fft.rfft(data, axis=axis)
    frequencies = np.fft.rfftfreq(n, d=1.0 / fps)
    outside = (frequencies < freq_min) | (frequencies > freq_max)
    index = [slice(None)] * data.ndim
    index[axis] = outside
    fft[tuple(index)] = 0
    return np.fft.irfft(fft, n=n, axis=axis) * amplification_factor
