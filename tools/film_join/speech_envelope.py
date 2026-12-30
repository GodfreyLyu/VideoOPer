import numpy as np

from shared.sound import FULL_SCALE, SAMPLE_RATE

LOWEST_FREQUENCY = 800
HIGHEST_FREQUENCY = 3500
QUIET_ENERGY = (1e-3 * FULL_SCALE) ** 2


def keep_speech_band(samples):
    spectrum = np.fft.rfft(samples)
    frequencies = np.fft.rfftfreq(len(samples), 1 / SAMPLE_RATE)
    spectrum[(frequencies < LOWEST_FREQUENCY) | (frequencies > HIGHEST_FREQUENCY)] = 0
    return np.fft.irfft(spectrum, len(samples))


def mean_energy_around(samples, centers, half_window):
    totals = np.concatenate([[0], np.cumsum(samples**2)])
    first = np.clip(centers - half_window, 0, len(samples))
    end = np.clip(centers + half_window, 0, len(samples))
    return (totals[end] - totals[first]) / np.maximum(end - first, 1)


def sample_at_frame(frame, frame_rate):
    return np.round(np.asarray(frame) * SAMPLE_RATE / frame_rate).astype(int)


def speech_envelope(samples, frame_rate, first_frame, end_frame):
    half_window = round(SAMPLE_RATE / frame_rate)
    first_sample = max(0, sample_at_frame(first_frame, frame_rate) - half_window)
    piece = samples[first_sample : sample_at_frame(end_frame, frame_rate) + half_window]
    centers = sample_at_frame(np.arange(first_frame, end_frame), frame_rate) - first_sample
    energy = mean_energy_around(keep_speech_band(np.asarray(piece, float)), centers, half_window)
    return np.log(energy + QUIET_ENERGY)
