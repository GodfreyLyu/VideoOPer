import wave

import numpy as np

SAMPLE_RATE = 48000
FULL_SCALE = 32768
LOUDEST_SAMPLE = 32767
SILENCE = 0.006


def write_stereo_wav(path, samples):
    with open(path, "xb") as file, wave.open(file, "wb") as sound:
        sound.setparams((2, 2, SAMPLE_RATE, 0, "NONE", ""))
        sound.writeframes(samples.astype("<i2").tobytes())


def audible_range(loudness):
    audible = np.where(loudness > SILENCE * FULL_SCALE)[0]
    return (audible[0] / SAMPLE_RATE, audible[-1] / SAMPLE_RATE) if len(audible) else None
