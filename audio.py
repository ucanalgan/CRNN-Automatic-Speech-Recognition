import numpy as np
import soundfile as sf

SAMPLE_RATE = 16000


def load_audio(path, sample_rate=SAMPLE_RATE):
    signal, sr = sf.read(path, dtype="float32")
    if signal.ndim > 1:
        signal = signal.mean(axis=1)
    if sr != sample_rate:
        signal = resample(signal, sr, sample_rate)
        sr = sample_rate
    return signal, sr


def save_audio(path, signal, sample_rate=SAMPLE_RATE):
    sf.write(path, signal, sample_rate)


def resample(signal, orig_sr, target_sr):
    if orig_sr == target_sr:
        return signal
    duration = len(signal) / orig_sr
    new_len = int(round(duration * target_sr))
    x_old = np.linspace(0.0, duration, num=len(signal), endpoint=False)
    x_new = np.linspace(0.0, duration, num=new_len, endpoint=False)
    return np.interp(x_new, x_old, signal).astype("float32")


def normalize(signal):
    peak = np.max(np.abs(signal))
    if peak == 0:
        return signal
    return signal / peak
