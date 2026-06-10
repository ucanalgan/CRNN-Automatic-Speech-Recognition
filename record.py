import sounddevice as sd

import audio

DEFAULT_DURATION = 4.0


def record(duration=DEFAULT_DURATION, sample_rate=audio.SAMPLE_RATE):
    frames = int(duration * sample_rate)
    signal = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32")
    sd.wait()
    return signal.flatten()


def record_to_file(path, duration=DEFAULT_DURATION, sample_rate=audio.SAMPLE_RATE):
    signal = record(duration, sample_rate)
    audio.save_audio(path, signal, sample_rate)
    return path


if __name__ == "__main__":
    print("Kayıt başlıyor...")
    record_to_file("sample.wav")
    print("Kayıt tamamlandı: sample.wav")
