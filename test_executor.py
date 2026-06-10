import sys


def run_pipeline():
    import test
    import train

    print("=== Eğitim başlıyor ===")
    train.train()
    print("=== Değerlendirme başlıyor ===")
    test.evaluate()


def run_transcribe(path):
    import speech_input

    recognizer = speech_input.SpeechRecognizer()
    print("Transkripsiyon:", recognizer.transcribe_file(path))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        run_transcribe(sys.argv[1])
    else:
        run_pipeline()
