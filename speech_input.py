import torch

import decode
import preprocess
import speech_model

MODEL_PATH = "speech_crnn.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SpeechRecognizer:


    def __init__(self, model_path=MODEL_PATH, device=DEVICE):
        self.device = device
        self.model = speech_model.load_model(
            model_path, device=device, num_mel_bins=preprocess.N_MELS
        )

    @torch.no_grad()
    def transcribe_features(self, features):
        """Log-mel öznitelikten (n_mels, time) metin üretir."""
        feats = features.unsqueeze(0).unsqueeze(0).to(self.device)  # (1,1,n_mels,T)
        logits = self.model(feats)
        return decode.greedy_decode(logits)[0]

    def transcribe_file(self, path):
        """Bir ses dosyasını transkribe eder."""
        features = preprocess.preprocess_file(path)
        return self.transcribe_features(features)

    def transcribe_signal(self, signal, sample_rate):
        """Ham ses sinyalini transkribe eder."""
        features = preprocess.extract_features(signal, sample_rate)
        return self.transcribe_features(features)

    def transcribe_from_mic(self, duration=4.0):
        """Mikrofondan kaydedip transkribe eder."""
        import audio
        import record

        signal = record.record(duration)
        return self.transcribe_signal(signal, audio.SAMPLE_RATE)


if __name__ == "__main__":
    recognizer = SpeechRecognizer()
    print("Mikrofona konuşun...")
    print("Transkripsiyon:", recognizer.transcribe_from_mic())
