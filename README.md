# CRNN Automatic Speech Recognition

**CRNN (Convolutional Recurrent Neural Network) + CTC** mimarisiyle uçtan uca
konuşmadan-metne (speech-to-text) projesi. PyTorch ile yazılmıştır.

Ham ses → Log-Mel spektrogram → 2D CNN → BiLSTM → Linear → CTC → metin.

## Mimari

```
Ham Ses (.wav, 16 kHz)
        |
   Log-Mel Spektrogram        (preprocess.py)
        |
   2D CNN Öznitelik Çıkarıcı  (speech_model.py: conv1/conv2 + pool)
        |
   Reshape Köprüsü            (permute + flatten)
        |
   Derin BiLSTM Yığını        (speech_model.py: nn.LSTM bidirectional)
        |
   Linear Projeksiyon         (karakter logitleri)
        |
   CTC Decoder                (decode.py: greedy)
        |
   Metin ("hello world")
```

## Dosya Yapısı

| Dosya | Görevi |
|-------|--------|
| `audio.py` | Ses yükleme/kaydetme, mono'ya indirme, yeniden örnekleme, normalize |
| `text.py` | Karakter ↔ indeks sözlüğü, CTC encode/decode (blank dahil) |
| `preprocess.py` | Log-Mel öznitelik çıkarma, `SpeechDataset`, batch `collate` |
| `speech_model.py` | `SpeechCRNN` modeli (2D CNN + BiLSTM + Linear), kaydet/yükle |
| `decode.py` | CTC greedy çözümleme |
| `train.py` | CTC loss ile eğitim |
| `test.py` | Test setinde değerlendirme (ortalama CER) |
| `speech_input.py` | Eğitilmiş modelle inference (dosya / mikrofon) |
| `record.py` | Mikrofondan ses kaydı |
| `test_executor.py` | Uçtan uca pipeline ve tek dosya transkripsiyon yürütücü |

## Kurulum

```bash
pip install -r requirements.txt
```

## Veri Seti Yapısı

Transkripsiyon için `metadata.csv` formatı kullanılır (`wav_path,transcript`):

```
data/
  metadata.csv
  clips/
    0001.wav
    0002.wav
```

`metadata.csv` örneği:

```
clips/0001.wav,hello world
clips/0002.wav,how are you
```

Test seti aynı yapıda `data_test/` altında bulunur.

## Kullanım

```bash
python train.py                    # modeli eğit
python test.py                     # test setinde değerlendir (CER)
python test_executor.py            # eğitim + değerlendirme (uçtan uca)
python test_executor.py ses.wav    # tek dosyayı transkribe et
python speech_input.py             # mikrofondan canlı transkripsiyon
```
