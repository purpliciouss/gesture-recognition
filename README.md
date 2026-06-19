# Gesture Meme Matcher 🎭

Yüz ve el hareketlerini gerçek zamanlı tanıyıp eşleşen meme'i gösteren Python projesi.

## Kurulum

```bash
pip install mediapipe opencv-python pandas scikit-learn
```

## Kullanım — 3 adım

### 1. Veri Topla
```bash
python collect_data.py
```
- Her poz için kameranın karşısına geç
- Geri sayım biter bitmez pozu yap, sabit tut
- Her poz için 200 örnek toplanır → `dataset.csv` oluşur

**Pozlar:** thinking, neutral, happy, sticking_tongue, scared, flirty, confused

### 2. Modeli Eğit
```bash
python train_model.py
```
- `dataset.csv` okunur, k-NN modeli eğitilir
- Test doğruluğu ekrana yazdırılır
- `model.pkl` oluşur

### 3. Çalıştır
```bash
python main.py
```
- Kamera açılır, gerçek zamanlı poz tahmini başlar
- Çıkmak için `q`

## Meme Fotoğrafları

`memes/` klasörü oluştur ve içine şu isimlerle fotoğraf koy:

```
memes/
├── thinking.jpg
├── neutral.jpg
├── happy.jpg
├── sticking_tongue.jpg
├── scared.jpg
├── flirty.jpg
└── confused.jpg
```

JPG, PNG veya WEBP formatı desteklenir.

## Klasör Yapısı

```
proje/
├── collect_data.py
├── train_model.py
├── main.py
├── dataset.csv        ← veri toplandıktan sonra oluşur
├── model.pkl          ← eğitimden sonra oluşur
└── memes/
    └── *.jpg
```

## İpuçları

- **Daha iyi doğruluk için:** Her poz için farklı ışık koşullarında, farklı açılardan veri topla
- **Yavaş tanıma:** `CONFIRM_MIN` değerini düşür (main.py içinde)
- **Yanlış tanıma:** `SAMPLES_PER_POSE` değerini artır, daha fazla veri topla
- **Yeni poz eklemek:** `collect_data.py` içindeki `POSES` listesine ekle, `main.py`'deki `POSE_CONFIG`'a da ekle, tekrar eğit
