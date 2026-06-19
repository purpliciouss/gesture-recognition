"""
train_model.py
--------------
dataset.csv'i okur, k-NN modeli eğitir, model.pkl olarak kaydeder.

Kullanım:
  python train_model.py

Gereksinimler:
  pip install scikit-learn pandas
"""

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, accuracy_score

CSV_FILE  = "dataset.csv"
MODEL_FILE = "model.pkl"

print("=" * 50)
print("GESTURE MEME — Model Eğitimi")
print("=" * 50)

# ── Veriyi yükle ──────────────────────────────────────────────────────────────
print(f"\nDataset yükleniyor: {CSV_FILE}")
df = pd.read_csv(CSV_FILE)
print(f"Toplam satır: {len(df)}")
print(f"\nPoz dağılımı:\n{df['label'].value_counts()}\n")

X = df.drop("label", axis=1).values
y = df["label"].values

# ── Train / Test böl ──────────────────────────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Eğitim seti: {len(X_train)} örnek")
print(f"Test seti  : {len(X_test)} örnek\n")

# ── Ölçeklendirme ─────────────────────────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── k-NN modeli ───────────────────────────────────────────────────────────────
print("k-NN modeli eğitiliyor...")
knn = KNeighborsClassifier(n_neighbors=5, metric="euclidean", weights="distance")
knn.fit(X_train_scaled, y_train)

# ── Değerlendirme ─────────────────────────────────────────────────────────────
y_pred = knn.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print(f"\nTest doğruluğu: {acc * 100:.1f}%\n")
print("Sınıf bazlı rapor:")
print(classification_report(y_test, y_pred))

# ── Kaydet ────────────────────────────────────────────────────────────────────
with open(MODEL_FILE, "wb") as f:
    pickle.dump({"model": knn, "scaler": scaler}, f)

print(f"✓ Model kaydedildi: '{MODEL_FILE}'")
print("\nŞimdi 'python main.py' çalıştır!")
