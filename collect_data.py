"""
collect_data.py
---------------
Kameranın karşısına geç, her poz için veri topla, dataset.csv'e kaydet.

Kullanım:
  python collect_data.py

Gereksinimler:
  pip install mediapipe opencv-python pandas
"""

import cv2
import mediapipe as mp
import pandas as pd
import os
import time

# ── Ayarlar ──────────────────────────────────────────────────────────────────
POSES = ["thinking", "neutral", "happy", "sticking_tongue", "scared", "flirty", "confused"]
SAMPLES_PER_POSE = 300   # Her poz için kaç örnek toplanacak
CSV_FILE = "dataset.csv"
COUNTDOWN = 3            # Poz değişimi arasında kaç saniye geri sayım
# ─────────────────────────────────────────────────────────────────────────────

mp_hands = mp.solutions.hands
mp_face  = mp.solutions.face_mesh
mp_draw  = mp.solutions.drawing_utils

hands    = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.5)
face     = mp_face.FaceMesh(max_num_faces=1, min_detection_confidence=0.6, min_tracking_confidence=0.5)

cap = cv2.VideoCapture(0)

# Kameranın hazır olmasını bekle
print("Kamera ısınıyor...")
for _ in range(30):
    cap.read()

all_rows = []

# Eğer önceden dataset varsa yükle (üstüne ekle)
if os.path.exists(CSV_FILE):
    existing = pd.read_csv(CSV_FILE)
    print(f"Mevcut dataset yüklendi: {len(existing)} satır")
else:
    existing = None

def extract_features(hand_results, face_results):
    """
    Her iki el (2x21x3 = 126) + yüz (468x3 = 1404) koordinatlarını
    düz bir vektöre çevirir. Eksik el/yüz için sıfır doldurur.
    """
    features = []

    # — El koordinatları (sol + sağ, her biri 21 nokta x,y,z)
    hands_data = {0: [0.0] * 63, 1: [0.0] * 63}  # 0=sol, 1=sağ
    if hand_results.multi_hand_landmarks:
        for i, (lm, handedness) in enumerate(
            zip(hand_results.multi_hand_landmarks, hand_results.multi_handedness)
        ):
            if i >= 2:
                break
            idx = 0 if handedness.classification[0].label == "Left" else 1
            coords = []
            for point in lm.landmark:
                coords += [point.x, point.y, point.z]
            hands_data[idx] = coords

    features += hands_data[0] + hands_data[1]   # 126 değer

    # — Yüz koordinatları (468 nokta x,y,z = 1404 değer)
    if face_results.multi_face_landmarks:
        lm = face_results.multi_face_landmarks[0]
        for point in lm.landmark:
            features += [point.x, point.y, point.z]
    else:
        features += [0.0] * (468 * 3)

    return features   # toplam 1530 değer

print("=" * 50)
print("GESTURE MEME — Veri Toplama Aracı")
print("=" * 50)
print(f"Toplanacak pozlar: {POSES}")
print(f"Her poz için örnek: {SAMPLES_PER_POSE}")
print()

for pose_name in POSES:
    print(f"\n>>> POZ: {pose_name.upper()}")
    print(f"  {COUNTDOWN} saniye içinde hazır ol...")

    # Geri sayım — ekranda göster
    start = time.time()
    while time.time() - start < COUNTDOWN:
        ret, frame = cap.read()
        if not ret:
            print("  UYARI: Kameradan görüntü gelmiyor!")
            time.sleep(0.1)
            continue
        frame = cv2.flip(frame, 1)
        remaining = int(COUNTDOWN - (time.time() - start)) + 1
        cv2.putText(frame, f"Hazirlan: {pose_name}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 200, 255), 3)
        cv2.putText(frame, str(remaining), (frame.shape[1]//2 - 20, frame.shape[0]//2),
                    cv2.FONT_HERSHEY_SIMPLEX, 4, (0, 0, 255), 6)
        cv2.imshow("Veri Toplama", frame)
        cv2.waitKey(1)

    # Örnekleri topla
    count = 0
    print(f"  Veri toplanıyor... ({SAMPLES_PER_POSE} örnek)")

    while count < SAMPLES_PER_POSE:
        ret, frame = cap.read()
        if not ret:
            print("  UYARI: Frame alınamadı, tekrar deneniyor...")
            time.sleep(0.05)
            continue
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        hand_res = hands.process(rgb)
        face_res = face.process(rgb)

        features = extract_features(hand_res, face_res)

        # Yüz veya en az bir el görünmüyorsa sayma
        has_hand = hand_res.multi_hand_landmarks is not None
        has_face = face_res.multi_face_landmarks is not None

        # Her durumda kaydet (yüz veya el görünmese bile sıfır vektörle)
        all_rows.append([pose_name] + features)
        count += 1

        # Ekranda göster
        progress = int((count / SAMPLES_PER_POSE) * frame.shape[1])
        cv2.rectangle(frame, (0, frame.shape[0]-20), (progress, frame.shape[0]), (0, 255, 0), -1)
        cv2.putText(frame, f"{pose_name}  {count}/{SAMPLES_PER_POSE}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        if not has_face:
            cv2.putText(frame, "YUZ GORUNMUYOR!", (10, 90),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        cv2.imshow("Veri Toplama", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Kullanıcı çıktı.")
            break

    print(f"  ✓ {count} örnek toplandı.")

cap.release()
cv2.destroyAllWindows()

# CSV'e kaydet
print("\nDataset kaydediliyor...")
columns = ["label"]
for side in ["left", "right"]:
    for i in range(21):
        for axis in ["x", "y", "z"]:
            columns.append(f"hand_{side}_{i}_{axis}")
for i in range(468):
    for axis in ["x", "y", "z"]:
        columns.append(f"face_{i}_{axis}")

df_new = pd.DataFrame(all_rows, columns=columns)

if existing is not None:
    df_final = pd.concat([existing, df_new], ignore_index=True)
else:
    df_final = df_new

df_final.to_csv(CSV_FILE, index=False)
print(f"✓ '{CSV_FILE}' kaydedildi — toplam {len(df_final)} satır.")
print(f"\nPoz dağılımı:\n{df_final['label'].value_counts()}")
print("\nŞimdi 'python train_model.py' çalıştır!")