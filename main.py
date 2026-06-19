"""
main.py
-------
model.pkl ile gerçek zamanlı poz tahmini yapar ve eşleşen meme'i gösterir.

Kullanım:
  python main.py

Gereksinimler:
  pip install mediapipe opencv-python pandas scikit-learn

Klasör yapısı:
  proje/
  ├── main.py
  ├── train_model.py
  ├── collect_data.py
  ├── model.pkl
  └── memes/
      ├── thinking.jpg
      ├── neutral.jpg
      ├── happy.jpg
      ├── sticking_tongue.jpg
      ├── scared.jpg
      ├── flirty.jpg
      └── confused.jpg
"""

import cv2
import mediapipe as mp
import pickle
import numpy as np
import os
from collections import deque, Counter

# ── Ayarlar ───────────────────────────────────────────────────────────────────
MODEL_FILE   = "model.pkl"
MEMES_FOLDER = "memes"          # Meme fotoğrafları bu klasörde olmalı
WINDOW_SIZE  = 15               # Son kaç kareye bakılacak
CONFIRM_MIN  = 10               # Bu kaç tanesi aynıysa onayla
MEME_WIDTH   = 400              # Meme gösterim genişliği (piksel)
# ─────────────────────────────────────────────────────────────────────────────

# ── Poz → Meme dosyası eşleştirmesi ─────────────────────────────────────────
# Kendi fotoğraflarını memes/ klasörüne bu isimlerle koy:
POSE_CONFIG = {
    "thinking":        {"emoji": "🤔", "label": "Düşünüyor..."},
    "neutral":         {"emoji": "😐", "label": "Nötr"},
    "happy":           {"emoji": "😄", "label": "Mutlu!"},
    "sticking_tongue": {"emoji": "😛", "label": "Dil çıkarıyor"},
    "scared":          {"emoji": "😱", "label": "Korktu!"},
    "flirty":          {"emoji": "😏", "label": "Flört"},
    "confused":        {"emoji": "😕", "label": "Kafası karışık"},
}
# ─────────────────────────────────────────────────────────────────────────────

# ── Model yükle ───────────────────────────────────────────────────────────────
print(f"Model yükleniyor: {MODEL_FILE}")
with open(MODEL_FILE, "rb") as f:
    data = pickle.load(f)
model  = data["model"]
scaler = data["scaler"]
print("✓ Model hazır.")

# ── Meme fotoğraflarını yükle ─────────────────────────────────────────────────
meme_images = {}
supported_ext = [".jpg", ".jpeg", ".png", ".webp"]

for pose in POSE_CONFIG:
    for ext in supported_ext:
        path = os.path.join(MEMES_FOLDER, pose + ext)
        if os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                h, w = img.shape[:2]
                new_h = int(h * MEME_WIDTH / w)
                meme_images[pose] = cv2.resize(img, (MEME_WIDTH, new_h))
                print(f"✓ Meme yüklendi: {path}")
            break
    else:
        print(f"⚠  Meme bulunamadı: memes/{pose}.jpg — placeholder kullanılacak")

# ── MediaPipe ─────────────────────────────────────────────────────────────────
mp_hands = mp.solutions.hands
mp_face  = mp.solutions.face_mesh
mp_draw  = mp.solutions.drawing_utils
mp_styles = mp.solutions.drawing_styles

hands = mp_hands.Hands(max_num_hands=2, min_detection_confidence=0.6, min_tracking_confidence=0.5)
face  = mp_face.FaceMesh(max_num_faces=1, min_detection_confidence=0.6, min_tracking_confidence=0.5)

def extract_features(hand_results, face_results):
    features = []
    hands_data = {0: [0.0] * 63, 1: [0.0] * 63}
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
    features += hands_data[0] + hands_data[1]

    if face_results.multi_face_landmarks:
        lm = face_results.multi_face_landmarks[0]
        for point in lm.landmark:
            features += [point.x, point.y, point.z]
    else:
        features += [0.0] * (468 * 3)
    return features

def draw_placeholder_meme(pose_name):
    """Meme fotoğrafı yoksa renkli placeholder oluştur."""
    cfg = POSE_CONFIG.get(pose_name, {})
    label = cfg.get("label", pose_name)
    ph = np.ones((200, MEME_WIDTH, 3), dtype=np.uint8) * 40
    cv2.putText(ph, label, (20, 100),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (100, 200, 255), 2)
    cv2.putText(ph, f"memes/{pose_name}.jpg", (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)
    return ph

# ── Ana döngü ─────────────────────────────────────────────────────────────────
cap = cv2.VideoCapture(0)
history = deque(maxlen=WINDOW_SIZE)
confirmed_pose = None
current_meme   = None

print("\nKamera açıldı. Çıkmak için 'q' bas.\n")

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    hand_res = hands.process(rgb)
    face_res = face.process(rgb)

    # — Landmark çiz
    if hand_res.multi_hand_landmarks:
        for lm in hand_res.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS,
                mp_styles.get_default_hand_landmarks_style(),
                mp_styles.get_default_hand_connections_style())

    if face_res.multi_face_landmarks:
        for lm in face_res.multi_face_landmarks:
            mp_draw.draw_landmarks(frame, lm,
                mp_face.FACEMESH_TESSELATION,
                landmark_drawing_spec=None,
                connection_drawing_spec=mp_styles.get_default_face_mesh_tesselation_style())

    # — Tahmin
    if face_res.multi_face_landmarks:
        features = extract_features(hand_res, face_res)
        features_scaled = scaler.transform([features])
        prediction = model.predict(features_scaled)[0]
        proba = model.predict_proba(features_scaled)[0]
        confidence = max(proba)
        history.append(prediction)
    else:
        history.append(None)
        confidence = 0
        prediction = None

    # — Onay: son WINDOW_SIZE kareden CONFIRM_MIN tanesi aynıysa kabul et
    if len(history) == WINDOW_SIZE:
        counts = Counter(h for h in history if h is not None)
        if counts and counts.most_common(1)[0][1] >= CONFIRM_MIN:
            new_pose = counts.most_common(1)[0][0]
            if new_pose != confirmed_pose:
                confirmed_pose = new_pose
                img = meme_images.get(confirmed_pose)
                current_meme = img if img is not None else draw_placeholder_meme(confirmed_pose) 
        elif not counts:
            confirmed_pose = None
            current_meme   = None

    # — UI: kamera üstüne bilgi yaz
    cam_h, cam_w = frame.shape[:2]

    if prediction:
        cv2.putText(frame, f"Anlık: {prediction} ({confidence:.0%})", (10, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (200, 200, 200), 2)

    if confirmed_pose:
        cfg = POSE_CONFIG.get(confirmed_pose, {})
        label = cfg.get("label", confirmed_pose)
        cv2.rectangle(frame, (0, cam_h - 50), (cam_w, cam_h), (0, 0, 0), -1)
        cv2.putText(frame, f"POZ: {label}", (10, cam_h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 150), 2)

    # — Sağ panelde meme göster
    if current_meme is not None:
        meme_h, meme_w = current_meme.shape[:2]
        total_w = cam_w + meme_w
        total_h = max(cam_h, meme_h)

        canvas = np.zeros((total_h, total_w, 3), dtype=np.uint8)
        canvas[:cam_h, :cam_w] = frame
        canvas[:meme_h, cam_w:cam_w + meme_w] = current_meme

        # Poz adını meme panelinin üstüne yaz
        cfg = POSE_CONFIG.get(confirmed_pose, {})
        cv2.putText(canvas, cfg.get("label", confirmed_pose),
                    (cam_w + 10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (100, 200, 255), 2)

        cv2.imshow("Gesture Meme Matcher", canvas)
    else:
        cv2.imshow("Gesture Meme Matcher", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("Çıkıldı.")
