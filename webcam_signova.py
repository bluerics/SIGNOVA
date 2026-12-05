import json
from collections import deque
import cv2
import numpy as np
import tensorflow as tf
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

MODEL_PATH = "wlasl100_cnn_lstm_v2.keras"
LABELS_PATH = "wlasl100_labels.json"
LANDMARKER_PATH = "hand_landmarker.task"
NUM_FRAMES = 30
FEATURE_DIM = 126
PREDICT_EVERY_N_FRAMES = 5

model = tf.keras.models.load_model(MODEL_PATH)
with open(LABELS_PATH, "r") as f:
    label_map = {int(k): v for k, v in json.load(f).items()}

base_options = python.BaseOptions(model_asset_path=LANDMARKER_PATH)
options = vision.HandLandmarkerOptions(
    base_options=base_options,
    num_hands=2,
    min_hand_detection_confidence=0.3,
    min_hand_presence_confidence=0.3,
    running_mode=vision.RunningMode.IMAGE,
)
landmarker = vision.HandLandmarker.create_from_options(options)

def interpolate_hand(h):
    h = h.copy()
    valid = np.any(h != 0, axis=1)
    idx = np.where(valid)[0]
    if len(idx) >= 2:
        t_range = np.arange(idx[0], idx[-1] + 1)
        for c in range(h.shape[1]):
            h[idx[0]:idx[-1] + 1, c] = np.interp(t_range, idx, h[idx, c])
    return h

def hand_to_relative(h):
    pts = h.reshape(-1, 21, 3)
    present = np.any(pts != 0, axis=(1, 2), keepdims=True).astype(np.float32)
    wrist = pts[:, 0:1, :]
    rel = pts - wrist
    scale = np.linalg.norm(pts[:, 9:10, :] - wrist, axis=-1, keepdims=True) + 1e-6
    return ((rel / scale) * present).reshape(-1, 63)

def compute_velocity(h):
    vel = np.zeros_like(h)
    present = np.any(h != 0, axis=1)
    both_valid = present[1:] & present[:-1]
    vel[1:][both_valid] = h[1:][both_valid] - h[:-1][both_valid]
    return vel

def enrich_features(seq):
    left = interpolate_hand(seq[:, :63])
    right = interpolate_hand(seq[:, 63:])
    raw = np.concatenate([left, right], axis=1)
    rel = np.concatenate([hand_to_relative(left), hand_to_relative(right)], axis=1)
    vel = np.concatenate([compute_velocity(left), compute_velocity(right)], axis=1)
    return np.concatenate([raw, rel, vel], axis=1).astype(np.float32)

cap = cv2.VideoCapture(0)
buffer = deque(maxlen=NUM_FRAMES)
top_preds = []
frame_count = 0

print("Press 'C' to clear buffer, 'Q' to quit.")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h_img, w_img, _ = frame.shape
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_img)

    vec = np.zeros(FEATURE_DIM, dtype=np.float32)
    if result.hand_landmarks:
        for hand_lms, handedness in zip(result.hand_landmarks, result.handedness):
            coords = np.array([[lm.x, lm.y, lm.z] for lm in hand_lms], dtype=np.float32).flatten()
            if handedness[0].category_name == "Left":
                vec[:63] = coords
            else:
                vec[63:] = coords
            for lm in hand_lms:
                cx, cy = int(lm.x * w_img), int(lm.y * h_img)
                cv2.circle(frame, (cx, cy), 4, (0, 255, 0), -1)

    buffer.append(vec)
    frame_count += 1

    if len(buffer) == NUM_FRAMES and frame_count % PREDICT_EVERY_N_FRAMES == 0:
        raw_seq = np.array(buffer, dtype=np.float32)
        if np.any(raw_seq != 0):
            feat_seq = enrich_features(raw_seq)
            probs = model.predict(feat_seq[None, ...], verbose=0)[0]
            top_idxs = np.argsort(probs)[::-1][:3]
            top_preds = [(label_map[i], float(probs[i])) for i in top_idxs]
        else:
            top_preds = []

    cv2.rectangle(frame, (0, 0), (w_img, 115), (0, 0, 0), -1)
    status = f"Buffer: {len(buffer)}/{NUM_FRAMES} | Press C: Clear | Q: Quit"
    cv2.putText(frame, status, (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

    if top_preds:
        for i, (word, prob) in enumerate(top_preds):
            color = (0, 255, 0) if i == 0 else (255, 255, 255)
            cv2.putText(frame, f"{i+1}. {word}: {prob*100:.1f}%", (12, 55 + i * 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
    else:
        cv2.putText(frame, "Show hands to sign...", (12, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 180, 180), 2)

    cv2.imshow("SIGNOVA - WLASL100 Live", frame)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        break
    elif key == ord("c"):
        buffer.clear()
        top_preds = []

cap.release()
cv2.destroyAllWindows()
