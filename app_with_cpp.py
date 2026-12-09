# SignBridge - Flask 서버 (C++ 카메라 연동 버전)
# C++ camera_server.cpp 에서 프레임 받아서 AI 처리

from flask import Flask, jsonify, request, send_from_directory
import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import pickle, json, time, base64, os, sys
import socket
import threading
import struct
from collections import deque, Counter

app = Flask(__name__)

# ── 경로 설정 ──────────────────────────────
ROOT_DIR  = os.path.dirname(os.path.abspath(__file__))
BASE      = os.path.join(ROOT_DIR, "model")
IMAGE_DIR = os.path.join(ROOT_DIR, "image")

GOOGLE_MODEL = os.path.join(BASE, "gesture_recognizer.task")
CPP_PORT     = 9999   # C++ 카메라 서버 포트

# ── 전역 변수 (C++에서 받은 최신 프레임) ──
latest_frame = None
frame_lock   = threading.Lock()
cpp_connected = False

# ── C++ 프레임 수신 서버 ──────────────────
def recv_exact(conn, n):
    data = b""
    while len(data) < n:
        chunk = conn.recv(n - len(data))
        if not chunk:
            return None
        data += chunk
    return data

def cpp_receiver():
    """C++ 카메라 서버에서 프레임 수신하는 스레드"""
    global latest_frame, cpp_connected

    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", CPP_PORT))
    server.listen(1)
    print(f"[C++ 수신 서버] 포트 {CPP_PORT}에서 대기 중...")

    while True:
        try:
            conn, addr = server.accept()
            cpp_connected = True
            print(f"[C++ 연결] {addr} 연결됨!")

            while True:
                # 4바이트 크기 수신
                size_data = recv_exact(conn, 4)
                if not size_data:
                    break
                size = struct.unpack("!I", size_data)[0]

                # 프레임 데이터 수신
                frame_data = recv_exact(conn, size)
                if not frame_data:
                    break

                # JPEG 디코딩
                np_arr = np.frombuffer(frame_data, np.uint8)
                frame  = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

                if frame is not None:
                    with frame_lock:
                        latest_frame = frame.copy()

            conn.close()
            cpp_connected = False
            print("[C++ 연결] 연결 끊김")
        except Exception as e:
            print(f"[C++ 수신 오류] {e}")

# C++ 수신 스레드 시작
threading.Thread(target=cpp_receiver, daemon=True).start()

# ── MediaPipe 초기화 ──────────────────────
base_options = python.BaseOptions(model_asset_path=GOOGLE_MODEL)
recognizer = vision.GestureRecognizer.create_from_options(
    vision.GestureRecognizerOptions(base_options=base_options, num_hands=2))
print("✅ MediaPipe 로드 완료!")

# ── 숫자 모델 로드 (벡터+각도 55차원 지원) ───────────────
import torch
import torch.nn as nn

NUM_MODEL_PATH = os.path.join(BASE, "mynum_model.pth")
NUM_INPUT_DIM = 55
NUM_FEATURE_TYPE = "vector_angle_2d"

class NumLSTMVectorAngle(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        self.lstm1 = nn.LSTM(input_dim, 128, batch_first=True)
        self.drop1 = nn.Dropout(0.3)
        self.lstm2 = nn.LSTM(128, 64, batch_first=True)
        self.drop2 = nn.Dropout(0.3)
        self.fc1 = nn.Linear(64, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, num_classes)
    def forward(self, x):
        x, _ = self.lstm1(x)
        x = self.drop1(x)
        x, _ = self.lstm2(x)
        x = self.drop2(x[:, -1, :])
        x = self.relu(self.fc1(x))
        return self.fc2(x)

class NumLSTMOld(nn.Module):
    def __init__(self, num_classes, input_dim=126):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.lstm = nn.LSTM(
            input_size=input_dim, hidden_size=256,
            num_layers=3, batch_first=True,
            dropout=0.3, bidirectional=True,
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(256*2, 256),
            nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )
    def forward(self, x):
        x, _ = self.lstm(self.input_norm(x))
        x = x[:, x.size(1)//2, :]
        return self.classifier(x)

BONE_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
]

ANGLE_PAIRS = [
    (0,1),(1,2),(2,3),
    (4,5),(5,6),(6,7),
    (8,9),(9,10),(10,11),
    (12,13),(13,14),(14,15),
    (16,17),(17,18),(18,19),
]

def extract_vector_angle_features(hand_landmarks):
    """MediaPipe 한 손 랜드마크를 55차원 방향벡터+각도 특징으로 변환한다. (2D x,y)"""
    points = np.array([[lm.x, lm.y] for lm in hand_landmarks], dtype=np.float32)
    bone_vectors = np.array(
        [points[child] - points[parent] for parent, child in BONE_CONNECTIONS],
        dtype=np.float32,
    )
    lengths = np.linalg.norm(bone_vectors, axis=1, keepdims=True)
    unit_vectors = bone_vectors / np.maximum(lengths, 1e-6)

    angles = []
    for first_idx, second_idx in ANGLE_PAIRS:
        v1 = unit_vectors[first_idx]
        v2 = unit_vectors[second_idx]
        dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
        angles.append(np.arccos(dot) / np.pi)

    return np.concatenate([unit_vectors.flatten(), np.array(angles, dtype=np.float32)]).astype(np.float32)

def extract_vector_angle_3d_features(hand_landmarks):
    """MediaPipe 한 손 랜드마크를 75차원 방향벡터+각도 특징으로 변환한다. (3D x,y,z)
    구성: 20개 뼈 단위벡터 × 3(xyz) = 60 + 15개 관절각도 = 75차원
    """
    points = np.array([[lm.x, lm.y, lm.z] for lm in hand_landmarks], dtype=np.float32)
    bone_vectors = np.array(
        [points[child] - points[parent] for parent, child in BONE_CONNECTIONS],
        dtype=np.float32,
    )
    lengths = np.linalg.norm(bone_vectors, axis=1, keepdims=True)
    unit_vectors = bone_vectors / np.maximum(lengths, 1e-6)

    angles = []
    for first_idx, second_idx in ANGLE_PAIRS:
        v1 = unit_vectors[first_idx]
        v2 = unit_vectors[second_idx]
        dot = np.clip(np.dot(v1, v2), -1.0, 1.0)
        angles.append(np.arccos(dot) / np.pi)

    return np.concatenate([unit_vectors.flatten(), np.array(angles, dtype=np.float32)]).astype(np.float32)

try:
    num_ckpt = torch.load(NUM_MODEL_PATH, map_location="cpu", weights_only=False)
    NUM_CLASSES = [str(c) for c in num_ckpt.get("le_classes", num_ckpt.get("classes", []))]
    NUM_FEATURE_TYPE = num_ckpt.get("feature_type", "old_126")
    NUM_INPUT_DIM = int(num_ckpt.get("feature_dim", 55 if NUM_FEATURE_TYPE == "vector_angle_2d" else 126))

    if NUM_FEATURE_TYPE == "vector_angle_2d" or NUM_INPUT_DIM == 55:
        num_model = NumLSTMVectorAngle(NUM_INPUT_DIM, len(NUM_CLASSES))
    else:
        num_model = NumLSTMOld(len(NUM_CLASSES), NUM_INPUT_DIM)

    num_model.load_state_dict(num_ckpt["model"])
    num_model.eval()
    NUM_OK = True
    print(f"✅ 숫자 모델 로드 완료! 클래스: {NUM_CLASSES}, 특징: {NUM_FEATURE_TYPE}, 입력 차원: {NUM_INPUT_DIM}")
except Exception as e:
    NUM_OK = False
    NUM_CLASSES = []
    NUM_INPUT_DIM = 55
    NUM_FEATURE_TYPE = "vector_angle_2d"
    print(f"⚠️ 숫자 모델 로드 실패: {e}")


# ── 한글 자모 모델 로드 (오른손 75차원, kor_model_signbridge) ─────────────────
HANGUL_MODEL_PATH = os.path.join(BASE, "kor_model_signbridge.pth")
HANGUL_INPUT_DIM = 75
HANGUL_FEATURE_TYPE = "vector_angle_2d"
PALM_FACING_Z_SIGN = -1.0
PALM_NORMAL_MIN_Z = 0.002

try:
    hangul_ckpt = torch.load(HANGUL_MODEL_PATH, map_location="cpu", weights_only=False)
    HANGUL_CLASSES = [str(c) for c in hangul_ckpt.get("le_classes", hangul_ckpt.get("classes", []))]
    HANGUL_FEATURE_TYPE = hangul_ckpt.get("feature_type", "vector_angle_2d")
    HANGUL_INPUT_DIM = int(hangul_ckpt.get("feature_dim", 75))
    hangul_model = NumLSTMVectorAngle(HANGUL_INPUT_DIM, len(HANGUL_CLASSES))
    hangul_model.load_state_dict(hangul_ckpt["model"])
    hangul_model.eval()
    HANGUL_OK = True
    print(f"✅ 한글 자모 모델 로드 완료! 클래스: {HANGUL_CLASSES}, 입력 차원: {HANGUL_INPUT_DIM}")
except Exception as e:
    HANGUL_OK = False
    HANGUL_CLASSES = []
    print(f"⚠️ 한글 자모 모델 로드 실패: {e}")
# ── 제스처 매핑 ──────────────────────────
GESTURE_KO = {
    "None":"인식된 수어가 없습니다","Closed_Fist":"주먹","Open_Palm":"손바닥",
    "Pointing_Up":"위로","Thumb_Up":"좋아요","Thumb_Down":"싫어요",
    "Victory":"브이","ILoveYou":"사랑해요",
}
GESTURE_EN = {
    "None":"No sign recognized","Closed_Fist":"Fist","Open_Palm":"Open Palm",
    "Pointing_Up":"Point Up","Thumb_Up":"Good","Thumb_Down":"Bad",
    "Victory":"Victory","ILoveYou":"I Love You",
}
GESTURE_JA = {
    "None":"認識された手話がありません","Closed_Fist":"拳","Open_Palm":"手のひら",
    "Pointing_Up":"上","Thumb_Up":"いいね","Thumb_Down":"嫌い",
    "Victory":"V","ILoveYou":"愛してる",
}
GESTURE_ZH = {
    "None":"未识别到手语","Closed_Fist":"拳头","Open_Palm":"手掌",
    "Pointing_Up":"向上","Thumb_Up":"好","Thumb_Down":"不好",
    "Victory":"V","ILoveYou":"我爱你",
}
GESTURE_TRANS = {
    "Closed_Fist": {"en":"Fist",       "ja":"拳",       "zh":"拳头"},
    "Open_Palm":   {"en":"Open Palm",  "ja":"手のひら", "zh":"手掌"},
    "Pointing_Up": {"en":"Point Up",   "ja":"上",       "zh":"向上"},
    "Thumb_Up":    {"en":"Good",       "ja":"いいね",   "zh":"好"},
    "Thumb_Down":  {"en":"Bad",        "ja":"嫌い",     "zh":"不好"},
    "Victory":     {"en":"Victory",    "ja":"ピース",   "zh":"胜利"},
    "ILoveYou":    {"en":"I Love You", "ja":"愛してる", "zh":"我爱你"},
}

NUMBER_WORDS = {
    "0": {"ko": "영", "en": "zero", "ja": "ゼロ", "zh": "零"},
    "1": {"ko": "하나", "en": "one", "ja": "一", "zh": "一"},
    "2": {"ko": "둘", "en": "two", "ja": "二", "zh": "二"},
    "3": {"ko": "셋", "en": "three", "ja": "三", "zh": "三"},
    "4": {"ko": "넷", "en": "four", "ja": "四", "zh": "四"},
    "5": {"ko": "다섯", "en": "five", "ja": "五", "zh": "五"},
    "6": {"ko": "여섯", "en": "six", "ja": "六", "zh": "六"},
    "7": {"ko": "일곱", "en": "seven", "ja": "七", "zh": "七"},
    "8": {"ko": "여덟", "en": "eight", "ja": "八", "zh": "八"},
    "9": {"ko": "아홉", "en": "nine", "ja": "九", "zh": "九"},
}
# 손 연결선
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),(0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),(0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),(5,9),(9,13),(13,17)
]

state = {
    "gesture": "None", "gesture_conf": 0.0,
    "num": "", "num_conf": 0.0,
    "hangul": "", "hangul_conf": 0.0,
    "history": [],
    "last_record": None,
    "google_buffer": deque(maxlen=5),
    "num_seq": deque(maxlen=30),
    "num_buffer": deque(maxlen=6),
    "hangul_seq": deque(maxlen=30),
    "hangul_buffer": deque(maxlen=6),
    "jamo_buffer": [],
    "last_command_time": 0.0,
    "hangul_reference_image": "",
    "orientation_jamo_buffer": deque(maxlen=5),
    "active_two_hand_command": "",
}

def stable(buf, val):
    buf.append(val)
    return Counter(buf).most_common(1)[0][0]

def add_history(kind, code, labels, conf=None):
    """확정된 인식 결과를 시간과 함께 기록한다. conf는 0~1 신뢰도(없으면 None)."""
    if not code or code == "None":
        return
    record_key = f"{kind}:{code}"
    if state.get("last_record") == record_key:
        return
    item = {"time": time.strftime("%H:%M"), "kind": kind, "code": code, "conf": conf}
    item.update(labels)
    state["history"].insert(0, item)
    state["history"] = state["history"][:20]
    state["last_record"] = record_key

CHO_LIST = ["ㄱ","ㄲ","ㄴ","ㄷ","ㄸ","ㄹ","ㅁ","ㅂ","ㅃ","ㅅ","ㅆ","ㅇ","ㅈ","ㅉ","ㅊ","ㅋ","ㅌ","ㅍ","ㅎ"]
JUNG_LIST = ["ㅏ","ㅐ","ㅑ","ㅒ","ㅓ","ㅔ","ㅕ","ㅖ","ㅗ","ㅘ","ㅙ","ㅚ","ㅛ","ㅜ","ㅝ","ㅞ","ㅟ","ㅠ","ㅡ","ㅢ","ㅣ"]
JONG_LIST = ["", "ㄱ","ㄲ","ㄳ","ㄴ","ㄵ","ㄶ","ㄷ","ㄹ","ㄺ","ㄻ","ㄼ","ㄽ","ㄾ","ㄿ","ㅀ","ㅁ","ㅂ","ㅄ","ㅅ","ㅆ","ㅇ","ㅈ","ㅊ","ㅋ","ㅌ","ㅍ","ㅎ"]
CHO_SET = set(CHO_LIST)
JUNG_SET = set(JUNG_LIST)
JONG_SET = set(JONG_LIST[1:])

def compose_hangul_jamos(jamos):
    """자모 리스트를 가능한 만큼 한글 음절로 조합한다. 예: ㅎㅏㅇㅣ -> 하이"""
    result = []
    i = 0
    while i < len(jamos):
        if i + 1 < len(jamos) and jamos[i] in CHO_SET and jamos[i + 1] in JUNG_SET:
            cho = CHO_LIST.index(jamos[i])
            jung = JUNG_LIST.index(jamos[i + 1])
            jong = 0
            step = 2
            if i + 2 < len(jamos) and jamos[i + 2] in JONG_SET:
                next_is_syllable = i + 3 < len(jamos) and jamos[i + 3] in JUNG_SET
                if not next_is_syllable:
                    jong = JONG_LIST.index(jamos[i + 2])
                    step = 3
            result.append(chr(0xAC00 + (cho * 21 + jung) * 28 + jong))
            i += step
        else:
            result.append(jamos[i])
            i += 1
    return "".join(result)

def split_hands_by_label(result):
    """MediaPipe handedness 기준으로 오른손/왼손 랜드마크를 나눈다."""
    hands = result.hand_landmarks or []
    if len(hands) == 1:
        # 한 손만 감지되면 절대로 양손 명령으로 처리하지 않는다.
        return hands[0], None

    right_hand = None
    left_hand = None
    handedness = getattr(result, "handedness", []) or []
    for idx, hand in enumerate(hands):
        label = ""
        if idx < len(handedness) and handedness[idx]:
            label = handedness[idx][0].category_name
        if label == "Right":
            right_hand = hand
        elif label == "Left":
            left_hand = hand

    # 두 손 중 한쪽의 방향 라벨이 누락된 경우, 다른 손을 보완한다.
    if right_hand is None and left_hand is not None:
        right_hand = next((hand for hand in hands if hand is not left_hand), None)
    if left_hand is None and right_hand is not None:
        left_hand = next((hand for hand in hands if hand is not right_hand), None)
    return right_hand, left_hand
def count_open_fingers(hand):
    """검지~새끼손가락이 펴진 개수를 단순 규칙으로 계산한다."""
    finger_pairs = [(8, 6), (12, 10), (16, 14), (20, 18)]
    return sum(1 for tip, pip in finger_pairs if hand[tip].y < hand[pip].y)

def get_hand_label(result, target_hand):
    """대상 랜드마크의 MediaPipe 손 방향 라벨을 찾는다."""
    for index, hand in enumerate(result.hand_landmarks or []):
        if hand is target_hand:
            handedness = getattr(result, "handedness", []) or []
            if index < len(handedness) and handedness[index]:
                return handedness[index][0].category_name
    return ""

def is_finger_extended(hand, tip_index, pip_index):
    wrist = np.array([hand[0].x, hand[0].y, hand[0].z], dtype=np.float32)
    tip = np.array([hand[tip_index].x, hand[tip_index].y, hand[tip_index].z], dtype=np.float32)
    pip = np.array([hand[pip_index].x, hand[pip_index].y, hand[pip_index].z], dtype=np.float32)
    return np.linalg.norm(tip - wrist) > np.linalg.norm(pip - wrist) * 1.12

def is_palm_facing_camera(hand, hand_label):
    wrist = np.array([hand[0].x, hand[0].y, hand[0].z], dtype=np.float32)
    index_base = np.array([hand[5].x, hand[5].y, hand[5].z], dtype=np.float32)
    pinky_base = np.array([hand[17].x, hand[17].y, hand[17].z], dtype=np.float32)
    normal_z = float(np.cross(index_base - wrist, pinky_base - wrist)[2])
    hand_sign = -1.0 if hand_label == "Left" else 1.0
    facing_score = normal_z * hand_sign * PALM_FACING_Z_SIGN
    if abs(facing_score) < PALM_NORMAL_MIN_Z:
        return None
    return facing_score > 0.0

def detect_orientation_jamo(hand, hand_label):
    """같은 손가락 모양을 손바닥 방향으로 한글 자모로 구분한다."""
    if hand is None:
        return ""

    palm_facing = is_palm_facing_camera(hand, hand_label)
    if palm_facing is None:
        return ""

    index_extended = is_finger_extended(hand, 8, 6)
    middle_extended = is_finger_extended(hand, 12, 10)
    ring_extended = is_finger_extended(hand, 16, 14)
    pinky_extended = is_finger_extended(hand, 20, 18)
    index_direction = np.array([hand[8].x - hand[5].x, hand[8].y - hand[5].y])
    index_horizontal = abs(index_direction[0]) > abs(index_direction[1]) * 1.15
    index_downward = index_direction[1] > abs(index_direction[0]) * 1.15

    if index_extended and not middle_extended and not ring_extended and not pinky_extended:
        if index_downward and not palm_facing:
            return "\u315C"
        if index_horizontal:
            return "\u3153" if palm_facing else "\u3161"
        return "\u314F" if palm_facing else "\u3157"

    if index_extended and middle_extended and not ring_extended and not pinky_extended:
        middle_direction = np.array([hand[12].x - hand[9].x, hand[12].y - hand[9].y])
        v_downward = (
            (index_direction[1] + middle_direction[1])
            > (abs(index_direction[0]) + abs(middle_direction[0])) * 1.15
        )
        if v_downward and not palm_facing:
            return "\u3160"
        v_horizontal = (
            (abs(index_direction[0]) + abs(middle_direction[0]))
            > (abs(index_direction[1]) + abs(middle_direction[1])) * 1.15
        )
        if v_horizontal:
            return "\u3155" if palm_facing else "\u3137"
        return "\u3151" if palm_facing else "\u315B"

    return ""
def detect_two_hand_command(right_hand, left_hand):
    """양손 손모양으로 한글 입력 명령을 감지한다."""
    if right_hand is None or left_hand is None:
        return ""

    right_open = count_open_fingers(right_hand)
    left_open = count_open_fingers(left_hand)

    if right_open >= 4 and left_open >= 4:
        return "reset"
    if right_open <= 1 and left_open <= 1:
        return "combine"
    if left_open >= 4 and right_open <= 1:
        return "undo"
    return ""
def hangul_status_text(lang):
    texts = {
        "ko": "인식된 수어가 없습니다",
        "en": "No sign recognized",
        "ja": "認識された手話がありません",
        "zh": "未识别到手语",
    }
    return texts.get(lang, texts["ko"])

def draw_hand(frame, lms, w, h):
    pts = [(int(lm.x*w), int(lm.y*h)) for lm in lms]
    finger_colors = {
        "thumb": (0, 0, 255),      # red
        "index": (0, 128, 255),    # orange
        "middle": (0, 255, 255),   # yellow
        "ring": (0, 255, 0),       # green
        "pinky": (255, 0, 0),      # blue
    }
    connection_colors = {
        (0,1): finger_colors["thumb"], (1,2): finger_colors["thumb"],
        (2,3): finger_colors["thumb"], (3,4): finger_colors["thumb"],
        (0,5): finger_colors["index"], (5,6): finger_colors["index"],
        (6,7): finger_colors["index"], (7,8): finger_colors["index"],
        (0,9): finger_colors["middle"], (9,10): finger_colors["middle"],
        (10,11): finger_colors["middle"], (11,12): finger_colors["middle"],
        (0,13): finger_colors["ring"], (13,14): finger_colors["ring"],
        (14,15): finger_colors["ring"], (15,16): finger_colors["ring"],
        (0,17): finger_colors["pinky"], (17,18): finger_colors["pinky"],
        (18,19): finger_colors["pinky"], (19,20): finger_colors["pinky"],
    }
    point_colors = {
        0: (255, 255, 255),
        1: finger_colors["thumb"], 2: finger_colors["thumb"], 3: finger_colors["thumb"], 4: finger_colors["thumb"],
        5: finger_colors["index"], 6: finger_colors["index"], 7: finger_colors["index"], 8: finger_colors["index"],
        9: finger_colors["middle"], 10: finger_colors["middle"], 11: finger_colors["middle"], 12: finger_colors["middle"],
        13: finger_colors["ring"], 14: finger_colors["ring"], 15: finger_colors["ring"], 16: finger_colors["ring"],
        17: finger_colors["pinky"], 18: finger_colors["pinky"], 19: finger_colors["pinky"], 20: finger_colors["pinky"],
    }
    for a,b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], connection_colors.get((a,b), (255,255,255)), 2, cv2.LINE_AA)
    for idx, pt in enumerate(pts):
        size = 5 if idx in [0,4,8,12,16,20] else 3
        cv2.circle(frame, pt, size, point_colors.get(idx, (255,255,255)), -1, cv2.LINE_AA)

@app.route('/process', methods=['POST'])
def process():
    global latest_frame

    data = request.get_json()  # 한 번만 호출
    lang = data.get('lang', 'ko')
    mode = data.get('mode', 'gesture')

    # C++ 연결 여부에 따라 프레임 소스 결정
    with frame_lock:
        frame = latest_frame.copy() if latest_frame is not None else None

    if frame is None:
        # C++ 미연결 시 브라우저 프레임 사용 (기존 방식)
        try:
            if not data.get('frame'):
                return jsonify({"error": "no frame", "cpp_connected": cpp_connected})
            img_data = base64.b64decode(data['frame'].split(',')[1])
            np_arr = np.frombuffer(img_data, np.uint8)
            frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            source = "browser"
        except Exception as e:
            return jsonify({"error": "no frame: " + str(e), "cpp_connected": cpp_connected})
    else:
        source = "cpp"

    if frame is None:
        return jsonify({"error": "no frame"})

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = recognizer.recognize(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))

    # 손 그리기
    if result.hand_landmarks:
        for lm in result.hand_landmarks:
            draw_hand(frame, lm, w, h)

    # 제스처 모드에서만 구글 제스처 결과를 화면 상태에 반영
    if mode in ("gesture", "hangul") and result.gestures:
        new_g = stable(state["google_buffer"], result.gestures[0][0].category_name)
        prev_g = state["gesture"]
        state["gesture"] = new_g
        state["gesture_conf"] = result.gestures[0][0].score
        if new_g != prev_g and new_g != "None":
            add_history("gesture", new_g, {
                "ko": GESTURE_KO.get(new_g, new_g),
                "en": GESTURE_EN.get(new_g, new_g),
                "ja": GESTURE_JA.get(new_g, new_g),
                "zh": GESTURE_ZH.get(new_g, new_g),
            }, conf=float(result.gestures[0][0].score))
    elif mode in ("gesture", "hangul"):
        state["gesture"] = stable(state["google_buffer"], "None")
        state["gesture_conf"] = 0.0
    else:
        state["gesture"] = "None"
        state["gesture_conf"] = 0.0

    # ── 숫자 모델 인식 ───────────────────
    if mode == "number" and NUM_OK and result.hand_landmarks:
        try:
            lms_all = result.hand_landmarks
            if NUM_FEATURE_TYPE == "vector_angle_2d" or NUM_INPUT_DIM == 55:
                flat_num = extract_vector_angle_features(lms_all[0])
            else:
                flat_parts = []
                for hand in lms_all[:2]:
                    bx, by = hand[0].x, hand[0].y
                    for lm in hand:
                        flat_parts += [lm.x - bx, lm.y - by, lm.z]
                while len(flat_parts) < NUM_INPUT_DIM:
                    flat_parts.append(0.0)
                flat_num = np.array(flat_parts[:NUM_INPUT_DIM], dtype=np.float32)
            state["num_seq"].append(flat_num)
            if len(state["num_seq"]) >= 30:
                seq_n = torch.tensor(np.array(state["num_seq"])[np.newaxis], dtype=torch.float32)
                with torch.no_grad():
                    probs_n = torch.softmax(num_model(seq_n), dim=1)[0]
                n_idx  = probs_n.argmax().item()
                n_conf = float(probs_n[n_idx])
                if n_conf >= 0.60:
                    state["num_buffer"].append(NUM_CLASSES[n_idx])
                else:
                    state["num_buffer"].append("None")
                counts_n = Counter(state["num_buffer"])
                top_n, cnt_n = counts_n.most_common(1)[0]
                if top_n != "None" and cnt_n >= 3:
                    prev_num = state["num"]
                    state["num"] = str(top_n)
                    state["num_conf"] = n_conf
                    if state["num"] != prev_num:
                        add_history("number", state["num"], NUMBER_WORDS.get(state["num"], {
                            "ko": state["num"], "en": state["num"], "ja": state["num"], "zh": state["num"]
                        }), conf=n_conf)
                else:
                    state["num"] = ""
        except Exception as e:
            state["num"] = ""
    else:
        state["num_seq"].clear()
        state["num_buffer"].append("None")
        state["num"] = ""

    # ── 한글 모드: 오른손 자모 인식 + 왼손 특수 명령 ─────
    if mode == "hangul" and result.hand_landmarks:
        right_hand, left_hand = split_hands_by_label(result)
        command = detect_two_hand_command(right_hand, left_hand)
        if not command:
            state["active_two_hand_command"] = ""
        is_new_command = command and command != state["active_two_hand_command"]
        now_time = time.time()
        if is_new_command and now_time - state.get("last_command_time", 0.0) > 1.2:
            if command == "reset":
                state["hangul"] = ""
                state["hangul_conf"] = 0.0
                state["jamo_buffer"].clear()
                state["hangul_seq"].clear()
                state["hangul_buffer"].clear()
                state["hangul_reference_image"] = "/number-image/\uc591\uc190\ubcf4.png"
                add_history("hangul_command", "reset", {"ko": "\ucd08\uae30\ud654", "en": "Reset", "ja": "初期化", "zh": "重置", "image": "/number-image/\uc591\uc190\ubcf4.png"})
            elif command == "combine" and state["jamo_buffer"]:
                combined = compose_hangul_jamos(state["jamo_buffer"])
                state["hangul"] = combined
                state["hangul_conf"] = 1.0
                add_history("hangul_word", combined, {"ko": combined, "en": combined, "ja": combined, "zh": combined})
                state["jamo_buffer"].clear()
                state["hangul_seq"].clear()
                state["hangul_buffer"].clear()
                state["hangul_reference_image"] = "/number-image/\uc591\uc190\uc8fc.png"
                add_history("hangul_command", "combine", {"ko": "\uc870\ud569", "en": "Combine", "ja": "組み合わせ", "zh": "组合", "image": "/number-image/\uc591\uc190\uc8fc.png"})
            elif command == "undo" and state["jamo_buffer"]:
                state["jamo_buffer"].pop()
                state["hangul"] = " ".join(state["jamo_buffer"])
                state["hangul_conf"] = 1.0 if state["jamo_buffer"] else 0.0
                state["hangul_seq"].clear()
                state["hangul_buffer"].clear()
                state["hangul_reference_image"] = "/number-image/\ud55c\uc190\uc8fc.png"
                add_history("hangul_command", "undo", {"ko": "\ub418\ub3cc\ub9ac\uae30", "en": "Undo", "ja": "元に戻す", "zh": "撤销", "image": "/number-image/\ud55c\uc190\uc8fc.png"})
            state["last_command_time"] = now_time
            state["active_two_hand_command"] = command

        # hand_label = get_hand_label(result, right_hand)
        # orientation_jamo = "" if command else detect_orientation_jamo(right_hand, hand_label)
        # state["orientation_jamo_buffer"].append(orientation_jamo or "None")
        # top_orientation, orientation_count = Counter(state["orientation_jamo_buffer"]).most_common(1)[0]

        # if orientation_jamo:
        #     state["hangul_seq"].clear()
        #     state["hangul_buffer"].clear()
        #     if top_orientation != "None" and orientation_count >= 3:
        #         state["hangul"] = top_orientation
        #         state["hangul_conf"] = 1.0
        #         state["hangul_reference_image"] = ""
        #         if not state["jamo_buffer"] or state["jamo_buffer"][-1] != top_orientation:
        #             state["jamo_buffer"].append(top_orientation)
        #             add_history("hangul_jamo", top_orientation, {"ko": top_orientation, "en": top_orientation, "ja": top_orientation, "zh": top_orientation})
        # elif HANGUL_OK and right_hand is not None and not command:

        if HANGUL_OK and right_hand is not None and not command:
            try:
                flat_hangul = (
                    extract_vector_angle_3d_features(right_hand)
                    if HANGUL_INPUT_DIM == 75
                    else extract_vector_angle_features(right_hand)
                )
                state["hangul_seq"].append(flat_hangul)
                if len(state["hangul_seq"]) >= 30:
                    seq_h = torch.tensor(np.array(state["hangul_seq"])[np.newaxis], dtype=torch.float32)
                    with torch.no_grad():
                        probs_h = torch.softmax(hangul_model(seq_h), dim=1)[0]
                    h_idx = probs_h.argmax().item()
                    h_conf = float(probs_h[h_idx])
                    if os.environ.get("HANGUL_DEBUG"):
                        top3 = torch.topk(probs_h, 3)
                        print("[HANGUL_DEBUG] " + "  ".join(
                            f"{HANGUL_CLASSES[i]} {p*100:.0f}%"
                            for p, i in zip(top3.values.tolist(), top3.indices.tolist())
                        ), flush=True)
                    if h_conf >= 0.60:
                        state["hangul_buffer"].append(HANGUL_CLASSES[h_idx])
                    else:
                        state["hangul_buffer"].append("None")
                    top_h, cnt_h = Counter(state["hangul_buffer"]).most_common(1)[0]
                    if top_h != "None" and cnt_h >= 3:
                        state["hangul"] = top_h
                        state["hangul_conf"] = h_conf
                        state["hangul_reference_image"] = ""
                        if not state["jamo_buffer"] or state["jamo_buffer"][-1] != top_h:
                            state["jamo_buffer"].append(top_h)
                            add_history("hangul_jamo", top_h, {"ko": top_h, "en": top_h, "ja": top_h, "zh": top_h}, conf=h_conf)
            except Exception:
                state["hangul"] = ""
                state["hangul_conf"] = 0.0
    else:
        state["hangul_seq"].clear()
        state["hangul_buffer"].append("None")
        state["orientation_jamo_buffer"].clear()
        state["hangul_reference_image"] = ""
        state["hangul"] = ""
        state["hangul_conf"] = 0.0

    _, buf = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 65])
    processed_frame = "data:image/jpeg;base64," + base64.b64encode(buf).decode()

    g = state["gesture"]
    trans = GESTURE_TRANS.get(g, {})
    trans_labels = {"ko": "KO", "en": "EN", "ja": "JA", "zh": "ZH"}

    # 숫자 인식 우선, 없으면 제스처
    if mode == "number":
        num_key = str(state["num"])
        display = NUMBER_WORDS.get(num_key, {}).get(lang, num_key) if num_key else ""
        conf    = state["num_conf"]
        if g in ["Pointing_Up", "Victory"]:
            g = "None"
        selected_trans = ""
        if not display:
            number_prompts = {
                "ko": "인식된 수어가 없습니다",
                "en": "No sign recognized",
                "ja": "認識された手話がありません",
                "zh": "未识别到手语",
            }
            display = number_prompts.get(lang, number_prompts["ko"])
            conf = 0.0
    elif mode == "hangul":
        conf = state["hangul_conf"]
        selected_trans = ""
        display = state["hangul"] or " ".join(state["jamo_buffer"])
        if conf <= 0.0 or not display:
            display = hangul_status_text(lang)
            conf = 0.0
    else:
        maps = {"ko": GESTURE_KO, "en": GESTURE_EN, "ja": GESTURE_JA, "zh": GESTURE_ZH}
        display = maps.get(lang, GESTURE_KO).get(g, g)
        conf    = state["gesture_conf"]
        selected_trans = "" if lang == "ko" else trans.get(lang, "")

    return jsonify({
        "frame": processed_frame,
        "display": display,
        "conf": round(conf * 100, 1),
        "gesture": g,
        "trans_label": trans_labels.get(lang, "KO"),
        "trans_text": selected_trans,
        "history": [{"time": h["time"], "text": h.get(lang, h.get("ko", "")), "kind": h.get("kind", ""), "image": h.get("image", ""), "conf": (None if h.get("conf") is None else round(h["conf"] * 100))} for h in state["history"]],
        "num": state["num"],
        "jamo_buffer": state["jamo_buffer"],
        "hangul": state["hangul"],
        "hangul_reference_image": state["hangul_reference_image"],
        "cpp_connected": cpp_connected,
        "source": source,
    })

@app.route('/status')
def status():
    return jsonify({
        "cpp_connected": cpp_connected,
        "has_frame": latest_frame is not None,
    })

@app.route('/number-image/<path:filename>')
def number_image(filename):
    return send_from_directory(IMAGE_DIR, filename)

DEMO_VIDEO_DIR = os.path.join(ROOT_DIR, "demo")

@app.route('/demo-video')
def demo_video():
    """웹캠이 없을 때 보여줄 데모 영상. demo/demo.mp4 (또는 demo.webm)를 넣어두면 재생된다."""
    for name in ("demo.mp4", "demo.webm"):
        if os.path.isfile(os.path.join(DEMO_VIDEO_DIR, name)):
            return send_from_directory(DEMO_VIDEO_DIR, name, conditional=True)
    return ("", 404)

@app.route('/reset-hangul', methods=['POST'])
def reset_hangul():
    """체험 모드에서 새 연습을 시작할 때 한글 입력 상태를 비운다."""
    state["jamo_buffer"].clear()
    state["hangul"] = ""
    state["hangul_conf"] = 0.0
    state["hangul_reference_image"] = ""
    state["hangul_seq"].clear()
    state["hangul_buffer"].clear()
    return jsonify({"ok": True})

@app.route('/practice-sync', methods=['POST'])
def practice_sync():
    """체험 모드: 잘못 인식된 자모를 버리고 입력 버퍼를 맞는 자모만 남긴다."""
    data = request.get_json(silent=True) or {}
    jamo = data.get("jamo", [])
    if (not isinstance(jamo, list) or len(jamo) > 30
            or not all(isinstance(j, str) and j in HANGUL_CLASSES for j in jamo)):
        return jsonify({"ok": False}), 400
    state["jamo_buffer"][:] = jamo
    state["hangul_buffer"].clear()
    return jsonify({"ok": True})

@app.route('/')
def index():
    return HTML

HTML = """<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>SignBridge</title>
<style>
  :root{
    --bg:#fffdf7;--surface:#ffffff;--cream:#fff8e1;--cream-line:#f6e7b4;--line:#ece6d3;
    --ink:#17261f;--muted:#6f6f63;--amber:#fbbf24;--amber-dark:#e8a500;
    --green-bg:#e6f4ea;--green:#1e7a3c;--red:#e5383b;
  }
  *{margin:0;padding:0;box-sizing:border-box}
  body{background:var(--bg);color:var(--ink);font-family:'Noto Sans KR','Malgun Gothic',sans-serif;min-height:100vh}
  html[lang='ja'] body{font-family:'Yu Gothic UI','Meiryo','Hiragino Sans','Noto Sans JP','Noto Sans KR',sans-serif}
  html[lang='zh-CN'] body{font-family:'Microsoft YaHei UI','Microsoft YaHei','PingFang SC','Noto Sans SC','Noto Sans KR',sans-serif}
  html[lang='ko'] body{word-break:keep-all}
  .wrap{max-width:1280px;margin:0 auto;padding:0 clamp(12px,2vw,24px) clamp(16px,3vh,40px)}
  svg{display:block}

  .header{display:flex;align-items:center;justify-content:space-between;gap:16px;padding:clamp(8px,2vh,20px) 0 clamp(6px,1.6vh,16px)}
  .brand{display:flex;align-items:center;gap:22px;min-width:0}
  .demo-badge{flex:none;padding:6px 16px;border-radius:999px;background:#14352a;color:var(--amber);font-size:14px;font-weight:800;letter-spacing:-.2px}
  .cam-gate{position:fixed;inset:0;z-index:1000;display:flex;align-items:center;justify-content:center;padding:20px;background:rgba(255,253,247,.96);backdrop-filter:blur(6px)}
  .cam-gate.hidden{display:none}
  body.rec .demo-badge,body.rec .cam-gate-badge,body.rec .demo-watch{display:none}
  .header-actions{display:flex;align-items:center;gap:10px;flex:none}
  .demo-watch{display:inline-flex;align-items:center;gap:6px;padding:6px 16px;border-radius:999px;border:1px solid var(--amber);background:#fff;color:var(--ink);font:inherit;font-size:14px;font-weight:800;cursor:pointer}
  .demo-watch svg{color:var(--amber-dark)}
  .demo-watch:hover{background:#fde58a}
  .demo-modal{position:fixed;inset:0;z-index:1100;display:flex;align-items:center;justify-content:center;padding:20px;background:rgba(20,53,42,.72)}
  .demo-modal.hidden{display:none}
  .demo-modal-card{position:relative;width:min(960px,100%);border-radius:18px;background:#14352a;padding:10px;box-shadow:0 16px 60px rgba(0,0,0,.4)}
  .demo-modal-card video{width:100%;max-height:78vh;border-radius:12px;display:block;background:#000}
  .demo-modal-card.missing video{display:none}
  .demo-modal-card.missing .cam-gate-missing{display:block}
  .demo-modal-x{position:absolute;top:-14px;right:-14px;width:34px;height:34px;border-radius:50%;border:0;background:var(--amber);color:var(--ink);font-size:22px;font-weight:800;line-height:1;cursor:pointer}
  .cam-gate-card{max-width:460px;width:100%;text-align:center;border:1px solid var(--cream-line);border-radius:24px;background:#fffbea;padding:32px 28px;box-shadow:0 12px 40px rgba(20,53,42,.12)}
  .cam-gate-badge{display:inline-block;padding:5px 16px;border-radius:999px;background:#14352a;color:var(--amber);font-size:14px;font-weight:800}
  .cam-gate-icon{display:block;margin:18px auto 8px;color:var(--amber-dark)}
  .cam-gate-title{font-size:24px;font-weight:800;margin-top:4px}
  .cam-gate-body{font-size:15px;line-height:1.7;color:var(--muted);margin-top:10px}
  .cam-gate-body b{color:var(--ink)}
  .cam-gate-body b.gate-demo-link{cursor:pointer;text-decoration:underline;text-underline-offset:3px;text-decoration-color:var(--amber-dark)}
  .cam-gate-body b.gate-demo-link:hover{color:var(--amber-dark)}
  .cam-gate-btn{margin-top:22px;padding:12px 26px;border-radius:999px;border:0;background:var(--amber);color:var(--ink);font:inherit;font-size:16px;font-weight:800;cursor:pointer}
  .cam-gate-btn:hover{background:var(--amber-dark)}
  .cam-gate-link{display:none}
  .cam-gate-card.nocam .cam-gate-link{display:inline-block}
  .cam-gate-demo-link{display:inline-block;margin-top:12px;font-weight:700;color:var(--ink)}
  .cam-gate-card.nocam .cam-gate-demo-link{display:none}
  .cam-gate-missing{display:none;padding:28px 12px;border-radius:14px;background:#fff;border:1px dashed var(--line);color:var(--muted);font-size:14px}
  .cam-status-wrap{display:flex;flex-direction:column;align-items:center}
  .cam-status-wrap .cam-status{padding:40px 40px 14px}
  .cam-demo-link{padding:7px 18px;border-radius:999px;border:0;background:var(--amber);color:var(--ink);font:inherit;font-size:14px;font-weight:800;cursor:pointer}
  .cam-demo-link:hover{background:var(--amber-dark)}
  .cam-status-wrap .cam-demo-link{display:none}
  .cam-status-wrap.nocam .cam-demo-link{display:block}
  .cam-status-wrap.nocam .cam-status{display:none !important}
  body.rec .cam-status-wrap .cam-demo-link{display:none !important}
  .cam-gate-link{margin-top:12px;border:0;background:none;color:var(--muted);font:inherit;font-size:13px;text-decoration:underline;cursor:pointer}
  .logo{font-size:clamp(22px,2.4vw,30px);font-weight:800;letter-spacing:-.5px;color:var(--ink);white-space:nowrap}
  .logo span{color:var(--amber-dark)}
  .brand-divider{width:1px;height:clamp(36px,5vh,52px);background:var(--line)}
  .header-title{font-size:clamp(18px,2.1vw,26px);font-weight:800;line-height:1.2}
  .header-sub{font-size:14px;color:var(--muted);margin-top:4px}
  .live-badge{display:flex;align-items:center;gap:6px;color:#ff6b6b;font-size:13px;font-weight:800;white-space:nowrap}
  .live-dot{width:10px;height:10px;border-radius:50%;background:var(--red);animation:pulse 1.5s infinite}
  @keyframes pulse{0%,100%{opacity:1}50%{opacity:.3}}

  .controls{display:flex;flex-wrap:wrap;align-items:center;gap:14px 28px;padding:clamp(8px,1.4vh,14px) 0;border-top:1px solid var(--line);border-bottom:1px solid var(--line)}
  .group{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
  .group-label{font-size:16px;font-weight:700;margin-right:4px}
  .group-divider{width:1px;height:36px;background:var(--line)}
  .tab-divider{width:2px;height:28px;background:#cfc6a8;margin:0 8px;border-radius:2px}
  #mode-practice{background:#14352a;border-color:#14352a;color:#fff}
  #mode-practice svg{color:var(--amber)}
  #mode-practice:hover{border-color:var(--amber)}
  #mode-practice.active{background:var(--amber);border-color:var(--amber);color:var(--ink)}
  #mode-practice.active svg{color:var(--ink)}
  .tab{display:inline-flex;align-items:center;gap:6px;padding:clamp(6px,1vh,9px) clamp(12px,1.4vw,18px);border-radius:999px;border:1px solid var(--line);background:var(--surface);font-size:14px;font-weight:600;cursor:pointer;transition:all .15s;user-select:none}
  .tab:hover{border-color:var(--amber)}
  .tab.active{background:#fde58a;border-color:var(--amber);box-shadow:0 1px 0 rgba(0,0,0,.06)}
  .tab .cc{font-size:11px;font-weight:700;color:var(--muted)}
  .cpp-status{padding:8px 0 0;font-size:12px;color:var(--muted)}
  .cpp-status:empty{display:none}
  .cpp-on{color:var(--green)}

  .row-top{display:grid;grid-template-columns:1.5fr 1fr clamp(230px,23vw,320px);gap:clamp(10px,1.6vw,20px);margin-top:clamp(8px,1.6vh,16px)}
  .row-bottom{margin-top:clamp(10px,2vh,20px)}

  .cam-card{position:relative;border-radius:20px;overflow:hidden;background:#2a2a2a;height:clamp(220px,46vh,560px);display:flex;align-items:center;justify-content:center}
  .cam-card img{width:100%;height:100%;object-fit:contain;display:block}
  .cam-card img[src=""]{display:none !important}
  .cam-status{font-size:14px;color:#ddd;text-align:center;padding:40px}
  .cam-top{position:absolute;top:14px;left:14px;display:flex;align-items:center;gap:10px;padding:7px 14px;border-radius:10px;background:rgba(40,40,40,.78);color:#fff}
  .cam-label{display:flex;align-items:center;gap:8px;font-size:14px;font-weight:600;padding-left:10px;border-left:1px solid rgba(255,255,255,.28)}
  .frame-guide{position:absolute;left:20%;right:20%;top:18%;bottom:24%;pointer-events:none}
  .frame-guide i{position:absolute;width:34px;height:34px;border:4px solid var(--amber)}
  .frame-guide i:nth-child(1){top:0;left:0;border-right:0;border-bottom:0;border-top-left-radius:10px}
  .frame-guide i:nth-child(2){top:0;right:0;border-left:0;border-bottom:0;border-top-right-radius:10px}
  .frame-guide i:nth-child(3){bottom:0;left:0;border-right:0;border-top:0;border-bottom-left-radius:10px}
  .frame-guide i:nth-child(4){bottom:0;right:0;border-left:0;border-top:0;border-bottom-right-radius:10px}
  .cam-tools{position:absolute;right:14px;bottom:14px;display:flex;gap:10px}
  .tool-btn{width:44px;height:44px;border:0;border-radius:12px;background:#fff;color:var(--ink);cursor:pointer;display:flex;align-items:center;justify-content:center;box-shadow:0 2px 6px rgba(0,0,0,.25);transition:transform .1s}
  .tool-btn:hover{transform:translateY(-1px);background:#fff4cc}

  .result-card{position:relative;overflow:hidden;border-radius:20px;border:1px solid var(--cream-line);background:linear-gradient(135deg,#fffbea,#fff3c9);padding:clamp(12px,2vh,22px) clamp(14px,1.8vw,26px);display:flex;flex-direction:column}
  .card-title{display:flex;align-items:center;gap:10px;font-size:18px;font-weight:700}
  .card-title svg{color:var(--amber-dark)}
  .result-word{flex:1;display:flex;align-items:center;justify-content:center;text-align:center;font-size:clamp(24px,min(3.4vw,7vh),56px);font-weight:800;line-height:1.2;overflow-wrap:anywhere;text-wrap:balance;padding:clamp(6px,1.5vh,18px) 0;min-height:0}
  .result-trans{text-align:center;font-size:16px;color:var(--muted);min-height:22px;margin-bottom:10px}
  .speak-btn{align-self:center;display:flex;align-items:center;gap:10px;padding:10px 30px;border-radius:999px;border:2px solid var(--amber);background:#fffbea;color:var(--ink);font-size:17px;font-weight:700;cursor:pointer;transition:all .15s}
  .speak-btn:hover:not(:disabled){background:var(--amber)}
  .speak-btn:disabled{opacity:.5;cursor:not-allowed}
  .conf-row{display:flex;align-items:flex-end;justify-content:space-between;margin-top:clamp(10px,2vh,24px)}
  .conf-label{font-size:16px;font-weight:700}
  .conf-value{font-size:24px;font-weight:700}
  .conf-bar{height:12px;background:#eee7d2;border-radius:6px;overflow:hidden;margin-top:8px}
  .conf-fill{height:100%;background:linear-gradient(90deg,#fbbf24,#f59e0b);border-radius:6px;transition:width .3s}


  .history-card{border-radius:20px;border:1px solid var(--line);background:var(--surface);padding:18px 22px}
  .history-head{display:grid;grid-template-columns:100px 1fr 90px;gap:12px;margin-top:12px;padding:8px 14px;border-radius:8px;background:#f3efe2;font-size:14px;font-weight:700;color:var(--muted)}
  .history-head span:last-child{text-align:right}
  .history-rows{margin-top:4px;display:flex;flex-direction:column;gap:2px;max-height:clamp(96px,17vh,240px);overflow:auto}
  .history-row{display:grid;grid-template-columns:100px 1fr 90px;align-items:center;gap:12px;padding:clamp(6px,1vh,10px) 14px;border-radius:8px;font-size:clamp(14px,2vh,18px)}
  .history-row:nth-child(odd){background:#faf8f2}
  .history-time{color:var(--muted);font-size:16px}
  .history-text{display:flex;align-items:center;gap:8px;font-weight:500}
  .history-command-image{width:28px;height:28px;object-fit:contain;border-radius:3px}
  .history-conf{justify-self:end;padding:3px 14px;border-radius:10px;background:var(--green-bg);color:var(--green);font-size:16px;font-weight:700}
  .history-empty{padding:18px 14px;color:var(--muted);font-size:14px}

  .gallery-card{position:relative;border-radius:20px;border:1px solid var(--cream-line);background:#fffbea;overflow:hidden;min-height:260px}
  .gallery-inner{position:absolute;inset:0;overflow:auto;padding:12px 12px}
  .gallery-tabs{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
  .g-tab{white-space:nowrap;padding:4px 12px;border-radius:999px;border:1px solid var(--line);background:#fff;font:inherit;font-size:12px;font-weight:600;cursor:pointer}
  .g-tab:hover{border-color:var(--amber)}
  .g-tab.active{background:#fde58a;border-color:var(--amber)}
  .gallery-hint{font-size:12px;line-height:1.4;color:var(--muted);margin-top:4px;overflow-wrap:anywhere}
  .g-group-title{font-size:14px;font-weight:700;margin:10px 0 6px}
  .g-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(60px,1fr));gap:6px;margin-top:8px}
  .g-group-title + .g-grid{margin-top:0}
  .g-item{border:2px solid transparent;border-radius:12px;background:#fff;padding:5px;text-align:center;transition:all .15s}
  .g-item.active{border-color:var(--amber);background:#fde58a;box-shadow:0 0 0 3px rgba(251,191,36,.35)}
  .g-img{aspect-ratio:1;border-radius:8px;background:#14352a;display:flex;align-items:center;justify-content:center;font-size:32px;overflow:hidden}
  .g-img img{width:88%;height:88%;object-fit:contain;display:block}
  .g-img .pair{font-size:22px;white-space:nowrap}
  .pr-pair{font-size:20px;white-space:nowrap}
  .g-name{margin-top:3px;font-size:13px;font-weight:600;overflow-wrap:anywhere}
  .g-desc{font-size:11px;color:var(--muted);margin-top:2px;overflow-wrap:anywhere;text-wrap:balance}

  .practice-card{margin-top:clamp(8px,1.6vh,16px);border-radius:20px;border:1px solid var(--cream-line);background:#fffbea;padding:12px 18px}
  .pr-hint{font-size:12px;color:var(--muted)}
  .pr-sep{color:#cfc6a8;font-size:22px;font-weight:300;line-height:1}
  .pr-head{display:flex;align-items:center;flex-wrap:wrap;gap:8px 18px}
  .pr-chips{display:flex;flex-wrap:wrap;gap:8px}
  .pr-chip{padding:6px 16px;border-radius:999px;border:1px solid var(--line);background:#fff;font:inherit;font-size:14px;font-weight:700;cursor:pointer}
  .pr-chip:hover{border-color:var(--amber)}
  .pr-skip-row{display:flex;align-items:center;gap:10px}
  .pr-skip-hint{font-size:12px;color:var(--muted)}
  .pr-skip{padding:4px 14px;border-radius:999px;border:1px solid var(--line);background:#fff;font:inherit;font-size:13px;font-weight:700;color:var(--muted);cursor:pointer}
  .pr-skip:hover{border-color:var(--amber);color:var(--ink)}
  .pr-chip.active{background:#fde58a;border-color:var(--amber)}
  .pr-stage{margin-top:8px;display:flex;align-items:center;gap:18px}
  .pr-info{display:flex;flex-direction:column;gap:6px;min-width:0}
  .pr-big{width:116px;flex:none;text-align:center;border:3px solid var(--amber);border-radius:16px;background:#fde58a;padding:6px;animation:pop .25s ease}
  .pr-big.done{border-color:#9ad3a8;background:var(--green-bg)}
  .pr-big.wrong{border-color:var(--red);background:#ffe3e3}
  .pr-big-img{aspect-ratio:1;border-radius:10px;background:#14352a;display:flex;align-items:center;justify-content:center;overflow:hidden;color:#fff}
  .pr-big-img img{width:92%;height:92%;object-fit:contain;display:block}
  .pr-big-img .big-pair{font-size:38px;white-space:nowrap}
  .pr-big-img .big-mark{font-size:56px;color:#7ee0a0}
  .pr-big-name{font-size:15px;font-weight:800;margin-top:4px}
  @keyframes pop{from{transform:scale(.8);opacity:.5}to{transform:scale(1);opacity:1}}
  body.practice-on .cam-card{height:clamp(200px,34vh,440px)}
  .pr-target{font-size:26px;font-weight:800;min-width:80px}
  .pr-steps{display:flex;align-items:center;gap:6px;flex-wrap:wrap}
  .pr-step{width:48px;text-align:center;opacity:.55;border:2px solid transparent;border-radius:10px;padding:3px;background:#fff}
  .pr-step.current{opacity:1;border-color:var(--amber);background:#fde58a}
  .pr-step.done{opacity:1;border-color:#9ad3a8;background:var(--green-bg)}
  .pr-step.wrong{opacity:1;border-color:var(--red);background:#ffe3e3}
  .pr-img{aspect-ratio:1;border-radius:6px;background:#14352a;display:flex;align-items:center;justify-content:center;overflow:hidden}
  .pr-img img{width:88%;height:88%;object-fit:contain;display:block}
  .pr-name{font-size:12px;font-weight:600;margin-top:2px;white-space:nowrap}
  .pr-step.pr-combine{width:auto;min-width:56px;padding:3px 6px}
  .pr-arrow{font-weight:800;color:var(--muted);padding:0 2px}
  .pr-msg{font-size:15px;font-weight:700;overflow-wrap:anywhere;text-wrap:balance}
  .pr-msg.ok{color:var(--green)}
  .pr-msg.bad{color:var(--red)}

  @media (max-height:780px){
    .header-sub{display:none}
  }
  @media (max-width:900px){
    .row-top,.row-bottom{grid-template-columns:1fr}
    .header{flex-wrap:wrap}
    .group-divider{display:none}
    .header-title{font-size:20px}
    .gallery-card{overflow:visible;min-height:0}
    .gallery-inner{position:static;max-height:60vh}
  }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div class="brand">
      <div class="logo">Sign<span>Bridge</span></div>
      <div class="brand-divider"></div>
      <div>
        <div class="header-title" id="app-title">실시간 수어 번역 자막 시스템</div>
        <div class="header-sub" id="app-sub">카메라로 수어를 인식하고, 자연어로 번역해 실시간 자막과 음성으로 제공합니다.</div>
      </div>
    </div>
    <div class="header-actions">
      <button class="demo-watch" id="demo-watch" onclick="openDemo()"><svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M8 5v14l11-7z"/></svg><span id="demo-watch-label">데모 영상 보기</span></button>
      <div class="demo-badge" id="demo-badge">데모 버전입니다</div>
    </div>
  </div>

  <div class="controls">
    <div class="group">
      <span class="group-label" id="lang-label">언어 선택</span>
      <div class="tab lang-tab active" id="tab-ko" onclick="setLang('ko')"><span class="cc">KR</span><span id="tl-ko">한국어</span></div>
      <div class="tab lang-tab" id="tab-en" onclick="setLang('en')"><span class="cc">US</span><span id="tl-en">ENG</span></div>
      <div class="tab lang-tab" id="tab-ja" onclick="setLang('ja')"><span class="cc">JP</span><span id="tl-ja">JPN</span></div>
      <div class="tab lang-tab" id="tab-zh" onclick="setLang('zh')"><span class="cc">CN</span><span id="tl-zh">CHN</span></div>
    </div>
    <div class="group-divider"></div>
    <div class="group">
      <span class="group-label" id="mode-label">인식 모드</span>
      <div class="tab mode-tab active" id="mode-gesture" onclick="setMode('gesture')">제스처 모드</div>
      <div class="tab mode-tab" id="mode-number" onclick="setMode('number')">숫자 모드</div>
      <div class="tab mode-tab" id="mode-hangul" onclick="setMode('hangul')">한글 모드</div>
      <div class="tab-divider"></div>
      <div class="tab mode-tab" id="mode-practice" onclick="setMode('practice')"><svg width="14" height="14" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2l2.9 6.3 6.9.7-5.2 4.6 1.5 6.8L12 17l-6.1 3.4 1.5-6.8L2.2 9l6.9-.7z"/></svg><span id="mode-practice-label">체험 모드</span></div>
    </div>
  </div>
  <div class="cpp-status" id="cpp-status"></div>

  <div class="practice-card" id="practice-card" style="display:none">
    <div class="pr-head">
      <div class="card-title">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor"><path d="M12 2l2.9 6.3 6.9.7-5.2 4.6 1.5 6.8L12 17l-6.1 3.4 1.5-6.8L2.2 9l6.9-.7z"/></svg>
        <span id="practice-title">체험 모드</span>
      </div>
      <span class="pr-sep">|</span>
      <div class="pr-chips"></div>
    </div>
    <div class="pr-stage"></div>
  </div>

  <div class="row-top">
    <div class="cam-card" id="cam-card">
      <img id="processed-frame" src="" style="display:none">
      <div class="cam-status-wrap" id="cam-status-wrap">
        <div class="cam-status" id="cam-status">카메라 시작 중...</div>
        <button class="cam-demo-link" id="cam-demo-link" onclick="openDemo()">데모 영상 보기</button>
      </div>
      <div class="cam-top">
      <div class="live-badge"><div class="live-dot"></div>LIVE</div>
      <div class="cam-label">
        <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor"><path d="M17 10.5V7a1 1 0 0 0-1-1H4a1 1 0 0 0-1 1v10a1 1 0 0 0 1 1h12a1 1 0 0 0 1-1v-3.5l4 4v-11l-4 4z"/></svg>
        <span id="cam-title">라이브 캠</span>
      </div>
      </div>
      <div class="frame-guide"><i></i><i></i><i></i><i></i></div>
      <div class="cam-tools">
        <button class="tool-btn" id="btn-pause" onclick="togglePause()" title="일시정지">
          <svg id="icon-pause" width="22" height="22" viewBox="0 0 24 24" fill="currentColor"><path d="M7 5h3.5v14H7zM13.5 5H17v14h-3.5z"/></svg>
          <svg id="icon-play" width="22" height="22" viewBox="0 0 24 24" fill="currentColor" style="display:none"><path d="M8 5v14l11-7z"/></svg>
        </button>
      </div>
    </div>

    <div class="result-card">
      <div class="card-title">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor"><path d="M4 11h4v9H4zM10 4h4v16h-4zM16 8h4v12h-4z"/></svg>
        <span id="result-title">번역 결과</span>
      </div>
      <div class="result-word" id="result-word">—</div>
      <div class="result-trans" id="sub-trans"></div>
      <button class="speak-btn" id="speak-btn" onclick="speakCurrentResult()" disabled>
        <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor"><path d="M3 10v4h4l5 4V6L7 10H3zm13.5 2a4.5 4.5 0 0 0-2.5-4v8a4.5 4.5 0 0 0 2.5-4zM14 3.2v2.1a7 7 0 0 1 0 13.4v2.1a9 9 0 0 0 0-17.6z"/></svg>
        <span id="speak-text">읽기</span>
      </button>
      <div class="conf-row">
        <span class="conf-label" id="conf-label">정확도</span>
        <span class="conf-value" id="conf-text">0%</span>
      </div>
      <div class="conf-bar"><div class="conf-fill" id="conf-fill" style="width:0%"></div></div>
    </div>

    <aside class="gallery-card"><div class="gallery-inner">
      <div class="card-title">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="currentColor"><path d="M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z"/></svg>
        <span id="gallery-title">학습된 수어 목록</span>
      </div>
        <div class="gallery-hint" id="gallery-hint"></div>
      <div class="gallery-tabs" id="gallery-tabs"></div>
      <div id="gallery-body"></div>
    </div></aside>
  </div>

  <div class="row-bottom">
    <div class="history-card">
      <div class="card-title">
        <svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/></svg>
        <span id="history-title">최근 인식 기록</span>
      </div>
      <div class="history-head"><span id="hh-time">시간</span><span id="hh-result">인식 결과</span><span id="hh-conf">정확도</span></div>
      <div class="history-rows" id="history-rows"></div>
    </div>
  </div>
</div>

<div class="cam-gate" id="cam-gate">
  <div class="cam-gate-card">
    <div class="cam-gate-badge" id="gate-badge">데모 버전입니다</div>
    <svg class="cam-gate-icon" width="56" height="56" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M23 7l-7 5 7 5V7z"/><rect x="1" y="5" width="15" height="14" rx="2"/></svg>
    <div class="cam-gate-title" id="gate-title">웹캠이 필요합니다</div>
    <div class="cam-gate-body" id="gate-body"></div>
    <button class="cam-gate-btn" id="gate-btn" onclick="gateAction()">웹캠 연결하고 시작하기</button>
    <div><button class="cam-gate-link cam-gate-demo-link" id="gate-demo-btn" onclick="goDemo()">데모 영상 보기</button></div>
    <div><button class="cam-gate-link" id="gate-close" onclick="closeGate()"></button></div>
  </div>
</div>
<div class="demo-modal hidden" id="demo-modal" onclick="if(event.target===this)closeDemo()">
  <div class="demo-modal-card">
    <button class="demo-modal-x" onclick="closeDemo()" aria-label="close">&times;</button>
    <video id="demo-modal-video" controls playsinline preload="auto"></video>
    <div class="cam-gate-missing" id="demo-modal-missing"></div>
  </div>
</div>
<video id="video" style="display:none" autoplay playsinline></video>
<canvas id="canvas" style="display:none"></canvas>

<script>
let activeLang='ko', recognitionMode='gesture', processing=false, lastConf=0, lastCppConnected=false, currentSpeechText='', paused=false;
const GESTURE_EMOJI={
  'None':'❌','Closed_Fist':'✊','Open_Palm':'🖐',
  'Pointing_Up':'☝️','Thumb_Up':'👍','Thumb_Down':'👎',
  'Victory':'✌️','ILoveYou':'🤟'
};
const NUMBER_IMAGE={
  '0':'/number-image/0.png',
  '1':'/number-image/1.png',
  '2':'/number-image/2.png',
  '3':'/number-image/3.png',
  '4':'/number-image/4.png',
  '5':'/number-image/5.png',
  '6':'/number-image/6.png',
  '7':'/number-image/7.png',
  '8':'/number-image/8.png',
  '9':'/number-image/9.png',
};
const HANGUL_IMAGE={};
['ㄱ','ㄴ','ㄷ','ㄹ','ㅁ','ㅂ','ㅅ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ',
 'ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅛ','ㅜ','ㅠ','ㅡ','ㅣ']
  .forEach(jamo=>{HANGUL_IMAGE[jamo]='/number-image/'+encodeURIComponent(jamo)+'.png';});
const TTS_LANG={ko:'ko-KR',en:'en-US',ja:'ja-JP',zh:'zh-CN'};
const UNSPEAKABLE_TEXT=new Set([
  '', '—', '-',
  '인식된 수어가 없습니다','손을 보여주세요','수어를 보여주세요','숫자를 보여주세요','카메라 시작 중...','카메라 오류',
  'No sign recognized','Show your hand','Please show a sign','Show a sign','Show a number','Starting camera...','Camera error',
  '認識された手話がありません','手を見せてください','手話を見せてください','数字を見せてください','カメラ起動中...','カメラエラー',
  '未识别到手语','请展示您的手','请展示手语','请展示数字','摄像头启动中...','摄像头错误'
]);

function isSpeakableText(text){
  return text && !UNSPEAKABLE_TEXT.has(String(text).trim());
}

function updateSpeakButton(enabled){
  const btn=document.getElementById('speak-btn');
  if(btn) btn.disabled=!enabled;
}

function speakCurrentResult(){
  if(!currentSpeechText) return;
  if(!('speechSynthesis' in window)){
    alert('이 브라우저는 음성 읽기를 지원하지 않습니다.');
    return;
  }
  window.speechSynthesis.cancel();
  const utter=new SpeechSynthesisUtterance(currentSpeechText);
  utter.lang=TTS_LANG[activeLang] || 'ko-KR';
  utter.rate=0.95;
  utter.pitch=1;
  window.speechSynthesis.speak(utter);
}

const UI_TEXT={
  ko:{
    appTitle:'실시간 수어 번역 자막 시스템',
    appSub:'카메라로 수어를 인식하고, 자연어로 번역해 실시간 자막과 음성으로 제공합니다.',
    langLabel:'언어 선택', modeLabel:'인식 모드',
    tabs:['한국어','ENG','JPN','CHN'],
    cppOn:'C++ 카메라 서버 연결됨 (고속 처리 중)',
    cppOff:'C++ 카메라 서버 대기 중... (camera_server 실행 시 자동 연결)',
    refTitle:'학습된 수어 (참고)',
    refGuide:'수어를 보여주세요',
    camTitle:'라이브 캠',
    cameraStarting:'카메라 시작 중...',
    demoBadge:'데모 버전입니다',
    demoWatch:'데모 영상 보기',
    gateTitle:'웹캠이 필요합니다',
    gateBody:'이 데모는 웹캠으로 손동작을 인식합니다.<br>웹캠을 연결한 뒤, 브라우저에서 카메라 사용을 <b>허용</b>해 주세요.',
    gateBtn:'웹캠 연결하고 시작하기',
    noCamTitle:'웹캠을 찾을 수 없습니다',
    noCamBody:'웹캠을 연결하면 직접 체험해 볼 수 있어요.<br>웹캠이 없다면 화면을 둘러보고 <b class="gate-demo-link" onclick="goDemo()">데모 영상 보기</b>를 눌러 주세요.',
    noCamBtn:'웹캠 다시 확인',
    gateClose:'닫고 화면 둘러보기',
    demoMissing:'데모 영상 파일(demo/demo.mp4)이 아직 없습니다.',
    cameraError:'카메라 오류',
    confidence:'정확도',
    resultTitle:'번역 결과',
    historyTitle:'최근 인식 기록',
    emptyHistory:'아직 인식 기록이 없습니다',
    histTime:'시간', histResult:'인식 결과', histConf:'정확도',
    practiceMode:'체험 모드',
    gestureMode:'제스처 모드', numberMode:'숫자 모드', hangulMode:'한글 모드',
    speakButton:'읽기',
    pause:'일시정지', resume:'재생',
  },
  en:{
    appTitle:'Real-time Sign Language Translation Subtitle System',
    appSub:'Recognizes sign language through your camera and delivers real-time subtitles and voice.',
    langLabel:'Language', modeLabel:'Mode',
    tabs:['KOR','ENG','JPN','CHN'],
    cppOn:'C++ camera server connected (high-speed processing)',
    cppOff:'Waiting for C++ camera server...',
    refTitle:'Learned sign (reference)',
    refGuide:'Show a sign',
    camTitle:'Live Cam',
    cameraStarting:'Starting camera...',
    demoBadge:'This is a demo version',
    demoWatch:'Watch demo video',
    gateTitle:'A webcam is required',
    gateBody:'This demo recognizes hand signs through your webcam.<br>Connect a webcam, then <b>allow</b> camera access in your browser.',
    gateBtn:'Connect webcam and start',
    noCamTitle:'No webcam found',
    noCamBody:'Connect a webcam to try it yourself.<br>No webcam? Look around and press <b class="gate-demo-link" onclick="goDemo()">Watch demo video</b>.',
    noCamBtn:'Check webcam again',
    gateClose:'Close and look around',
    demoMissing:'The demo video file (demo/demo.mp4) is not available yet.',
    cameraError:'Camera error',
    confidence:'Confidence',
    resultTitle:'Translation Result',
    historyTitle:'Recent Recognitions',
    emptyHistory:'No recognition history yet',
    histTime:'Time', histResult:'Result', histConf:'Confidence',
    practiceMode:'Try-It Mode',
    gestureMode:'Gesture Mode', numberMode:'Number Mode', hangulMode:'Hangul Mode',
    speakButton:'Speak',
    pause:'Pause', resume:'Resume',
  },
  ja:{
    appTitle:'リアルタイム手話翻訳字幕システム',
    appSub:'カメラで手話を認識し、翻訳してリアルタイムの字幕と音声で提供します。',
    langLabel:'言語選択', modeLabel:'認識モード',
    tabs:['韓国語','英語','日本語','中国語'],
    cppOn:'C++カメラサーバー接続済み（高速処理中）',
    cppOff:'C++カメラサーバー待機中...',
    refTitle:'学習済み手話（参考）',
    refGuide:'手話を見せてください',
    camTitle:'ライブカメラ',
    cameraStarting:'カメラ起動中...',
    demoBadge:'デモ版です',
    demoWatch:'デモ動画を見る',
    gateTitle:'ウェブカメラが必要です',
    gateBody:'このデモはウェブカメラで手の動きを認識します。<br>ウェブカメラを接続し、ブラウザでカメラの使用を<b>許可</b>してください。',
    gateBtn:'ウェブカメラを接続して開始',
    noCamTitle:'ウェブカメラが見つかりません',
    noCamBody:'ウェブカメラを接続すると、実際に体験できます。<br>ウェブカメラがない場合は、画面を見て<b class="gate-demo-link" onclick="goDemo()">デモ動画を見る</b>を押してください。',
    noCamBtn:'ウェブカメラを再確認',
    gateClose:'閉じて画面を見る',
    demoMissing:'デモ動画ファイル（demo/demo.mp4）がまだありません。',
    cameraError:'カメラエラー',
    confidence:'信頼度',
    resultTitle:'翻訳結果',
    historyTitle:'最近の認識履歴',
    emptyHistory:'認識履歴はまだありません',
    histTime:'時刻', histResult:'認識結果', histConf:'信頼度',
    practiceMode:'体験モード',
    gestureMode:'ジェスチャーモード', numberMode:'数字モード', hangulMode:'ハングルモード',
    speakButton:'読み上げ',
    pause:'一時停止', resume:'再生',
  },
  zh:{
    appTitle:'实时手语翻译字幕系统',
    appSub:'通过摄像头识别手语，翻译后以实时字幕和语音呈现。',
    langLabel:'语言选择', modeLabel:'识别模式',
    tabs:['韩语','英语','日语','中文'],
    cppOn:'C++ 摄像头服务器已连接（高速处理中）',
    cppOff:'正在等待 C++ 摄像头服务器...',
    refTitle:'已学习的手语（参考）',
    refGuide:'请展示手语',
    camTitle:'实时摄像头',
    cameraStarting:'摄像头启动中...',
    demoBadge:'这是演示版本',
    demoWatch:'观看演示视频',
    gateTitle:'需要使用摄像头',
    gateBody:'本演示通过摄像头识别手势。<br>请连接摄像头，并在浏览器中<b>允许</b>使用摄像头。',
    gateBtn:'连接摄像头并开始',
    noCamTitle:'未找到摄像头',
    noCamBody:'连接摄像头后即可亲自体验。<br>没有摄像头？请先浏览页面，然后点击<b class="gate-demo-link" onclick="goDemo()">观看演示视频</b>。',
    noCamBtn:'重新检测摄像头',
    gateClose:'关闭并浏览页面',
    demoMissing:'演示视频文件（demo/demo.mp4）尚未提供。',
    cameraError:'摄像头错误',
    confidence:'准确度',
    resultTitle:'翻译结果',
    historyTitle:'最近识别记录',
    emptyHistory:'暂无识别记录',
    histTime:'时间', histResult:'识别结果', histConf:'准确度',
    practiceMode:'体验模式',
    gestureMode:'手势模式', numberMode:'数字模式', hangulMode:'韩文模式',
    speakButton:'朗读',
    pause:'暂停', resume:'继续',
  }
};

// ── 학습된 수어 목록 ──────────────────────
const GESTURE_KEYS=['Closed_Fist','Open_Palm','Pointing_Up','Thumb_Up','Thumb_Down','Victory','ILoveYou'];
const GESTURE_NAMES={
  ko:{Closed_Fist:'주먹',Open_Palm:'손바닥',Pointing_Up:'위로',Thumb_Up:'좋아요',Thumb_Down:'싫어요',Victory:'브이',ILoveYou:'사랑해요'},
  en:{Closed_Fist:'Fist',Open_Palm:'Open Palm',Pointing_Up:'Point Up',Thumb_Up:'Good',Thumb_Down:'Bad',Victory:'Victory',ILoveYou:'I Love You'},
  ja:{Closed_Fist:'拳',Open_Palm:'手のひら',Pointing_Up:'上',Thumb_Up:'いいね',Thumb_Down:'嫌い',Victory:'V',ILoveYou:'愛してる'},
  zh:{Closed_Fist:'拳头',Open_Palm:'手掌',Pointing_Up:'向上',Thumb_Up:'好',Thumb_Down:'不好',Victory:'V',ILoveYou:'我爱你'}
};
const NUMBER_NAMES={
  ko:['영','하나','둘','셋','넷','다섯','여섯','일곱','여덟','아홉'],
  en:['zero','one','two','three','four','five','six','seven','eight','nine'],
  ja:['零','一','二','三','四','五','六','七','八','九'],
  zh:['零','一','二','三','四','五','六','七','八','九']
};
const CONSONANTS=['ㄱ','ㄴ','ㄷ','ㄹ','ㅁ','ㅂ','ㅅ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ'];
const VOWELS=['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅕ','ㅖ','ㅗ','ㅛ','ㅜ','ㅠ','ㅡ','ㅣ'];
const HANGUL_COMMANDS=[
  {key:'reset',emoji:'🖐️🖐️'},
  {key:'combine',emoji:'✊✊'},
  {key:'undo',emoji:'🖐️✊'}
];
const GALLERY_TEXT={
  ko:{title:'학습된 수어 목록',hint:'목록의 수어를 따라 해 보세요.<br>인식된 수어는 노란색으로 표시됩니다.',
      grpGesture:'기본 제스처',grpNumber:'숫자',grpConsonant:'자음',grpVowel:'모음',grpCommand:'양손 명령',
      cmd:{reset:['초기화','두 손 모두 펴기'],combine:['조합','두 손 모두 쥐기'],undo:['되돌리기','왼손 펴기 + 오른손 쥐기']}},
  en:{title:'Learned Signs',hint:'Try the signs in the list.<br>The recognized sign is highlighted in yellow.',
      grpGesture:'Basic gestures',grpNumber:'Numbers',grpConsonant:'Consonants',grpVowel:'Vowels',grpCommand:'Commands',
      cmd:{reset:['Reset','Open both hands'],combine:['Combine','Close both fists'],undo:['Undo','Open left hand + close right fist']}},
  ja:{title:'学習済み手話一覧',hint:'リストの手話をまねしてみましょう。<br>認識された手話は黄色で表示されます。',
      grpGesture:'基本ジェスチャー',grpNumber:'数字',grpConsonant:'子音',grpVowel:'母音',grpCommand:'両手コマンド',
      cmd:{reset:['初期化','両手を開く'],combine:['組み合わせ','両手を握る'],undo:['元に戻す','左手を開く＋右手を握る']}},
  zh:{title:'已学习手语列表',hint:'请模仿列表中的手语。<br>识别到的手语会以黄色高亮显示。',
      grpGesture:'基本手势',grpNumber:'数字',grpConsonant:'辅音',grpVowel:'元音',grpCommand:'双手指令',
      cmd:{reset:['重置','双手张开'],combine:['组合','双手握拳'],undo:['撤销','左手张开 + 右手握拳']}}
};
// ── 체험 모드: 말을 고르면 수어를 순서대로 보여주고 진행 상황을 표시한다 ──
let practiceOn=false, practicePhrase=null, practiceKey='', lastD=null;
const PRACTICE_PHRASES=[
  {text:'반갑습니다',jamo:'ㅂㅏㄴㄱㅏㅂㅅㅡㅂㄴㅣㄷㅏ'},
  {text:'파이팅',jamo:'ㅍㅏㅇㅣㅌㅣㅇ'},
  {text:'오랜만이야',jamo:'ㅇㅗㄹㅐㄴㅁㅏㄴㅇㅣㅇㅑ'},
  {text:'부탁해요',jamo:'ㅂㅜㅌㅏㄱㅎㅐㅇㅛ'},
  {text:'미안합니다',jamo:'ㅁㅣㅇㅏㄴㅎㅏㅂㄴㅣㄷㅏ'}
];
const PRACTICE_TEXT={
  ko:{hint:'체험하고 싶은 문장을 선택한 뒤 수어를 따라 해 보세요.',choose:'체험할 문장을 선택하세요',next:'다음 수어',
      combine:'두 손을 모두 쥐어 글자를 조합하세요',wrong:'다른 수어로 인식되었습니다. 다음 수어를 다시 해 보세요.',done:'완성되었습니다!',skip:'건너뛰기',skipHint:'단축키: →'},
  en:{hint:'Pick a sentence you want to try, then follow the signs one by one.',choose:'Pick a sentence to try',next:'Next sign',
      combine:'Close both fists to combine the letters',wrong:'A different sign was detected. Please try the next sign again.',done:'Done!',skip:'Skip',skipHint:'Shortcut: →'},
  ja:{hint:'体験したい文を選んで、手話をまねしてみましょう。',choose:'体験する文を選んでください',next:'次の手話',
      combine:'両手を握って文字を組み合わせてください',wrong:'別の手話として認識されました。次の手話をもう一度お試しください。',done:'完成しました！',skip:'スキップ',skipHint:'ショートカット: →'},
  zh:{hint:'选择想体验的句子，然后模仿手语。',choose:'请选择要体验的句子',next:'下一个手语',
      combine:'双手握拳以组合文字',wrong:'识别为其他手语，请再做一次下一个手语。',done:'完成！',skip:'跳过',skipHint:'快捷键: →'}
};

function practiceJamo(){
  return practicePhrase ? practicePhrase.jamo.split('') : [];
}

async function choosePractice(i){
  practicePhrase=PRACTICE_PHRASES[i];
  practiceKey='';
  try{ await fetch('/reset-hangul',{method:'POST'}); }catch(e){}
  lastD=null;
  renderPractice();
}

// 체험 모드는 너그럽게 진행한다: 잘못 인식된 자모는 무시하고, 기다리는 자모가 나오면 바로 넘어간다
let practiceSyncing=false, practiceNoticeUntil=0;

function practiceClean(buf){
  const target=practiceJamo();
  let m=0;
  for(const j of buf){ if(m<target.length && j===target[m]) m++; }
  return target.slice(0,m);
}

async function practiceSync(buf){
  const cleaned=practiceClean(buf);
  if(cleaned.length===buf.length && cleaned.every((j,i)=>j===buf[i])) return;
  if(practiceSyncing) return;
  practiceSyncing=true;
  try{
    await fetch('/practice-sync',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({jamo:cleaned})});
    if(cleaned.length<buf.length) practiceNoticeUntil=Date.now()+2500;
  }catch(e){}
  practiceSyncing=false;
}

// 건너뛰기: 인식이 안 되는 글자를 수동으로 통과시킨다 (현재 글자를 인식된 것으로 처리)
async function skipPractice(){
  if(!practicePhrase) return;
  const st=practiceState(lastD);
  if(st.done || st.full) return;
  const next=practiceJamo().slice(0,st.matched+1);
  try{
    await fetch('/practice-sync',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({jamo:next})});
  }catch(e){ return; }
  practiceNoticeUntil=0;
  lastD=Object.assign({},lastD||{},{jamo_buffer:next.slice()});
  practiceKey='';
  renderPractice();
}

// 단축키: → 키로도 건너뛰기 (체험 모드에서만, 키를 누르고 있어도 한 번만)
document.addEventListener('keydown',e=>{
  if(e.key!=='ArrowRight' || e.repeat || e.ctrlKey || e.altKey || e.metaKey || e.shiftKey) return;
  const tag=(e.target && e.target.tagName) || '';
  if(['INPUT','TEXTAREA','SELECT'].includes(tag)) return;
  if(!practiceOn || !practicePhrase) return;
  e.preventDefault();
  skipPractice();
});

function practiceState(d){
  const target=practiceJamo();
  const buf=(d && d.jamo_buffer) ? d.jamo_buffer : [];
  const matched=practiceClean(buf).length;
  const wrong=Date.now()<practiceNoticeUntil;
  const full=target.length>0 && matched===target.length;
  const done=!!(d && practicePhrase && buf.length===0 && d.hangul===practicePhrase.text);
  return {matched,wrong,full,done};
}

function renderPractice(){
  const card=document.getElementById('practice-card');
  card.style.display=practiceOn ? 'block' : 'none';
  if(!practiceOn) return;
  const d=lastD;
  const t=PRACTICE_TEXT[activeLang] || PRACTICE_TEXT.ko;
  const chips=PRACTICE_PHRASES.map((p,i)=>
    `<button class="pr-chip${practicePhrase===p?' active':''}" onclick="choosePractice(${i})">${p.text}</button>`).join('');
  let stage=`<div class="pr-msg">${t.choose}</div>`;
  if(practicePhrase){
    const st=practiceState(d);
    const target=practiceJamo();
    const tiles=target.map((j,i)=>{
      let cls='pending';
      if(st.done || i<st.matched) cls='done';
      else if(i===st.matched) cls=st.wrong ? 'wrong' : 'current';
      return `<div class="pr-step ${cls}"><div class="pr-img"><img src="${HANGUL_IMAGE[j]}" alt="${j}"></div><div class="pr-name">${j}</div></div>`;
    }).join('');
    const combineName=(GALLERY_TEXT[activeLang] || GALLERY_TEXT.ko).cmd.combine[0];
    const combineCls=st.done ? 'done' : (st.full ? 'current' : 'pending');
    const combineTile=`<div class="pr-step pr-combine ${combineCls}"><div class="pr-img pr-pair">${HANGUL_COMMANDS[1].emoji}</div><div class="pr-name">${combineName}</div></div>`;
    let msg;
    if(st.done) msg=`${t.done} ${practicePhrase.text}`;
    else if(st.wrong) msg=t.wrong;
    else if(st.full) msg=t.combine;
    else msg=`${t.next}: ${target[st.matched]}`;
    const msgCls=st.done ? ' ok' : (st.wrong ? ' bad' : '');
    // 지금 해야 할 수어를 크게 보여준다
    let bigVisual, bigName, bigCls;
    if(st.done){
      bigVisual='<span class="big-mark">&#10003;</span>'; bigName=practicePhrase.text; bigCls='done';
    } else if(st.full){
      bigVisual=`<span class="big-pair">${HANGUL_COMMANDS[1].emoji}</span>`; bigName=combineName; bigCls='';
    } else {
      const cur=target[st.matched];
      bigVisual=`<img src="${HANGUL_IMAGE[cur]}" alt="${cur}">`;
      bigName=`${cur}  ${st.matched+1}/${target.length}`;
      bigCls=st.wrong ? 'wrong' : '';
    }
    const big=`<div class="pr-big ${bigCls}"><div class="pr-big-img">${bigVisual}</div><div class="pr-big-name">${bigName}</div></div>`;
    stage=`${big}<div class="pr-info"><div class="pr-target">${practicePhrase.text}</div><div class="pr-steps">${tiles}<div class="pr-arrow">&rarr;</div>${combineTile}</div><div class="pr-msg${msgCls}">${msg}</div>${(st.done||st.full)?'':`<div class="pr-skip-row"><button class="pr-skip" onclick="skipPractice()">${t.skip||'건너뛰기'}</button><span class="pr-skip-hint">${t.skipHint||''}</span></div>`}</div>`;
  }
  card.querySelector('.pr-chips').innerHTML=chips;
  card.querySelector('.pr-stage').innerHTML=stage;
}

function updatePractice(d){
  lastD=d;
  if(!practiceOn || !practicePhrase) return;
  practiceSync((d && d.jamo_buffer) ? d.jamo_buffer : []);
  const st=practiceState(d);
  const key=`${st.matched}|${st.wrong}|${st.full}|${st.done}`;
  if(key===practiceKey) return;
  practiceKey=key;
  renderPractice();
}

let galleryActiveKey='';
let hangulTab='consonant';

function setHangulTab(tab){
  hangulTab=tab;
  renderGallery();
  const box=document.querySelector('.gallery-inner');
  if(box) box.scrollTop=0;
}

function galleryGroups(){
  const g=GALLERY_TEXT[activeLang] || GALLERY_TEXT.ko;
  if(recognitionMode==='number'){
    const words=NUMBER_NAMES[activeLang] || NUMBER_NAMES.ko;
    return [{title:g.grpNumber,items:words.map((w,i)=>({key:String(i),img:NUMBER_IMAGE[String(i)],name:i+' · '+w}))}];
  }
  if(recognitionMode==='hangul'){
    const tabs={
      consonant:{title:g.grpConsonant,items:CONSONANTS.map(j=>({key:j,img:HANGUL_IMAGE[j],name:j}))},
      vowel:{title:g.grpVowel,items:VOWELS.map(j=>({key:j,img:HANGUL_IMAGE[j],name:j}))},
      command:{title:g.grpCommand,items:HANGUL_COMMANDS.map(c=>({key:'cmd:'+c.key,emoji:c.emoji,pair:true,name:g.cmd[c.key][0],desc:g.cmd[c.key][1]}))}
    };
    return [tabs[hangulTab] || tabs.consonant];
  }
  const names=GESTURE_NAMES[activeLang] || GESTURE_NAMES.ko;
  return [{title:g.grpGesture,items:GESTURE_KEYS.map(k=>({key:k,emoji:GESTURE_EMOJI[k],name:names[k]}))}];
}

function renderGallery(){
  const g=GALLERY_TEXT[activeLang] || GALLERY_TEXT.ko;
  document.getElementById('gallery-title').textContent=g.title;
  document.getElementById('gallery-hint').innerHTML=g.hint;
  const isHangul=recognitionMode==='hangul';
  document.getElementById('gallery-tabs').innerHTML=isHangul
    ? [['consonant',g.grpConsonant],['vowel',g.grpVowel],['command',g.grpCommand]].map(([k,label])=>
        `<button class="g-tab${k===hangulTab?' active':''}" onclick="setHangulTab('${k}')">${label}</button>`).join('')
    : '';
  document.getElementById('gallery-body').innerHTML=galleryGroups().map(grp=>{
    const tiles=grp.items.map(it=>{
      const visual=it.img ? `<img src="${it.img}" alt="${it.name}">` : (it.pair ? `<span class="pair">${it.emoji}</span>` : it.emoji);
      const desc=it.desc ? `<div class="g-desc">${it.desc}</div>` : '';
      const active=it.key===galleryActiveKey ? ' active' : '';
      return `<div class="g-item${active}" data-key="${it.key}"><div class="g-img">${visual}</div><div class="g-name">${it.name}</div>${desc}</div>`;
    }).join('');
    const heading=isHangul ? '' : `<div class="g-group-title">${grp.title}</div>`;
    return `${heading}<div class="g-grid">${tiles}</div>`;
  }).join('');
}

function updateGalleryActive(d){
  let key='';
  if((d.conf||0)>0){
    if(recognitionMode==='gesture') key=(d.gesture && d.gesture!=='None') ? d.gesture : '';
    else if(recognitionMode==='number') key=String(d.num||'');
    else key=String(d.hangul||'');
  }
  // 한글 모드의 양손 명령은 서버가 보내는 안내 이미지 경로로 구분한다
  const cmdImage=String(d.hangul_reference_image||'');
  if(recognitionMode==='hangul' && cmdImage){
    if(cmdImage.includes('양손보')) key='cmd:reset';
    else if(cmdImage.includes('양손주')) key='cmd:combine';
    else if(cmdImage.includes('한손주')) key='cmd:undo';
  }
  if(key===galleryActiveKey) return;
  galleryActiveKey=key;
  // 인식된 글자가 다른 탭에 있으면 그 탭으로 자동 전환한다
  if(recognitionMode==='hangul' && key){
    const tab=key.startsWith('cmd:') ? 'command' : (VOWELS.includes(key) ? 'vowel' : (CONSONANTS.includes(key) ? 'consonant' : hangulTab));
    if(tab!==hangulTab){ hangulTab=tab; renderGallery(); }
  }
  let activeEl=null;
  document.querySelectorAll('.g-item').forEach(el=>{
    const on=el.dataset.key===key;
    el.classList.toggle('active',on);
    if(on) activeEl=el;
  });
  // 강조된 칸이 목록 밖에 있으면 목록 안에서만 스크롤해 보이게 한다
  const box=document.querySelector('.gallery-inner');
  if(activeEl && box){
    const r=activeEl.getBoundingClientRect(), c=box.getBoundingClientRect();
    if(r.top<c.top || r.bottom>c.bottom){
      box.scrollTo({top:box.scrollTop+(r.top-c.top)-(c.height-r.height)/2,behavior:'smooth'});
    }
  }
}

function uiText(){
  return UI_TEXT[activeLang] || UI_TEXT.ko;
}

function updateUiText(){
  const t=uiText();
  const set=(id,text)=>{const el=document.getElementById(id); if(el) el.textContent=text;};
  set('demo-badge',t.demoBadge);
  set('demo-watch-label',t.demoWatch);
  set('demo-modal-missing',t.demoMissing);
  set('gate-badge',t.demoBadge);
  const noCam=(typeof gateMode!=='undefined' && gateMode==='nocam');
  set('gate-title',noCam ? t.noCamTitle : t.gateTitle);
  set('gate-btn',noCam ? t.noCamBtn : t.gateBtn);
  set('gate-close',t.gateClose);
  set('cam-demo-link',t.demoWatch);
  set('gate-demo-btn',t.demoWatch);
  const gateBody=document.getElementById('gate-body'); if(gateBody) gateBody.innerHTML=noCam ? t.noCamBody : t.gateBody;
  set('app-title',t.appTitle);
  set('app-sub',t.appSub);
  set('lang-label',t.langLabel);
  set('mode-label',t.modeLabel);
  ['ko','en','ja','zh'].forEach((lang,i)=>set(`tl-${lang}`,t.tabs[i]));
  set('hh-time',t.histTime);
  set('hh-result',t.histResult);
  set('hh-conf',t.histConf);
  set('cam-title',t.camTitle);
  set('result-title',t.resultTitle);
  set('history-title',t.historyTitle);
  set('mode-gesture',t.gestureMode);
  set('mode-number',t.numberMode);
  set('mode-hangul',t.hangulMode);
  set('mode-practice-label',t.practiceMode);
  set('practice-title',t.practiceMode);
  practiceKey='';
  renderPractice();
  set('speak-text',t.speakButton);
  set('conf-label',t.confidence);
  set('conf-text',`${lastConf}%`);
  document.getElementById('btn-pause').title=paused ? t.resume : t.pause;
  document.getElementById('cpp-status').innerHTML=
    lastCppConnected ? `<span class="cpp-on">${t.cppOn}</span>` : '';
  const camStatus=document.getElementById('cam-status');
  if(camStatus && camStatus.style.display !== 'none'){
    camStatus.textContent=t.cameraStarting;
  }
  renderGallery();
}

function setLang(lang){
  activeLang=lang;
  document.documentElement.lang=({ko:'ko',en:'en',ja:'ja',zh:'zh-CN'})[lang] || 'ko';
  currentSpeechText='';
  updateSpeakButton(false);
  document.querySelectorAll('.lang-tab').forEach((t,i)=>t.classList.toggle('active',['ko','en','ja','zh'][i]===lang));
  updateUiText();
}

function setMode(mode){
  // 체험 모드는 한글 인식을 그대로 쓰고, 그 위에 연습 진행 표시를 얹는다
  practiceOn=(mode==='practice');
  recognitionMode=practiceOn ? 'hangul' : mode;
  currentSpeechText='';
  updateSpeakButton(false);
  document.getElementById('mode-gesture').classList.toggle('active', mode==='gesture');
  document.getElementById('mode-number').classList.toggle('active', mode==='number');
  document.getElementById('mode-hangul').classList.toggle('active', mode==='hangul');
  document.getElementById('mode-practice').classList.toggle('active', practiceOn);
  document.getElementById('sub-trans').textContent='';
  galleryActiveKey='';
  practiceKey='';
  document.body.classList.toggle('practice-on', practiceOn);
  updateUiText();
}

function togglePause(){
  paused=!paused;
  document.getElementById('icon-pause').style.display=paused?'none':'block';
  document.getElementById('icon-play').style.display=paused?'block':'none';
  const t=uiText();
  document.getElementById('btn-pause').title=paused ? t.resume : t.pause;
}

async function startCamera(){
  try{
    const s=await navigator.mediaDevices.getUserMedia({video:true});
    document.getElementById('video').srcObject=s;
    document.getElementById('cam-status').style.display='none';
    document.getElementById('processed-frame').style.display='block';
  }catch(e){
    document.getElementById('cam-status').textContent=uiText().cameraStarting;
    document.getElementById('processed-frame').style.display='block';
    // 권한 거부 등으로 카메라를 못 켠 경우: 다시 안내 창(데모 영상)을 띄운다
    document.getElementById('cam-gate').classList.remove('hidden');
    setGateMode('nocam');
  }
  processFrame(); // 카메라 실패해도 항상 실행
}

async function processFrame(){
  if(paused){setTimeout(processFrame,150);return;}
  if(processing){requestAnimationFrame(processFrame);return;}
  const video=document.getElementById('video');
  const canvas=document.getElementById('canvas');

  let frameData = '';
  // C++ 서버가 없을 때만 브라우저 카메라 프레임을 보조 입력으로 전송
  if(!lastCppConnected && video.srcObject && video.readyState >= 2){
    canvas.width=320;canvas.height=240;
    canvas.getContext('2d').drawImage(video,0,0,320,240);
    frameData=canvas.toDataURL('image/jpeg',0.5);
  }

  processing=true;
  try{
    const r=await fetch('/process',{
      method:'POST',
      headers:{'Content-Type':'application/json'},
      body:JSON.stringify({frame:frameData,lang:activeLang,mode:recognitionMode})
    });
    const d=await r.json();
    lastConf=d.conf || 0;
    lastCppConnected=!!d.cpp_connected;
    const frameEl=document.getElementById('processed-frame');
    const camStatus=document.getElementById('cam-status');
    if(d.frame){
      frameEl.src=d.frame;
      frameEl.style.display='block';
      camStatus.style.display='none';
    } else if(d.error){
      camStatus.textContent=lastCppConnected ? uiText().cameraStarting : `${uiText().cameraError}: ${d.error}`;
      camStatus.style.display='block';
    }
    document.getElementById('conf-fill').style.width=lastConf+'%';
    document.getElementById('conf-text').textContent=lastConf+'%';
    document.getElementById('result-word').textContent=d.display||'—';
    const displayText=d.display||'';
    const canSpeak=lastConf>0 && isSpeakableText(displayText);
    currentSpeechText=canSpeak ? displayText : '';
    updateSpeakButton(canSpeak);
    document.getElementById('sub-trans').textContent=
      d.trans_text ? `${d.trans_label}: ${d.trans_text}` : '';
    updateGalleryActive(d);
    updatePractice(d);

    // C++ 연결 상태
    const cppEl=document.getElementById('cpp-status');
    cppEl.innerHTML=d.cpp_connected ? `<span class="cpp-on">${uiText().cppOn}</span>` : '';

    if(!d.frame && d.error){
      processing=false;
      requestAnimationFrame(processFrame);
      return;
    }

    const historyItems=d.history || [];
    const visibleHistoryItems=historyItems.filter(h=>{
      if(recognitionMode==='hangul') return h.kind.startsWith('hangul');
      if(recognitionMode==='number') return h.kind==='number';
      return h.kind==='gesture';
    });
    const rows=visibleHistoryItems.slice(0,10).map(h=>{
      const image='';
      const conf=(h.conf===null || h.conf===undefined) ? '' : `<span class="history-conf">${h.conf}%</span>`;
      return `<div class="history-row"><span class="history-time">${h.time}</span><span class="history-text">${image}${h.text}</span>${conf}</div>`;
    }).join('');
    document.getElementById('history-rows').innerHTML=rows || `<div class="history-empty">${uiText().emptyHistory}</div>`;
  }catch(e){console.error(e);}
  processing=false;
  requestAnimationFrame(processFrame);
}

// 웹캠 안내 창: 시작 버튼을 눌러야 카메라 권한을 요청하고 인식을 시작한다
// 웹캠이 없으면(또는 권한이 거부되면) 데모 영상을, 있으면 직접 체험 버튼을 보여준다
var gateMode='camera';

async function hasCamera(){
  try{
    const ds=await navigator.mediaDevices.enumerateDevices();
    return ds.some(d=>d.kind==='videoinput');
  }catch(e){ return false; }
}

function setGateMode(mode){
  gateMode=mode;
  document.querySelector('.cam-gate-card').classList.toggle('nocam',mode==='nocam');
  // 카메라가 연결되지 않았으면 '카메라 시작 중...' 문구는 숨기고 '데모 영상 보기'만 보여준다
  document.getElementById('cam-status-wrap').classList.toggle('nocam',mode==='nocam');
  updateUiText();
}

async function refreshGate(){
  setGateMode((await hasCamera()) ? 'camera' : 'nocam');
}

async function gateAction(){
  if(gateMode==='nocam'){ await refreshGate(); return; }
  enterApp();
}

// 페이지 안에서 데모 영상 보기 (헤더의 '데모 영상 보기' 버튼)
function openDemo(){
  const modal=document.getElementById('demo-modal');
  const card=modal.querySelector('.demo-modal-card');
  const v=document.getElementById('demo-modal-video');
  if(!v.getAttribute('src')){
    v.onerror=()=>card.classList.add('missing');
    v.src='/demo-video';
  }
  card.classList.remove('missing');
  modal.classList.remove('hidden');
  const p=v.play(); if(p && p.catch) p.catch(()=>{});
}

// 홈(안내 창)에서 '데모 영상 보기': 작동 화면으로 들어가면서 바로 데모 영상을 연다.
// 웹캠이 있으면 영상을 닫은 뒤 카메라를 시작해 바로 체험할 수 있게 한다.
var pendingCameraStart=false;
function goDemo(){
  pendingCameraStart=(gateMode==='camera');
  closeGate();
  openDemo();
}

function closeDemo(){
  const v=document.getElementById('demo-modal-video');
  v.pause();
  document.getElementById('demo-modal').classList.add('hidden');
  if(pendingCameraStart){ pendingCameraStart=false; startCamera(); }
}

document.addEventListener('keydown',e=>{
  if(e.key==='Escape' && !document.getElementById('demo-modal').classList.contains('hidden')) closeDemo();
});

function closeGate(){
  document.getElementById('cam-gate').classList.add('hidden');
}

// 카메라 안내 문구('카메라 시작 중...' 등)가 보이는 동안에만 그 아래 '데모 영상 보기'를 보여준다
(function(){
  const status=document.getElementById('cam-status');
  const wrap=document.getElementById('cam-status-wrap');
  const sync=()=>{ wrap.style.display=(status.style.display==='none') ? 'none' : 'flex'; };
  new MutationObserver(sync).observe(status,{attributes:true,attributeFilter:['style']});
  sync();
})();

async function enterApp(){
  document.getElementById('cam-gate').classList.add('hidden');
  await startCamera();
}

if(navigator.mediaDevices && navigator.mediaDevices.addEventListener){
  navigator.mediaDevices.addEventListener('devicechange',()=>{
    if(!document.getElementById('cam-gate').classList.contains('hidden')) refreshGate();
  });
}

// 녹화용: 주소 뒤에 ?rec=1 을 붙이면 '데모 버전입니다' 배지를 숨긴다
if(new URLSearchParams(location.search).get('rec')==='1') document.body.classList.add('rec');

updateUiText();
refreshGate();
</script>
</body>
</html>"""

if __name__ == '__main__':
    print("SignBridge 서버 시작! (C++ 소켓 연동 버전)")
    print(f"C++ 카메라 서버 대기 포트: {CPP_PORT}")
    print("브라우저: http://localhost:7860")
    app.run(host='0.0.0.0', port=7860, debug=False, threaded=True)





























