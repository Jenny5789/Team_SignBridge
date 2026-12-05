<div align="center">

# SignBridge  _  실시간 수어 인식 · 다국어 번역 웹 서비스

MediaPipe·PyTorch·C++ OpenCV·Flask를 적용한 **실시간 수어 인식 웹 서비스**

**팀 4인 프로젝트 · 기간 2026.05 ~ 2026.06**

원본 저장소: [eunno-kr/Team_SignBridge](https://github.com/eunno-kr/Team_SignBridge)

<br>

<img src="docs/readme/signbridge_hangul.png" alt="SignBridge 한글 모드 실행 화면" width="88%">

<br>

`MediaPipe` · `PyTorch (LSTM)` · `C++ OpenCV` · `Flask` · `Docker`

</div>

---

## 1. 프로젝트 개요

웹캠에 비친 손동작을 인식해 한국어·영어·일본어·중국어 자막으로 보여 주는 웹 서비스

- **배경**: 수어를 모르는 사람과 청각장애인 사이의 의사소통 장벽
- **문제**: 통역사 없이는 대화가 어렵고, 별도 장비가 필요한 인식 방식은 접근성이 낮음
- **기능**
  - 손 랜드마크 추출: MediaPipe가 손 관절 21개 좌표를 추출해 손가락별 색상으로 표시
  - 인식 모드 3종: 제스처 · 숫자 · 한글 자모 전환
  - 한글 입력: 인식한 자모를 쌓고 양손 동작으로 조합 · 되돌리기 · 초기화
  - 다국어 자막: 한국어 · 영어 · 일본어 · 중국어 탭 전환
  - 음성 읽기: 인식 결과를 브라우저 음성 합성(Web Speech API)으로 출력
  - 인식 기록 · 정확도 표시

<details>
<summary><b>용어 풀이</b></summary>

<br>

| 용어 | 뜻 |
|---|---|
| 랜드마크 | 손목·손가락 마디 등 손의 관절 위치 21개 좌표 |
| 키포인트 | 영상 프레임마다 추출한 랜드마크 좌표 묶음 |
| 시퀀스 | 연속된 프레임의 키포인트를 시간 순서로 이어 붙인 데이터 |
| LSTM | 시간 순서가 있는 데이터를 처리하는 딥러닝 모델. 동작의 흐름으로 단어 판단 |
| 슬라이딩 윈도우 | 긴 영상에서 일정 길이(30프레임)를 일정 간격으로 밀어 가며 잘라 학습 데이터를 늘리는 방식 |
| 신뢰도 | 모델이 예측 결과를 맞다고 판단한 확률 (0~100%) |

</details>

---

## 2. 주요 화면

<table>
<tr>
<td width="50%" valign="top">
<img src="docs/readme/signbridge_gesture.png" alt="제스처 인식 화면" width="100%">
<p align="center"><b>제스처 인식 · 일본어 자막</b></p>
</td>
<td width="50%" valign="top">
<img src="docs/readme/signbridge_hangul.png" alt="한글 모드 화면" width="100%">
<p align="center"><b>한글 모드 · 모음 인식</b></p>
</td>
</tr>
</table>

### 2-1. 직접 촬영한 학습 데이터

<p align="center">
  <img src="docs/readme/signbridge_dataset_sample.png" alt="직접 촬영한 한글 자음 수어 영상 일부" width="55%">
</p>

---

## 3. 서비스 구조

```
웹캠
   │
   ▼
C++ OpenCV 카메라 모듈 ─ 프레임 캡처 · JPEG 인코딩
   │  TCP 소켓 (9999)
   ▼
Python Flask 서버
   ├─ MediaPipe ─ 손 랜드마크 21개 + 기본 제스처 8종
   ├─ 제스처 모드 ─ MediaPipe Gesture Recognizer
   ├─ 숫자 모드 ─ LSTM (mynum_model.pth)
   └─ 한글 모드 ─ 자모 인식 모델 + 양손 명령
   │
   ▼
브라우저 (자막 · 정확도 · 기록 · 음성 읽기)
```

- 클라우드 배포 버전: 브라우저 카메라 프레임을 Flask 서버로 전송, Docker (Python 3.10 · gunicorn · 7860 포트), Hugging Face Spaces

---

## 4. 처리 흐름

### 4-1. 숫자 · 한글 인식

1. 선택한 모드를 프레임과 함께 서버로 전송
2. 손 랜드마크를 특징 벡터로 변환
3. 최근 30프레임을 시퀀스로 묶어 모델 입력
4. 신뢰도 60% 이상인 결과만 버퍼에 추가
5. 최근 6개 결과 중 3개 이상 같을 때 확정

### 4-2. 한글 입력 명령

| 양손 동작 | 명령 |
|---|---|
| 두 손 모두 펴기 | 초기화 |
| 두 손 모두 쥐기 | 자모 조합 |
| 왼손 펴기 + 오른손 쥐기 | 마지막 자모 삭제 |

### 4-3. 모델

| 모델 | 대상 | 비고 |
|---|---|---|
| MediaPipe Gesture Recognizer | 기본 제스처 8종 | Google 사전 학습 모델 |
| LSTM 2층 (128 → 64) | 숫자 수어 | 직접 촬영 데이터, 방향 벡터 40 + 관절 각도 15 = 55차원 |
| 자모 인식 모델 | 한글 자음 · 모음 | 방향 벡터 60 + 관절 각도 15 = 75차원 |
| LSTM 2층 (128 → 64) | 단어 수어 (동생 · 부상) | AI Hub 키포인트, 초기 버전 |

---

## 5. 트러블슈팅

### 5-1. 모델 간 인식 충돌

- **문제점**: 숫자 1이 Pointing_Up, 숫자 2가 Victory로 인식
- **원인**: 제스처 모델과 숫자 모델의 동시 동작, 손 모양이 겹침
- **해결 방법**: 제스처 · 숫자 · 한글 모드 전환 버튼 추가, 선택한 모드의 인식 로직만 실행
- **결과**: 모드 간 충돌 제거

### 5-2. 단어 LSTM의 실환경 인식 실패

- **문제점**: 검증 정확도 90.6%였으나 실제 카메라에서 인식 실패
- **원인**: AI Hub의 1인 데이터로 학습해 다른 사람 · 환경에 일반화되지 않음
- **해결 방법**: 팀원이 직접 수어를 촬영해 학습 데이터 추가
- **결과**: 직접 촬영 데이터 기반의 숫자 · 한글 인식으로 확장

---

## 6. 설치 및 실행

<details>
<summary><b>설치 및 실행 방법 보기</b></summary>
<br>

```bash
pip install -r requirements.txt
python app_with_cpp.py          # Flask 서버 → http://localhost:7860
camera_server.exe               # 새 터미널, C++ 카메라 모듈 (빌드 후 실행)
```

- 모델 · 이미지 경로는 `app_with_cpp.py` 위치 기준 상대 경로 (`model/`, `image/`)
- 한글 자모 모델: `model/kor_model_signbridge.pth`
- `camera_server.cpp`는 OpenCV(core · imgcodecs · imgproc · videoio)와 Winsock(`ws2_32`) 링크 필요, 실행 파일은 저장소에 포함하지 않음

| 항목 | 내용 |
|---|---|
| Python | 3.10 / 3.12 |
| 주요 패키지 | MediaPipe · PyTorch · OpenCV · Flask |
| 카메라 | 웹캠 |

</details>

---

## 7. 디렉터리 구성

```
Team_SignBridge/
├── app_with_cpp.py         Flask 서버 (C++ 카메라 연동, 최종)
├── app.py                  Flask 서버 (브라우저 카메라)
├── camera_server.cpp       C++ OpenCV 카메라 모듈
├── signbridge_realtime.py  로컬 카메라 실시간 인식
├── sign_train.py           단어 LSTM 학습
├── train_from_images.py    숫자 MLP 학습 (초기)
├── model/                  학습된 모델
├── image/                  수어 안내 이미지
└── Dockerfile              배포 구성
```

---

## 8. 참고 자료

| 대상 | 출처 | 사용 범위 |
|---|---|---|
| MediaPipe | [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) | 손 랜드마크 추출 · 기본 제스처 인식 |
| 한국 수어 영상 데이터 | [AI Hub 수어 영상](https://www.aihub.or.kr) | 단어 LSTM 학습 키포인트 |

- 원본 저장소: [eunno-kr/Team_SignBridge](https://github.com/eunno-kr/Team_SignBridge)

---

<div align="center">

### SignBridge

**손으로 말하고, 글로 잇다.**

</div>
