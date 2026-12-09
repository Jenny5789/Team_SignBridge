<div align="center">

# SignBridge  _  실시간 수어 인식 · 다국어 번역 웹 서비스

MediaPipe·PyTorch·C++ OpenCV·Flask를 적용한 **실시간 수어 인식 웹 서비스**

**팀 4인 프로젝트 · 기간 2026.05 ~ 2026.06**

원본 저장소: [eunno-kr/Team_SignBridge](https://github.com/eunno-kr/Team_SignBridge)

**원본 대비 개선**: 화면(UI) 개편 · 체험 모드 · 웹캠 안내 창 · 데모 영상 · Docker Compose 실행 구성 · 상대 경로 적용<br>
인식 모델과 C++ 카메라 모듈은 원본 프로젝트 그대로 사용

<br>

<img src="docs/readme/signbridge_hangul.png" alt="SignBridge 한글 모드 실행 화면" width="88%">

<br>

`MediaPipe` · `PyTorch (LSTM)` · `C++ OpenCV` · `Flask` · `Docker`

</div>

---

## 1. 프로젝트 개요

웹캠으로 입력되는 손동작을 실시간으로 인식해 한국어·영어·일본어·중국어 자막으로 보여 주는 웹 서비스

- **배경**: 수어를 모르는 사람과 청각장애인 사이의 의사소통 장벽
- **문제**: 통역사 없이는 대화가 어렵고, 별도 장비가 필요한 인식 방식은 접근성이 낮음
- **기능**
  - 손 랜드마크 추출: MediaPipe가 손 관절 21개 좌표를 추출해 손가락별 색상으로 표시
  - 인식 모드 3종: 제스처 · 숫자 · 한글 자모 전환
  - 한글 입력: 인식한 자모를 쌓고 양손 동작으로 조합 · 되돌리기 · 초기화
  - 다국어 자막: 한국어 · 영어 · 일본어 · 중국어 탭 전환
  - 음성 읽기: 인식 결과를 브라우저 음성 합성(Web Speech API)으로 출력
  - 체험 모드: 문장(반갑습니다 · 파이팅 · 오랜만이야 · 부탁해요 · 미안합니다)을 고르면 따라 할 수어를 순서대로 보여 주고 진행 상황을 단계별로 표시. 인식이 안 되는 글자는 건너뛰기 버튼이나 → 키로 넘김
  - 웹캠 안내 창: 첫 화면에서 웹캠 연결을 안내하고, 웹캠이 없으면 데모 영상으로 연결
  - 데모 영상: 화면 안에서 바로 재생(`demo/demo.mp4`). 헤더에 "데모 버전입니다"를 표시하고, 주소 뒤에 `?rec=1`을 붙이면 화면 녹화용으로 표시를 숨김
  - 학습된 수어 목록: 모드별로 학습한 수어를 이미지로 보여 주고, 인식된 항목을 강조
  - 인식 기록: 시간 · 인식 결과 · 정확도를 표로 표시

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
<img src="docs/readme/signbridge_gesture.png" alt="제스처 모드 인식 화면" width="100%">
<p align="center"><b>제스처 모드 · 주먹 인식</b></p>
</td>
<td width="50%" valign="top">
<img src="docs/readme/signbridge_number.png" alt="숫자 모드 인식 화면" width="100%">
<p align="center"><b>숫자 모드 · 둘 인식</b></p>
</td>
</tr>
<tr>
<td width="50%" valign="top">
<img src="docs/readme/signbridge_hangul.png" alt="한글 모드 인식 화면" width="100%">
<p align="center"><b>한글 모드 · 자음 인식</b></p>
</td>
<td width="50%" valign="top">
<img src="docs/readme/signbridge_practice.png" alt="체험 모드 화면" width="100%">
<p align="center"><b>체험 모드 · 미안합니다 연습 (건너뛰기 · 단축키 →)</b></p>
</td>
</tr>
</table>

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
   ├─ MediaPipe ─ 손 랜드마크 21개 + 기본 제스처 7종
   ├─ 제스처 모드 ─ MediaPipe Gesture Recognizer
   ├─ 숫자 모드 ─ LSTM (mynum_model.pth)
   ├─ 한글 모드 ─ 자모 인식 모델 + 양손 명령
   └─ 체험 모드 ─ 한글 인식 + 문장 연습 진행 표시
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

### 4-3. 체험 모드

1. 연습할 문장을 선택하면 문장을 자모로 나눠 수어 이미지를 순서대로 표시
2. 한글 인식 결과가 기다리는 자모와 같으면 다음 단계로 진행
3. 다른 자모로 인식되면 입력에서 제외하고 같은 단계를 다시 안내
4. 마지막 자모까지 끝나면 두 손 모두 쥐기로 조합해 문장 완성
5. 인식이 되지 않으면 건너뛰기 버튼(단축키 →)으로 현재 자모를 넘김

- 학습된 자모만 사용하므로 학습하지 않은 `ㅔ`가 필요한 말(안녕하세요 등)은 제외
- 같은 자모가 연속되면 한 번만 입력되고 인식률이 낮은 `ㅅ`도 있어, 해당 글자가 없는 문장으로 구성

### 4-4. 모델

| 모델 | 대상 | 비고 |
|---|---|---|
| MediaPipe Gesture Recognizer | 기본 제스처 7종 | Google 사전 학습 모델 |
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

### 5-3. 체험 모드에서 오인식 자모로 진행이 막힘

- **문제점**: 잘못 인식된 자모가 입력에 남아, 맞는 수어를 해도 다음 단계로 넘어가지 못함
- **원인**: 인식된 자모를 순서대로 쌓는 구조라, 끼어든 오인식 자모가 이후 입력을 막음
- **해결 방법**: 체험 모드에서는 기다리는 자모가 아닌 인식 결과를 입력에서 제거하고, 맞는 자모가 나오면 바로 진행
- **결과**: 되돌리기 동작 없이 문장 연습 진행

### 5-4. 특정 자모(ㅅ)의 낮은 인식률

- **문제점**: `ㅅ`을 해도 인식되지 않아 체험 모드 문장이 막힘
- **원인**: `ㅅ`과 `ㅠ`의 신뢰도가 모두 약 45~48%로 비슷하고, 확정 기준(60%)에 미달
- **해결 방법**: `ㅅ`이 없는 문장으로 변경하고, 체험 모드에 건너뛰기 버튼(→ 키) 추가
- **결과**: 인식이 불안정한 글자가 있어도 문장 연습 진행 (근본 해결은 학습 데이터 보강 필요)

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

Docker Compose로 실행하려면 `docker-compose.yml`이 있는 폴더에서 아래 명령을 실행하고 http://localhost:7860 접속

```bash
docker compose up --build
```

- 모델 · 이미지 · 데모 영상 경로는 `app_with_cpp.py` 위치 기준 상대 경로 (`model/`, `image/`, `demo/`)
- 데모 영상은 `demo/demo.mp4` (없으면 `demo/demo.webm`) 를 사용, 교체 후 새로고침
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
├── demo/                   데모 영상 (demo.mp4)
├── Dockerfile              배포 구성
└── docker-compose.yml      Docker Compose 실행 구성
```

---

## 8. 참고 자료

| 대상 | 출처 | 사용 범위 |
|---|---|---|
| MediaPipe | [google-ai-edge/mediapipe](https://github.com/google-ai-edge/mediapipe) | 손 랜드마크 추출 · 기본 제스처 인식 |
| 한국 수어 영상 데이터 | [AI Hub 수어 영상](https://www.aihub.or.kr) | 단어 LSTM 학습 키포인트 |

---

<div align="center">

### SignBridge

**손으로 말하고, 글로 잇다.**

</div>
