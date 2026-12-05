# Korean Receipt OCR (PaddleOCR Fine-tuning)

이 프로젝트는 한국어 영수증 인식률을 높이기 위해 **PaddleOCR(PP-OCRv3)** 모델을 파인튜닝(Fine-tuning)한 리포지토리입니다.
NVIDIA RTX 40 시리즈 GPU 환경에서 최적화된 학습 환경을 제공하며, 추론(Inference)과 학습(Training) 환경을 분리하여 관리합니다.

## 빠른 시작 (User / Inference)

단순히 OCR 기능을 사용하여 영수증을 인식하고 싶은 분들을 위한 가이드입니다.

### 1. 설치
학습에 필요한 무거운 라이브러리를 제외하고 설치합니다.

```bash
pip install -r requirements/inference.txt
```

### 2. 실행
준비된 스크립트를 통해 OCR을 수행합니다.

```bash
python main.py
```

---

## 개발자 가이드 (Developer / Training)

모델을 직접 학습시키거나 데이터셋을 추가하고 싶은 개발자 분들은 별도의 가이드를 참고해주세요.
RTX 40 시리즈(CUDA 12.x) 환경 설정, DLL 수동 설치, 데이터 전처리 등 **상세한 학습 환경 구축 방법**이 정리되어 있습니다.

**[학습 환경 구축 및 실행 가이드 보러가기](docs/TRAINING_GUIDE.md)**
