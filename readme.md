# MLOps LSTM 하이브리드 분석 시스템

실시간 재학습 기능을 갖춘 LSTM 기반 하이브리드 모델 분석 시스템입니다.

## 🏗️ 시스템 아키텍처

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Vue.js        │    │   FastAPI       │    │   TensorFlow    │
│   Frontend      │◄──►│   Backend       │◄──►│   LSTM Model    │
│                 │    │                 │    │                 │
│ • 파일 업로드    │    │ • 배치 처리      │    │ • Conv1D        │
│ • 실시간 모니터링│    │ • 정확도 계산    │    │ • Self-Attention│
│ • 그래프 시각화  │    │ • 재학습 트리거  │    │ • BiLSTM        │
│ • WebSocket     │    │ • WebSocket     │    │ • Dense         │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         └───────────────────────┼───────────────────────┘
                                 │
                    ┌─────────────────┐
                    │   Data Storage  │
                    │                 │
                    │ • CSV 데이터     │
                    │ • 모델 가중치    │
                    │ • 재학습 히스토리│
                    └─────────────────┘
```

## 🧠 LSTM 하이브리드 모델 구조

### 모델 레이어 구성
1. **입력층**: CSV 데이터 → 시퀀스 형태 변환
2. **전처리층**: 
   - AveragePooling1D (다운샘플링)
   - GaussianNoise (노이즈 추가)
3. **특징 추출층**:
   - Conv1D (5, 3 커널) + LayerNormalization
   - ReLU 활성화 + Dropout
4. **어텐션층**: MultiHeadAttention (4 헤드)
5. **순환층**: Bidirectional LSTM + Dropout
6. **풀링층**: GlobalAveragePooling + GlobalMaxPooling
7. **출력층**: Dense → Sigmoid (이진 분류)

### 하이퍼파라미터
- **Base Units**: 48
- **Attention Heads**: 4
- **Dropout Rate**: 0.35
- **L2 Regularization**: 2e-4
- **Learning Rate**: 8e-4 (초기), 1e-5 (재학습)

## 🔄 실시간 재학습 시스템

### 재학습 트리거 조건
- **배치 크기**: 100개 샘플
- **임계값**: 83.5% 정확도
- **최소 데이터**: 4개 배치 (400개 샘플)

### 재학습 프로세스
```
CSV 업로드 → 100개씩 배치 분할 → 각 배치 예측 → 정확도 계산
     ↓
정확도 < 83.5% ? → YES → 재학습 시작 → 모델 업데이트
     ↓                        ↓
    NO                   WebSocket 실시간 전송
     ↓                        ↓
다음 배치 처리            에포크별 진행상황
```

### 재학습 데이터 관리
- **데이터 저장**: 최근 1000개 배치 유지
- **훈련/검증 분할**: 80% / 20%
- **Early Stopping**: 검증 AUC 기준, patience=3
- **학습률 감소**: ReduceLROnPlateau

## 📊 성능 지표 해석

### AUC (Area Under Curve)
- **0.9 이상**: 우수한 성능
- **0.8-0.9**: 양호한 성능  
- **0.7-0.8**: 보통 성능
- **0.7 미만**: 개선 필요

### 개선도 계산
```
개선도 = 최종 AUC - 초기 AUC

예시:
초기 AUC: 0.750 → 최종 AUC: 0.823 = +0.073 (개선)
초기 AUC: 0.820 → 최종 AUC: 0.798 = -0.022 (저하)
```

### 신뢰도 점수
```
신뢰도 = |예측값 - 0.5| × 2

예시:
예측값 0.9 → 신뢰도 0.8 (높음)
예측값 0.6 → 신뢰도 0.2 (낮음)
```

## 🚀 실행 방법

### 1. 백엔드 실행
```bash
cd backend
pip install -r requirements.txt
python main.py
```

### 2. 프론트엔드 실행
```bash
cd vue-mlops
npm install
npm run dev
```

### 3. 접속
- **프론트엔드**: http://localhost:5173
- **백엔드 API**: http://localhost:8000
- **API 문서**: http://localhost:8000/docs

## 📈 시각화 기능

### 1. 데이터 개요
- **예측 분포 파이차트**: 양성/음성 비율
- **정확도 히스토그램**: 배치별 정확도 분포

### 2. 배치별 분석
- **정확도 라인차트**: 배치별 정확도 추이
- **임계값 표시**: 재학습 트리거 지점 시각화
- **상세 테이블**: 배치별 통계 정보

### 3. 실시간 재학습 모니터링
- **Loss 추이**: 훈련 손실 실시간 그래프
- **AUC 추이**: 모델 성능 실시간 그래프
- **검증 메트릭**: Validation Loss vs AUC 비교

### 4. 재학습 히스토리
- **성능 추이**: 재학습별 AUC 개선 그래프
- **통계 요약**: 총 재학습 횟수, 평균 소요시간
- **상세 기록**: 각 재학습의 시간, 에포크, 개선도

## 🔧 API 엔드포인트

### 주요 엔드포인트
- `POST /upload`: CSV 파일 업로드 및 분석
- `GET /model/info`: 모델 정보 조회
- `POST /retrain`: 수동 재학습 실행
- `GET /retraining/status`: 재학습 상태 조회
- `WS /ws/retraining`: 실시간 재학습 모니터링

### WebSocket 메시지 타입
```json
{
  "type": "training_start",
  "message": "재학습이 시작되었습니다."
}

{
  "type": "epoch_update", 
  "data": {
    "epoch": 1,
    "loss": 0.4523,
    "auc": 0.8234,
    "val_loss": 0.4891,
    "val_auc": 0.7956
  }
}

{
  "type": "training_end",
  "message": "재학습이 완료되었습니다.",
  "final_metrics": {...}
}
```

## 📁 프로젝트 구조

```
engin_vue/
├── backend/
│   ├── main.py              # FastAPI 메인 서버
│   └── requirements.txt     # Python 의존성
├── vue-mlops/
│   ├── src/
│   │   ├── App.vue         # 메인 앱 컴포넌트
│   │   └── components/
│   │       └── FileUpload.vue  # 파일 업로드 컴포넌트
│   └── package.json        # Node.js 의존성
├── data/
│   └── BaseDataSet.csv     # 기본 데이터셋
├── model/
│   └── best_hybrid.h5      # 사전 훈련된 모델
└── README.md               # 프로젝트 문서
```

## 🎯 사용 시나리오

### 1. 정상 운영
1. CSV 파일 업로드
2. 100개씩 배치 처리
3. 모든 배치가 임계값(83.5%) 이상
4. 분석 완료 및 결과 표시

### 2. 재학습 발생
1. CSV 파일 업로드  
2. 특정 배치에서 정확도 < 83.5%
3. 자동 재학습 시작
4. 실시간 진행상황 모니터링
5. 새 모델로 교체 후 분석 계속

### 3. 성능 분석
1. 재학습 히스토리 확인
2. AUC 개선 추이 분석
3. 모델 성능 패턴 파악
4. 임계값 조정 검토

## ⚙️ 설정 옵션

### 재학습 설정
```python
retraining_threshold = 0.835    # 재학습 임계값
batch_size = 100               # 배치 크기
min_retraining_batches = 4     # 최소 재학습 데이터
max_retraining_data = 1000     # 최대 저장 배치
```

### 모델 설정
```python
epochs = 10                    # 재학습 에포크
patience = 3                   # Early Stopping 인내
learning_rate = 1e-5          # 재학습 학습률
validation_split = 0.2        # 검증 데이터 비율
```

## 🔍 문제 해결

### 일반적인 문제
1. **WebSocket 연결 실패**: 백엔드 서버 상태 확인
2. **재학습 데이터 부족**: 최소 4개 배치 필요
3. **모델 로드 실패**: model/ 디렉토리에 .h5 파일 확인
4. **CSV 형식 오류**: 첫 번째 열이 라벨인지 확인

### 성능 최적화
- GPU 사용 시 TensorFlow-GPU 설치
- 배치 크기 조정으로 메모리 사용량 제어
- 임계값 조정으로 재학습 빈도 제어

---

**개발자**: SKAX를 갈 박선영 조윤서 장주한 
**버전**: 1.0.0  
**라이선스**: MIT