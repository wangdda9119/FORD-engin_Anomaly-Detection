from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers, callbacks
from sklearn.preprocessing import StandardScaler
import io
import os
import logging
import pickle
from datetime import datetime
import json
import asyncio
from typing import List

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="MLOps LSTM Hybrid API", version="1.0.0")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:8080", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 전역 변수
model = None
scaler = None
base_data = None
retraining_threshold = 0.835  # 83% 정확도 임계값
retraining_data = []  # 재학습용 데이터 저장
model_version = "best_hybrid.h5"  # 현재 모델 버전
retraining_history = []  # 재학습 히스토리 저장

# WebSocket 연결 관리
class ConnectionManager:
    def __init__(self):
        self.active_connections: List[WebSocket] = []

    async def connect(self, websocket: WebSocket):
        await websocket.accept()
        self.active_connections.append(websocket)

    def disconnect(self, websocket: WebSocket):
        self.active_connections.remove(websocket)

    async def send_personal_message(self, message: str, websocket: WebSocket):
        await websocket.send_text(message)

    async def broadcast(self, message: str):
        for connection in self.active_connections:
            try:
                await connection.send_text(message)
            except:
                # 연결이 끊어진 경우 제거
                self.active_connections.remove(connection)

manager = ConnectionManager()

# 실시간 재학습 콜백
class RealtimeCallback(callbacks.Callback):
    def __init__(self):
        self.epoch_data = []
    
    def on_epoch_end(self, epoch, logs=None):
        if logs is None:
            logs = {}
        
        epoch_info = {
            "epoch": epoch + 1,
            "loss": float(logs.get('loss', 0)),
            "auc": float(logs.get('auc', 0)),
            "val_loss": float(logs.get('val_loss', 0)),
            "val_auc": float(logs.get('val_auc', 0)),
            "timestamp": datetime.now().isoformat()
        }
        
        self.epoch_data.append(epoch_info)
        
        # WebSocket으로 실시간 전송
        try:
            asyncio.create_task(manager.broadcast(json.dumps({
                "type": "epoch_update",
                "data": epoch_info
            })))
        except Exception as e:
            logger.error(f"WebSocket 전송 오류: {e}")
        
        logger.info(f"Epoch {epoch + 1}: loss={logs.get('loss', 0):.4f}, auc={logs.get('auc', 0):.4f}, val_loss={logs.get('val_loss', 0):.4f}, val_auc={logs.get('val_auc', 0):.4f}")
    
    def on_train_begin(self, logs=None):
        try:
            asyncio.create_task(manager.broadcast(json.dumps({
                "type": "training_start",
                "message": "재학습이 시작되었습니다."
            })))
        except Exception as e:
            logger.error(f"WebSocket 전송 오류: {e}")
    
    def on_train_end(self, logs=None):
        try:
            asyncio.create_task(manager.broadcast(json.dumps({
                "type": "training_end",
                "message": "재학습이 완료되었습니다.",
                "final_metrics": {
                    "final_loss": float(logs.get('loss', 0)) if logs else 0,
                    "final_auc": float(logs.get('auc', 0)) if logs else 0,
                    "final_val_loss": float(logs.get('val_loss', 0)) if logs else 0,
                    "final_val_auc": float(logs.get('val_auc', 0)) if logs else 0
                }
            })))
        except Exception as e:
            logger.error(f"WebSocket 전송 오류: {e}")

def build_hybrid_model(input_shape, base=48, heads=4, dropout=0.35, pool=2, l2=2e-4):
    """LSTM 기반 하이브리드 모델 (Conv + Self-Attn + BiLSTM)"""
    inputs = keras.Input(shape=input_shape)
    x = inputs

    # 1D 평균 풀링 + 가우시안 노이즈
    if pool and pool > 1:
        x = layers.AveragePooling1D(pool_size=pool)(x)
    x = layers.GaussianNoise(0.03)(x)

    # Conv 블록 (특징 추출)
    x = layers.Conv1D(base, 5, padding="same")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Conv1D(base, 3, padding="same")(x)
    x = layers.LayerNormalization()(x)
    x = layers.Activation("relu")(x)
    x = layers.Dropout(dropout)(x)

    # Self-Attention 블록
    attn = layers.MultiHeadAttention(num_heads=heads, key_dim=max(8, base//heads))(x, x)
    x = layers.Add()([x, attn])
    x = layers.LayerNormalization()(x)

    # BiLSTM 블록
    x = layers.Bidirectional(layers.LSTM(base, return_sequences=True, recurrent_dropout=0.1))(x)
    x = layers.Dropout(dropout)(x)

    # Global Pooling (평균 + 최대)
    x_avg = layers.GlobalAveragePooling1D()(x)
    x_max = layers.GlobalMaxPooling1D()(x)
    x = layers.Concatenate()([x_avg, x_max])

    # Dense  Output
    x = layers.Dense(base//2, activation="relu", kernel_regularizer=regularizers.l2(l2))(x)
    x = layers.Dropout(dropout)(x)
    outputs = layers.Dense(1, activation="sigmoid")(x)

    model = keras.Model(inputs, outputs)
    model.compile(
        optimizer=keras.optimizers.Adam(8e-4),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")]
    )
    return model

def load_model():
    """모델 로드"""
    global model, scaler
    try:
        model_path = "model/origin.h5"
        
        if os.path.exists(model_path):
            model = tf.keras.models.load_model(model_path)
            logger.info("모델이 성공적으로 로드되었습니다.")
        else:
            logger.warning("모델 파일을 찾을 수 없습니다. 기본 모델을 생성합니다.")
            # 기본 모델 생성 (실제 사용시에는 실제 모델로 교체)
            model = create_dummy_model()
        
        # 스케일러는 항상 새로 생성
        scaler = StandardScaler()
        logger.info("StandardScaler가 새로 생성되었습니다.")
        
    except Exception as e:
        logger.error(f"모델 로드 중 오류 발생: {e}")
        model = create_dummy_model()
        scaler = StandardScaler()

def create_dummy_model():
    """더미 모델 생성 (실제 모델이 없을 때 사용)"""
    # 기본 입력 형태로 모델 생성
    input_shape = (100, 1)  # 기본 시퀀스 길이
    return build_hybrid_model(input_shape)

def save_retraining_data(X_seq, y_true, predictions):
    """재학습용 데이터 저장"""
    global retraining_data
    
    # 최근 1000개 샘플만 유지 (메모리 효율성)
    new_data = {
        'X': X_seq.tolist(),
        'y': y_true.tolist() if hasattr(y_true, 'tolist') else list(y_true),
        'predictions': predictions,
        'timestamp': datetime.now().isoformat()
    }
    
    retraining_data.append(new_data)
    
    # 최대 1000개 샘플로 제한
    if len(retraining_data) > 1000:
        retraining_data = retraining_data[-1000:]
    
    logger.info(f"재학습 데이터 저장 완료. 총 {len(retraining_data)}개 배치")

def perform_finetuning():
    """파인튜닝 수행"""
    global model, model_version, retraining_history

    if len(retraining_data) < 4:  # 최소 4개 배치 필요 (400개 데이터)
        logger.warning("재학습 데이터가 부족합니다. 최소 4개 배치가 필요합니다.")
        return False

    try:
        logger.info("파인튜닝 시작...")
        
        # 재학습 시작 시간 기록
        retraining_start_time = datetime.now()

        # 재학습 데이터 준비
        X_retrain = []
        y_retrain = []

        for data in retraining_data:  # 모든 배치 사용
            X_retrain.extend(data['X'])
            y_retrain.extend(data['y'])

        X_retrain = np.array(X_retrain)
        y_retrain = np.array(y_retrain)

        # 데이터 분할 (80% 훈련, 20% 검증)
        split_idx = int(len(X_retrain) * 0.8)
        X_train = X_retrain[:split_idx]
        X_val = X_retrain[split_idx:]
        y_train = y_retrain[:split_idx]
        y_val = y_retrain[split_idx:]

        # 기존 모델 복사 (가중치 보존)
        model_copy = tf.keras.models.clone_model(model)
        model_copy.set_weights(model.get_weights())

        # 파인튜닝 설정
        model_copy.compile(
            optimizer=keras.optimizers.Adam(1e-5),  # 낮은 학습률
            loss="binary_crossentropy",
            metrics=[keras.metrics.AUC(name="auc")]
        )

        # 콜백 설정
        realtime_callback = RealtimeCallback()
        callbacks_list = [
            realtime_callback,
            callbacks.EarlyStopping(monitor='val_auc', patience=3, restore_best_weights=True),
            callbacks.ReduceLROnPlateau(monitor='val_auc', factor=0.5, patience=2, min_lr=1e-7)
        ]

        # 파인튜닝 실행
        history = model_copy.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=10,  # 적은 에포크
            batch_size=32,
            callbacks=callbacks_list,
            verbose=0  # 콘솔 출력 최소화
        )

        # 새로운 모델 버전 저장
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        new_model_path = f"model/{timestamp}.h5"
        model_copy.save(new_model_path)

        # 모델 교체
        model = model_copy
        model_version = f"{timestamp}.h5"
        
        # 재학습 히스토리 저장
        retraining_end_time = datetime.now()
        retraining_duration = (retraining_end_time - retraining_start_time).total_seconds()
        
        retraining_record = {
            "timestamp": retraining_start_time.isoformat(),
            "duration_seconds": retraining_duration,
            "epochs_completed": len(realtime_callback.epoch_data),
            "initial_loss": realtime_callback.epoch_data[0]['loss'] if realtime_callback.epoch_data else 0,
            "final_loss": realtime_callback.epoch_data[-1]['loss'] if realtime_callback.epoch_data else 0,
            "initial_auc": realtime_callback.epoch_data[0]['auc'] if realtime_callback.epoch_data else 0,
            "final_auc": realtime_callback.epoch_data[-1]['auc'] if realtime_callback.epoch_data else 0,
            "best_val_auc": max(history.history['val_auc']) if history.history['val_auc'] else 0,
            "model_version": model_version,
            "epoch_history": realtime_callback.epoch_data.copy(),
            "data_samples_used": len(X_retrain)
        }
        
        retraining_history.append(retraining_record)
        
        # 최대 10개 재학습 기록만 유지
        if len(retraining_history) > 10:
            retraining_history = retraining_history[-10:]

        logger.info(f"파인튜닝 완료. 새 모델 저장: {new_model_path}")
        logger.info(f"최종 검증 AUC: {max(history.history['val_auc']):.4f}")

        return True

    except Exception as e:
        logger.error(f"파인튜닝 중 오류 발생: {e}")
        return False



def load_base_data():
    """기본 데이터 로드"""
    global base_data
    try:
        data_path = "data/BaseDataSet.csv"
        if os.path.exists(data_path):
            base_data = pd.read_csv(data_path)
            logger.info("기본 데이터가 성공적으로 로드되었습니다.")
        else:
            logger.warning("기본 데이터 파일을 찾을 수 없습니다.")
            # 더미 데이터 생성
            base_data = pd.DataFrame({
                "feature1": np.random.randn(100),
                "feature2": np.random.randn(100),
                "target": np.random.randint(0, 2, 100)
            })
    except Exception as e:
        logger.error(f"기본 데이터 로드 중 오류 발생: {e}")
        base_data = pd.DataFrame({
            "feature1": np.random.randn(100),
            "feature2": np.random.randn(100),
            "target": np.random.randint(0, 2, 100)
        })

def preprocess_data(df):
    """데이터 전처리 (LSTM 모델용)"""
    try:
        # 불필요한 컬럼 제거
        df = df.loc[:, ~df.columns.astype(str).str.startswith('Unnamed')]
        
        # 타깃과 피처 분리
        if 0 in df.columns:
            y = df[0]
            X = df.drop(columns=[0])
        else:
            y = df.iloc[:, 0]
            X = df.iloc[:, 1:]
            X.columns = range(1, X.shape[1] + 1)
        
        # 라벨 정리 (-1/1  0/1)
        y = pd.to_numeric(y, errors='coerce')
        if set(pd.unique(y.dropna())) == {-1.0, 1.0}:
            y = (y == 1).astype(int)
        
        # 결측치 처리 (NaN  0)
        X = X.apply(pd.to_numeric, errors='coerce').fillna(0.0)
        
        # 스케일링 (항상 새로 fit_transform)
        X_scaled = scaler.fit_transform(X.values)
        
        # LSTM 입력 형태로 변환
        seq_len = X_scaled.shape[1]
        n_features = 1
        X_seq = X_scaled.reshape(-1, seq_len, n_features)
        
        return X_seq, y, X.shape, X_scaled.shape
        
    except Exception as e:
        logger.error(f"데이터 전처리 중 오류 발생: {e}")
        raise HTTPException(status_code=400, detail=f"데이터 전처리 실패: {str(e)}")

@app.on_event("startup")
async def startup_event():
    """서버 시작시 모델과 데이터 로드"""
    load_model()
    load_base_data()

@app.get("/")
async def root():
    return {"message": "MLOps LSTM Hybrid API 서버가 실행 중입니다."}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "model_loaded": model is not None,
        "scaler_type": "StandardScaler (새로 생성)"
    }

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """파일 업로드 및 LSTM 모델로 예측 (100개씩 분할)"""
    global retraining_data
    
    try:
        # 새 파일 업로드 시 재학습 데이터 초기화
        retraining_data = []
        logger.info("새 파일 업로드로 인한 재학습 데이터 초기화")
        
        # 파일 확장자 확인
        if not file.filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="CSV 파일만 업로드 가능합니다.")
        
        # 파일 읽기
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
        
        logger.info(f"업로드된 파일: {file.filename}, 크기: {df.shape}")
        
        # 데이터 전처리
        X_seq, y_true, original_shape, processed_shape = preprocess_data(df)
        
        # 100개씩 분할
        batch_size = 100
        total_samples = len(X_seq)
        num_batches = (total_samples + batch_size - 1) // batch_size  # 올림 계산
        
        batch_results = []
        all_predictions = []
        all_binary_predictions = []
        all_confidence_scores = []
        
        # 모델 예측
        if model is not None:
            retrain_triggered = False
            retrain_message = "재학습 불필요"
            
            for i in range(num_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, total_samples)
                
                # 배치 데이터 추출
                batch_X = X_seq[start_idx:end_idx]
                batch_y = y_true.iloc[start_idx:end_idx] if hasattr(y_true, 'iloc') else y_true[start_idx:end_idx]
                
                # 예측 수행
                batch_predictions = model.predict(batch_X, verbose=0)
                batch_predictions = batch_predictions.flatten()
                
                # float32를 float로 변환
                batch_predictions = [float(p) for p in batch_predictions]
                
                # 이진 분류 및 신뢰도 계산
                batch_binary = [1 if p > 0.5 else 0 for p in batch_predictions]
                batch_confidence = [abs(p - 0.5) * 2 for p in batch_predictions]
                
                # 정확도 계산 (실제 라벨이 있는 경우)
                if len(batch_y) > 0:
                    try:
                        # 라벨을 숫자로 변환
                        batch_y_numeric = pd.to_numeric(batch_y, errors='coerce').fillna(0)
                        batch_y_binary = [1 if y > 0.5 else 0 for y in batch_y_numeric]
                        
                        # 정확도 계산
                        correct_predictions = sum(1 for pred, true in zip(batch_binary, batch_y_binary) if pred == true)
                        accuracy = correct_predictions / len(batch_binary) if len(batch_binary) > 0 else 0
                        
                        # 재학습용 데이터 저장
                        save_retraining_data(batch_X, batch_y_numeric, batch_predictions)
                        
                    except:
                        accuracy = 0.5  # 라벨 처리 실패시 기본값
                else:
                    accuracy = 0.5
                
                # 배치 결과 저장
                batch_result = {
                    "batch_number": i + 1,
                    "start_index": start_idx,
                    "end_index": end_idx - 1,
                    "sample_count": len(batch_predictions),
                    "accuracy": round(float(accuracy), 4),
                    "positive_predictions": sum(batch_binary),
                    "average_confidence": round(float(np.mean(batch_confidence)), 4),
                    "predictions": batch_predictions,
                    "binary_predictions": batch_binary,
                    "confidence_scores": [float(c) for c in batch_confidence]
                }
                batch_results.append(batch_result)
                
                # 전체 결과에 추가
                all_predictions.extend(batch_predictions)
                all_binary_predictions.extend(batch_binary)
                all_confidence_scores.extend([float(c) for c in batch_confidence])
                
                # 배치별 정확도 확인 및 즉시 재학습 판단
                if accuracy < retraining_threshold and not retrain_triggered:
                    logger.warning(f"배치 {i+1}에서 정확도 {accuracy:.4f}가 임계값 {retraining_threshold} 이하. 재학습 시작...")
                    logger.info(f"현재 재학습 데이터: {len(retraining_data)}개 배치 (현재 파일에서만)")
                    
                    # 재학습 수행
                    success = perform_finetuning()
                    
                    if success:
                        retrain_triggered = True
                        retrain_message = f"배치 {i+1}에서 재학습 완료"
                        logger.info(f"배치 {i+1}에서 재학습 완료. 새 모델로 교체됨")
                        # 재학습 후 데이터 초기화 (메모리 절약)
                        retraining_data = []
                        logger.info("재학습 완료 후 데이터 초기화")
                    else:
                        retrain_message = f"배치 {i+1}에서 재학습 실패"
                        logger.error(f"배치 {i+1}에서 재학습 실패")
            
            # 전체 통계
            total_positive = sum(all_binary_predictions)
            avg_confidence = float(np.mean(all_confidence_scores))
            
        else:
            # 모델이 없는 경우 기본값
            for i in range(num_batches):
                start_idx = i * batch_size
                end_idx = min((i + 1) * batch_size, total_samples)
                batch_size_actual = end_idx - start_idx
                
                batch_result = {
                    "batch_number": i + 1,
                    "start_index": start_idx,
                    "end_index": end_idx - 1,
                    "sample_count": batch_size_actual,
                    "accuracy": 0.5,
                    "positive_predictions": batch_size_actual // 2,
                    "average_confidence": 0.5,
                    "predictions": [0.5] * batch_size_actual,
                    "binary_predictions": [0] * batch_size_actual,
                    "confidence_scores": [0.5] * batch_size_actual
                }
                batch_results.append(batch_result)
            
            all_predictions = [0.5] * total_samples
            all_binary_predictions = [0] * total_samples
            all_confidence_scores = [0.5] * total_samples
            total_positive = 0
            avg_confidence = 0.5
        
        # 재학습 정보 추가
        retrain_info = {
            "retrain_triggered": retrain_triggered if 'retrain_triggered' in locals() else False,
            "retrain_message": retrain_message if 'retrain_message' in locals() else "재학습 불필요",
            "current_model_version": model_version,
            "retraining_threshold": retraining_threshold,
            "retraining_data_count": len(retraining_data),
            "retraining_history": retraining_history
        }
        
        return JSONResponse({
            "filename": file.filename,
            "original_shape": original_shape,
            "processed_shape": processed_shape,
            "sequence_length": X_seq.shape[1],
            "total_samples": total_samples,
            "num_batches": num_batches,
            "batch_size": batch_size,
            "batch_results": batch_results,
            "overall_statistics": {
                "average_confidence": round(float(avg_confidence), 4),
                "positive_predictions": total_positive,
                "total_predictions": total_samples,
                "positive_rate": round(float(total_positive / total_samples), 4) if total_samples > 0 else 0
            },
            "retraining_info": retrain_info,
            "message": f"LSTM 하이브리드 모델로 파일이 {num_batches}개 배치로 성공적으로 분석되었습니다."
        })
        
    except Exception as e:
        logger.error(f"파일 처리 중 오류 발생: {e}")
        raise HTTPException(status_code=500, detail=f"파일 처리 실패: {str(e)}")

@app.get("/model/info")
async def get_model_info():
    """모델 정보 반환"""
    if model is None:
        return {"error": "모델이 로드되지 않았습니다."}
    
    return {
        "model_loaded": True,
        "model_type": "LSTM Hybrid (Conv + Self-Attention + BiLSTM)",
        "input_shape": model.input_shape,
        "output_shape": model.output_shape,
        "total_params": model.count_params(),
        "scaler_type": "StandardScaler (새로 생성)"
    }

@app.get("/data/info")
async def get_data_info():
    """기본 데이터 정보 반환"""
    if base_data is None:
        return {"error": "기본 데이터가 로드되지 않았습니다."}
    
    return {
        "data_loaded": True,
        "shape": base_data.shape,
        "columns": base_data.columns.tolist(),
        "sample": base_data.head().to_dict("records")
    }

@app.post("/retrain")
async def manual_retrain():
    """수동 재학습 실행"""
    try:
        if len(retraining_data) < 4:
            return JSONResponse({
                "success": False,
                "message": "재학습 데이터가 부족합니다. 최소 4개 배치가 필요합니다.",
                "current_data_count": len(retraining_data)
            })
        
        success = perform_finetuning()
        
        if success:
            return JSONResponse({
                "success": True,
                "message": "수동 재학습이 성공적으로 완료되었습니다.",
                "new_model_version": model_version,
                "retraining_data_count": len(retraining_data)
            })
        else:
            return JSONResponse({
                "success": False,
                "message": "재학습 중 오류가 발생했습니다."
            })
            
    except Exception as e:
        logger.error(f"수동 재학습 중 오류 발생: {e}")
        return JSONResponse({
            "success": False,
            "message": f"재학습 실패: {str(e)}"
        })

@app.get("/retraining/status")
async def get_retraining_status():
    """재학습 상태 정보 반환"""
    return {
        "retraining_threshold": retraining_threshold,
        "current_model_version": model_version,
        "retraining_data_count": len(retraining_data),
        "model_loaded": model is not None,
        "last_retraining_data": retraining_data[-1] if retraining_data else None
    }

@app.get("/models")
async def get_available_models():
    """사용 가능한 모델 목록 반환"""
    try:
        model_dir = "model"
        if not os.path.exists(model_dir):
            return {"models": [], "current_model": model_version}
        
        models = []
        for file in os.listdir(model_dir):
            if file.endswith(".h5"):
                file_path = os.path.join(model_dir, file)
                file_size = os.path.getsize(file_path)
                file_time = datetime.fromtimestamp(os.path.getmtime(file_path))
                
                models.append({
                    "filename": file,
                    "size_mb": round(file_size / (1024 * 1024), 2),
                    "modified_time": file_time.isoformat()
                })
        
        # 수정 시간 순으로 정렬
        models.sort(key=lambda x: x["modified_time"], reverse=True)
        
        return {
            "models": models,
            "current_model": model_version
        }
    except Exception as e:
        logger.error(f"모델 목록 조회 오류: {e}")
        return {"models": [], "current_model": model_version}

@app.post("/models/switch")
async def switch_model(request: dict):
    """모델 변경"""
    global model, model_version
    
    try:
        new_model_name = request.get("model_name")
        if not new_model_name:
            raise HTTPException(status_code=400, detail="모델 이름이 필요합니다.")
        
        model_path = f"model/{new_model_name}"
        if not os.path.exists(model_path):
            raise HTTPException(status_code=404, detail="모델 파일을 찾을 수 없습니다.")
        
        # 모델 로드
        model = tf.keras.models.load_model(model_path)
        model_version = new_model_name
        
        logger.info(f"모델이 {new_model_name}으로 변경되었습니다.")
        
        return {
            "success": True,
            "message": f"모델이 {new_model_name}으로 변경되었습니다.",
            "current_model": model_version
        }
        
    except Exception as e:
        logger.error(f"모델 변경 오류: {e}")
        raise HTTPException(status_code=500, detail=f"모델 변경 실패: {str(e)}")

@app.websocket("/ws/retraining")
async def websocket_endpoint(websocket: WebSocket):
    """재학습 실시간 모니터링 WebSocket"""
    await manager.connect(websocket)
    try:
        # 연결 확인 메시지 전송
        await manager.send_personal_message(json.dumps({
            "type": "connection",
            "message": "WebSocket 연결이 성공적으로 설정되었습니다."
        }), websocket)
        
        while True:
            # 클라이언트로부터 메시지 수신 (필요시)
            data = await websocket.receive_text()
            # 여기서는 단방향 통신이므로 특별한 처리 없음
            
    except WebSocketDisconnect:
        manager.disconnect(websocket)
        logger.info("WebSocket 연결이 종료되었습니다.")

@app.post("/retrain")
def retrain_model(batch_data: UploadFile = File(...)):
    """임계값 이하 배치 발견 시 테스트 중단 및 해당 지점까지 데이터로 파인튜닝"""
    global model, retraining_data

    try:
        # 업로드된 데이터 읽기
        content = batch_data.file.read()
        df = pd.read_csv(io.StringIO(content.decode("utf-8")))

        # 데이터 전처리
        processed_data = preprocess_data(df)
        X_seq = processed_data['X']
        y_true = processed_data['y']

        # 모델 예측
        predictions = model.predict(X_seq)
        accuracy = np.mean((predictions > 0.5).flatten() == y_true)

        logger.info(f"배치 정확도: {accuracy:.4f}")

        # 임계값 이하 배치 발견 시 중단
        if accuracy < retraining_threshold:
            logger.warning("임계값 이하 배치 발견. 테스트 중단.")

            # 데이터 추가 (해당 배치까지의 데이터만 사용)
            retraining_data.clear()  # 기존 데이터 초기화
            retraining_data.append({
                'X': X_seq.tolist(),
                'y': y_true.tolist(),
                'predictions': predictions.tolist(),
                'timestamp': datetime.now().isoformat()
            })

            # 파인튜닝
            if perform_finetuning():
                logger.info("모델이 성공적으로 재학습되었습니다.")
            else:
                raise HTTPException(status_code=500, detail="재학습 실패")

            # 모델 저장
            timestamp = datetime.now().strftime("%Y%m%d")
            model_path = f"model/{timestamp}.h5"
            model.save(model_path)
            logger.info(f"모델이 저장되었습니다: {model_path}")

            # 초기화
            load_model()
            return JSONResponse(content={"message": "모델이 재학습 및 저장되었습니다.", "model_path": model_path})

        return JSONResponse(content={"message": "배치가 임계값을 초과했습니다. 재학습이 필요하지 않습니다."})

    except Exception as e:
        logger.error(f"재학습 중 오류 발생: {e}")
        raise HTTPException(status_code=500, detail="재학습 중 오류 발생")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8021, reload=False)
