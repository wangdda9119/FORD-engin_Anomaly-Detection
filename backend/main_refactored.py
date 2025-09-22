from fastapi import FastAPI, File, UploadFile, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import pandas as pd
import numpy as np
import io
import logging
from datetime import datetime
import json

# 분리된 모듈들 import
from models.lstm_model import LSTMHybridModel
from services.data_processor import DataProcessor
from services.retraining_service import RetrainingService
from services.websocket_manager import ConnectionManager
from services.model_manager import ModelManager

# 로깅 설정
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="MLOps LSTM Hybrid API", version="1.0.0")

# CORS 설정
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 서비스 인스턴스 생성
websocket_manager = ConnectionManager()
lstm_model = LSTMHybridModel()
data_processor = DataProcessor()
retraining_service = RetrainingService(websocket_manager)
model_manager = ModelManager()

# 기본 데이터
base_data = None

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

@app.on_event("startup")
async def startup_event():
    """서버 시작시 모델과 데이터 로드"""
    lstm_model.load_model()
    load_base_data()

@app.get("/")
async def root():
    return {"message": "MLOps LSTM Hybrid API 서버가 실행 중입니다."}

@app.get("/health")
async def health_check():
    return {
        "status": "healthy", 
        "model_loaded": lstm_model.model is not None,
        "scaler_type": "StandardScaler (새로 생성)"
    }

@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """파일 업로드 및 LSTM 모델로 예측 (100개씩 분할)"""
    try:
        # 새 파일 업로드 시 재학습 데이터 초기화
        retraining_service.clear_data()
        
        # 파일 확장자 확인
        if not file.filename.endswith(".csv"):
            raise HTTPException(status_code=400, detail="CSV 파일만 업로드 가능합니다.")
        
        # 파일 읽기
        contents = await file.read()
        df = pd.read_csv(io.StringIO(contents.decode("utf-8")))
        
        logger.info(f"업로드된 파일: {file.filename}, 크기: {df.shape}")
        
        # 데이터 전처리
        X_seq, y_true, original_shape, processed_shape = data_processor.preprocess_data(df)
        
        # 100개씩 분할 처리
        batch_size = 100
        total_samples = len(X_seq)
        num_batches = (total_samples + batch_size - 1) // batch_size
        
        batch_results = []
        all_predictions = []
        all_binary_predictions = []
        all_confidence_scores = []
        
        retrain_triggered = False
        retrain_message = "재학습 불필요"
        
        for i in range(num_batches):
            start_idx = i * batch_size
            end_idx = min((i + 1) * batch_size, total_samples)
            
            # 배치 데이터 추출
            batch_X = X_seq[start_idx:end_idx]
            batch_y = y_true.iloc[start_idx:end_idx] if hasattr(y_true, 'iloc') else y_true[start_idx:end_idx]
            
            # 예측 수행
            batch_predictions = lstm_model.predict(batch_X)
            
            # 메트릭 계산
            metrics = data_processor.calculate_batch_metrics(batch_predictions, batch_y)
            
            # 재학습용 데이터 저장
            retraining_service.save_retraining_data(batch_X, batch_y, metrics['predictions'])
            
            # 배치 결과 저장
            batch_result = {
                "batch_number": i + 1,
                "start_index": start_idx,
                "end_index": end_idx - 1,
                "sample_count": len(metrics['predictions']),
                "accuracy": round(metrics['accuracy'], 4),
                "positive_predictions": sum(metrics['binary_predictions']),
                "average_confidence": round(float(np.mean(metrics['confidence_scores'])), 4),
                "predictions": metrics['predictions'],
                "binary_predictions": metrics['binary_predictions'],
                "confidence_scores": metrics['confidence_scores']
            }
            batch_results.append(batch_result)
            
            # 전체 결과에 추가
            all_predictions.extend(metrics['predictions'])
            all_binary_predictions.extend(metrics['binary_predictions'])
            all_confidence_scores.extend(metrics['confidence_scores'])
            
            # 재학습 필요 여부 확인
            if retraining_service.should_retrain(metrics['accuracy']) and not retrain_triggered:
                logger.warning(f"배치 {i+1}에서 정확도 {metrics['accuracy']:.4f}가 임계값 이하. 재학습 시작...")
                
                success, new_model = retraining_service.perform_finetuning(lstm_model.model)
                
                if success:
                    # 모델 저장 및 교체
                    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                    model_path = f"model/{timestamp}.h5"
                    new_model.save(model_path)
                    lstm_model.model = new_model
                    lstm_model.model_version = f"{timestamp}.h5"
                    
                    retrain_triggered = True
                    retrain_message = f"배치 {i+1}에서 재학습 완료"
                    retraining_service.clear_data()
                else:
                    retrain_message = f"배치 {i+1}에서 재학습 실패"
        
        # 전체 통계
        total_positive = sum(all_binary_predictions)
        avg_confidence = float(np.mean(all_confidence_scores))
        
        # 재학습 정보
        retrain_info = {
            "retrain_triggered": retrain_triggered,
            "retrain_message": retrain_message,
            "current_model_version": lstm_model.model_version,
            "retraining_threshold": retraining_service.retraining_threshold,
            "retraining_data_count": len(retraining_service.retraining_data),
            "retraining_history": retraining_service.retraining_history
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
                "average_confidence": round(avg_confidence, 4),
                "positive_predictions": total_positive,
                "total_predictions": total_samples,
                "positive_rate": round(total_positive / total_samples, 4) if total_samples > 0 else 0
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
    return lstm_model.get_info()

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
        if len(retraining_service.retraining_data) < 4:
            return JSONResponse({
                "success": False,
                "message": "재학습 데이터가 부족합니다. 최소 4개 배치가 필요합니다.",
                "current_data_count": len(retraining_service.retraining_data)
            })
        
        success, new_model = retraining_service.perform_finetuning(lstm_model.model)
        
        if success:
            # 모델 저장 및 교체
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_path = f"model/{timestamp}.h5"
            new_model.save(model_path)
            lstm_model.model = new_model
            lstm_model.model_version = f"{timestamp}.h5"
            
            return JSONResponse({
                "success": True,
                "message": "수동 재학습이 성공적으로 완료되었습니다.",
                "new_model_version": lstm_model.model_version,
                "retraining_data_count": len(retraining_service.retraining_data)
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
        "retraining_threshold": retraining_service.retraining_threshold,
        "current_model_version": lstm_model.model_version,
        "retraining_data_count": len(retraining_service.retraining_data),
        "model_loaded": lstm_model.model is not None,
        "last_retraining_data": retraining_service.retraining_data[-1] if retraining_service.retraining_data else None
    }

@app.get("/models")
async def get_available_models():
    """사용 가능한 모델 목록 반환"""
    try:
        models = model_manager.get_available_models()
        return {
            "models": models,
            "current_model": lstm_model.model_version
        }
    except Exception as e:
        logger.error(f"모델 목록 조회 오류: {e}")
        return {"models": [], "current_model": lstm_model.model_version}

@app.post("/models/switch")
async def switch_model(request: dict):
    """모델 변경"""
    try:
        new_model_name = request.get("model_name")
        if not new_model_name:
            raise HTTPException(status_code=400, detail="모델 이름이 필요합니다.")
        
        if not model_manager.model_exists(new_model_name):
            raise HTTPException(status_code=404, detail="모델 파일을 찾을 수 없습니다.")
        
        model_path = model_manager.get_model_path(new_model_name)
        lstm_model.switch_model(model_path)
        
        return {
            "success": True,
            "message": f"모델이 {new_model_name}으로 변경되었습니다.",
            "current_model": lstm_model.model_version
        }
        
    except Exception as e:
        logger.error(f"모델 변경 오류: {e}")
        raise HTTPException(status_code=500, detail=f"모델 변경 실패: {str(e)}")

@app.websocket("/ws/retraining")
async def websocket_endpoint(websocket: WebSocket):
    """재학습 실시간 모니터링 WebSocket"""
    await websocket_manager.connect(websocket)
    try:
        # 연결 확인 메시지 전송
        await websocket_manager.send_personal_message(json.dumps({
            "type": "connection",
            "message": "WebSocket 연결이 성공적으로 설정되었습니다."
        }), websocket)
        
        while True:
            data = await websocket.receive_text()
            
    except WebSocketDisconnect:
        websocket_manager.disconnect(websocket)
        logger.info("WebSocket 연결이 종료되었습니다.")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main_refactored:app", host="127.0.0.1", port=8021, reload=False)