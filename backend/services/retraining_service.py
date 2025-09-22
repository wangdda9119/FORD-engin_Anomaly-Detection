import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import callbacks
from datetime import datetime
import logging
import json
import asyncio

logger = logging.getLogger(__name__)

class RetrainingService:
    def __init__(self, websocket_manager):
        self.retraining_data = []
        self.retraining_history = []
        self.retraining_threshold = 0.835
        self.websocket_manager = websocket_manager
    
    def save_retraining_data(self, X_seq, y_true, predictions):
        """재학습용 데이터 저장"""
        new_data = {
            'X': X_seq.tolist(),
            'y': y_true.tolist() if hasattr(y_true, 'tolist') else list(y_true),
            'predictions': predictions,
            'timestamp': datetime.now().isoformat()
        }
        
        self.retraining_data.append(new_data)
        
        # 최대 1000개 샘플로 제한
        if len(self.retraining_data) > 1000:
            self.retraining_data = self.retraining_data[-1000:]
        
        logger.info(f"재학습 데이터 저장 완료. 총 {len(self.retraining_data)}개 배치")
    
    def should_retrain(self, accuracy):
        """재학습 필요 여부 판단"""
        return accuracy < self.retraining_threshold and len(self.retraining_data) >= 4
    
    def perform_finetuning(self, model):
        """파인튜닝 수행"""
        if len(self.retraining_data) < 4:
            logger.warning("재학습 데이터가 부족합니다. 최소 4개 배치가 필요합니다.")
            return False, None

        try:
            logger.info("파인튜닝 시작...")
            
            retraining_start_time = datetime.now()

            # 재학습 데이터 준비
            X_retrain = []
            y_retrain = []

            for data in self.retraining_data:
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

            # 기존 모델 복사
            model_copy = tf.keras.models.clone_model(model)
            model_copy.set_weights(model.get_weights())

            # 파인튜닝 설정
            model_copy.compile(
                optimizer=keras.optimizers.Adam(1e-5),
                loss="binary_crossentropy",
                metrics=[keras.metrics.AUC(name="auc")]
            )

            # 콜백 설정
            realtime_callback = RealtimeCallback(self.websocket_manager)
            callbacks_list = [
                realtime_callback,
                callbacks.EarlyStopping(monitor='val_auc', patience=3, restore_best_weights=True),
                callbacks.ReduceLROnPlateau(monitor='val_auc', factor=0.5, patience=2, min_lr=1e-7)
            ]

            # 파인튜닝 실행
            history = model_copy.fit(
                X_train, y_train,
                validation_data=(X_val, y_val),
                epochs=10,
                batch_size=32,
                callbacks=callbacks_list,
                verbose=0
            )

            # 재학습 히스토리 저장
            retraining_end_time = datetime.now()
            retraining_duration = (retraining_end_time - retraining_start_time).total_seconds()
            
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            
            retraining_record = {
                "timestamp": retraining_start_time.isoformat(),
                "duration_seconds": retraining_duration,
                "epochs_completed": len(realtime_callback.epoch_data),
                "initial_loss": realtime_callback.epoch_data[0]['loss'] if realtime_callback.epoch_data else 0,
                "final_loss": realtime_callback.epoch_data[-1]['loss'] if realtime_callback.epoch_data else 0,
                "initial_auc": realtime_callback.epoch_data[0]['auc'] if realtime_callback.epoch_data else 0,
                "final_auc": realtime_callback.epoch_data[-1]['auc'] if realtime_callback.epoch_data else 0,
                "best_val_auc": max(history.history['val_auc']) if history.history['val_auc'] else 0,
                "model_version": f"{timestamp}.h5",
                "epoch_history": realtime_callback.epoch_data.copy(),
                "data_samples_used": len(X_retrain)
            }
            
            self.retraining_history.append(retraining_record)
            
            # 최대 10개 재학습 기록만 유지
            if len(self.retraining_history) > 10:
                self.retraining_history = self.retraining_history[-10:]

            logger.info(f"파인튜닝 완료. 최종 검증 AUC: {max(history.history['val_auc']):.4f}")

            return True, model_copy

        except Exception as e:
            logger.error(f"파인튜닝 중 오류 발생: {e}")
            return False, None
    
    def clear_data(self):
        """재학습 데이터 초기화"""
        self.retraining_data = []
        logger.info("재학습 데이터 초기화")

class RealtimeCallback(callbacks.Callback):
    def __init__(self, websocket_manager):
        self.epoch_data = []
        self.websocket_manager = websocket_manager
    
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
            asyncio.create_task(self.websocket_manager.broadcast(json.dumps({
                "type": "epoch_update",
                "data": epoch_info
            })))
        except Exception as e:
            logger.error(f"WebSocket 전송 오류: {e}")
    
    def on_train_begin(self, logs=None):
        try:
            asyncio.create_task(self.websocket_manager.broadcast(json.dumps({
                "type": "training_start",
                "message": "재학습이 시작되었습니다."
            })))
        except Exception as e:
            logger.error(f"WebSocket 전송 오류: {e}")
    
    def on_train_end(self, logs=None):
        try:
            asyncio.create_task(self.websocket_manager.broadcast(json.dumps({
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