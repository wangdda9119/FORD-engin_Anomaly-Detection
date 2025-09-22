import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from fastapi import HTTPException
import logging

logger = logging.getLogger(__name__)

class DataProcessor:
    def __init__(self):
        self.scaler = StandardScaler()
    
    def preprocess_data(self, df):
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
            
            # 라벨 정리 (-1/1 → 0/1)
            y = pd.to_numeric(y, errors='coerce')
            if set(pd.unique(y.dropna())) == {-1.0, 1.0}:
                y = (y == 1).astype(int)
            
            # 결측치 처리 (NaN → 0)
            X = X.apply(pd.to_numeric, errors='coerce').fillna(0.0)
            
            # 스케일링 (항상 새로 fit_transform)
            X_scaled = self.scaler.fit_transform(X.values)
            
            # LSTM 입력 형태로 변환
            seq_len = X_scaled.shape[1]
            n_features = 1
            X_seq = X_scaled.reshape(-1, seq_len, n_features)
            
            return X_seq, y, X.shape, X_scaled.shape
            
        except Exception as e:
            logger.error(f"데이터 전처리 중 오류 발생: {e}")
            raise HTTPException(status_code=400, detail=f"데이터 전처리 실패: {str(e)}")
    
    def calculate_batch_metrics(self, predictions, y_true):
        """배치 메트릭 계산"""
        # float32를 float로 변환
        predictions = [float(p) for p in predictions.flatten()]
        
        # 이진 분류 및 신뢰도 계산
        binary_predictions = [1 if p > 0.5 else 0 for p in predictions]
        confidence_scores = [abs(p - 0.5) * 2 for p in predictions]
        
        # 정확도 계산
        if len(y_true) > 0:
            try:
                y_numeric = pd.to_numeric(y_true, errors='coerce').fillna(0)
                y_binary = [1 if y > 0.5 else 0 for y in y_numeric]
                
                correct_predictions = sum(1 for pred, true in zip(binary_predictions, y_binary) if pred == true)
                accuracy = correct_predictions / len(binary_predictions) if len(binary_predictions) > 0 else 0
            except:
                accuracy = 0.5
        else:
            accuracy = 0.5
        
        return {
            'predictions': predictions,
            'binary_predictions': binary_predictions,
            'confidence_scores': [float(c) for c in confidence_scores],
            'accuracy': float(accuracy)
        }