import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import numpy as np
import os
import logging

logger = logging.getLogger(__name__)

class LSTMHybridModel:
    def __init__(self):
        self.model = None
        self.model_version = "best_hybrid.h5"
    
    def build_model(self, input_shape, base=48, heads=4, dropout=0.35, pool=2, l2=2e-4):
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

        # Dense Output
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
    
    def load_model(self):
        """모델 로드"""
        try:
            model_path = "model/origin.h5"
            
            if os.path.exists(model_path):
                self.model = tf.keras.models.load_model(model_path)
                logger.info("모델이 성공적으로 로드되었습니다.")
            else:
                logger.warning("모델 파일을 찾을 수 없습니다. 기본 모델을 생성합니다.")
                self.model = self.create_dummy_model()
                
        except Exception as e:
            logger.error(f"모델 로드 중 오류 발생: {e}")
            self.model = self.create_dummy_model()
    
    def create_dummy_model(self):
        """더미 모델 생성"""
        input_shape = (100, 1)
        return self.build_model(input_shape)
    
    def predict(self, X):
        """예측 수행"""
        if self.model is None:
            raise ValueError("모델이 로드되지 않았습니다.")
        return self.model.predict(X, verbose=0)
    
    def save_model(self, path):
        """모델 저장"""
        if self.model is None:
            raise ValueError("저장할 모델이 없습니다.")
        self.model.save(path)
        self.model_version = os.path.basename(path)
    
    def switch_model(self, model_path):
        """모델 변경"""
        if not os.path.exists(model_path):
            raise FileNotFoundError("모델 파일을 찾을 수 없습니다.")
        
        self.model = tf.keras.models.load_model(model_path)
        self.model_version = os.path.basename(model_path)
        logger.info(f"모델이 {self.model_version}으로 변경되었습니다.")
    
    def get_info(self):
        """모델 정보 반환"""
        if self.model is None:
            return {"error": "모델이 로드되지 않았습니다."}
        
        return {
            "model_loaded": True,
            "model_type": "LSTM Hybrid (Conv + Self-Attention + BiLSTM)",
            "input_shape": self.model.input_shape,
            "output_shape": self.model.output_shape,
            "total_params": self.model.count_params(),
            "model_version": self.model_version
        }