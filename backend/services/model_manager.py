import os
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class ModelManager:
    def __init__(self):
        self.model_dir = "model"
    
    def get_available_models(self):
        """사용 가능한 모델 목록 반환"""
        try:
            if not os.path.exists(self.model_dir):
                return []
            
            models = []
            for file in os.listdir(self.model_dir):
                if file.endswith(".h5"):
                    file_path = os.path.join(self.model_dir, file)
                    file_size = os.path.getsize(file_path)
                    file_time = datetime.fromtimestamp(os.path.getmtime(file_path))
                    
                    models.append({
                        "filename": file,
                        "size_mb": round(file_size / (1024 * 1024), 2),
                        "modified_time": file_time.isoformat()
                    })
            
            # 수정 시간 순으로 정렬
            models.sort(key=lambda x: x["modified_time"], reverse=True)
            return models
            
        except Exception as e:
            logger.error(f"모델 목록 조회 오류: {e}")
            return []
    
    def get_model_path(self, model_name):
        """모델 파일 경로 반환"""
        return f"{self.model_dir}/{model_name}"
    
    def model_exists(self, model_name):
        """모델 파일 존재 여부 확인"""
        return os.path.exists(self.get_model_path(model_name))