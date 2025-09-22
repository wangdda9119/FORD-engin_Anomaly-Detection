<template>
  <div class="file-upload-container">
    <div class="main-title">
      <div class="engine-badge">⚙️</div>
      <h2>FORD 엔진 진동 데이터 기반 CBM분석 서비스</h2>
      <p class="subtitle">Advanced LSTM-based Condition Monitoring for Ford Engines</p>
    </div>
    
    <!-- 모델 선택 섹션 -->
    <div class="model-selection-section">
      <h3>🎯 모델 선택</h3>
      <div class="model-selector">
        <div class="current-model">
          <span class="label">현재 모델:</span>
          <span class="current-model-name">{{ currentModel }}</span>
        </div>
        <div class="model-dropdown">
          <select v-model="selectedModel" @change="switchModel" :disabled="uploading">
            <option v-for="model in availableModels" :key="model.filename" :value="model.filename">
              {{ model.filename }} ({{ model.size_mb }}MB)
            </option>
          </select>
        </div>
      </div>
    </div>
    
    <div class="upload-area" @drop="handleDrop" @dragover="handleDragOver" @dragleave="handleDragLeave">
      <div v-if="!file" class="upload-placeholder">
        <i class="upload-icon">📁</i>
        <p>CSV 파일을 드래그하거나 클릭하여 업로드하세요</p>
        <input 
          type="file" 
          ref="fileInput" 
          @change="handleFileSelect" 
          accept=".csv"
          style="display: none"
        >
        <button @click="$refs.fileInput.click()" class="upload-button">
          파일 선택
        </button>
      </div>
      <div v-else class="file-selected">
        <i class="file-icon">📄</i>
        <span class="file-name">{{ file.name }}</span>
        <button @click="removeFile" class="remove-button"></button>
      </div>
    </div>
    
    <div v-if="file" class="upload-actions">
      <button @click="uploadFile" :disabled="uploading" class="submit-button">
        {{ uploading ? '🔄 분석 중...' : '🚀 LSTM 모델로 분석하기' }}
      </button>
    </div>
    
    <!-- 모델 정보 섹션 -->
    <div v-if="modelInfo" class="model-info">
      <h3>🧠 모델 정보</h3>
      <div class="info-grid">
        <div class="info-item">
          <span class="label">모델 타입:</span>
          <span class="value">{{ modelInfo.model_type }}</span>
        </div>
        <div class="info-item">
          <span class="label">파라미터 수:</span>
          <span class="value">{{ modelInfo.total_params?.toLocaleString() }}개</span>
        </div>
        <div class="info-item">
          <span class="label">입력 형태:</span>
          <span class="value">{{ modelInfo.input_shape }}</span>
        </div>
        <div class="info-item">
          <span class="label">스케일러:</span>
          <span class="value">{{ modelInfo.scaler_loaded ? '✅ 로드됨' : '❌ 없음' }}</span>
        </div>
      </div>
    </div>
    
    <!-- 분석 결과 섹션 -->
    <div v-if="result" class="result-container">
      <h3>📊 분석 결과</h3>
      
      <!-- 기본 정보 -->
      <div class="result-info">
        <div class="info-card">
          <h4>📁 파일 정보</h4>
          <p><strong>파일명:</strong> {{ result.filename }}</p>
          <p><strong>원본 크기:</strong> {{ result.original_shape[0] }}행  {{ result.original_shape[1] }}열</p>
          <p><strong>전처리 후:</strong> {{ result.processed_shape[0] }}행  {{ result.processed_shape[1] }}열</p>
          <p><strong>시퀀스 길이:</strong> {{ result.sequence_length }}</p>
        </div>
        
        <div class="info-card">
          <h4>📈 통계 정보</h4>
          <p><strong>총 샘플 수:</strong> {{ result.total_samples }}개</p>
          <p><strong>배치 수:</strong> {{ result.num_batches }}개</p>
          <p><strong>배치 크기:</strong> {{ result.batch_size }}개</p>
          <p><strong>양성 예측:</strong> {{ result.overall_statistics.positive_predictions }}개</p>
          <p><strong>양성 비율:</strong> {{ (result.overall_statistics.positive_rate * 100).toFixed(1) }}%</p>
          <p><strong>평균 신뢰도:</strong> {{ (result.overall_statistics.average_confidence * 100).toFixed(1) }}%</p>
        </div>
      </div>
      
      <!-- 배치별 정확도 테이블 -->
      <div class="batch-results-section">
        <h4>📊 배치별 분석 결과 (100개씩 분할)</h4>
        <div class="table-container">
          <table class="batch-table">
            <thead>
              <tr>
                <th>배치 번호</th>
                <th>샘플 범위</th>
                <th>샘플 수</th>
                <th>정확도</th>
                <th>양성 예측</th>
                <th>평균 신뢰도</th>
                <th>상태</th>
              </tr>
            </thead>
            <tbody>
              <tr v-for="batch in result.batch_results" :key="batch.batch_number">
                <td class="batch-number">{{ batch.batch_number }}</td>
                <td class="sample-range">{{ batch.start_index }}-{{ batch.end_index }}</td>
                <td class="sample-count">{{ batch.sample_count }}개</td>
                <td class="accuracy-cell">
                  <div class="accuracy-display">
                    <span class="accuracy-value">{{ (batch.accuracy * 100).toFixed(1) }}%</span>
                    <div class="accuracy-bar">
                      <div 
                        class="accuracy-fill" 
                        :style="{ width: (batch.accuracy * 100) + '%' }"
                        :class="getAccuracyClass(batch.accuracy)"
                      ></div>
                    </div>
                  </div>
                </td>
                <td class="positive-count">{{ batch.positive_predictions }}개</td>
                <td class="confidence-cell">
                  <div class="confidence-display">
                    <span class="confidence-value">{{ (batch.average_confidence * 100).toFixed(1) }}%</span>
                    <div class="confidence-bar">
                      <div 
                        class="confidence-fill" 
                        :style="{ width: (batch.average_confidence * 100) + '%' }"
                      ></div>
                    </div>
                  </div>
                </td>
                <td>
                  <span :class="['status-badge', getBatchStatusClass(batch.accuracy, batch.average_confidence)]">
                    {{ getBatchStatusText(batch.accuracy, batch.average_confidence) }}
                  </span>
                </td>
              </tr>
            </tbody>
          </table>
        </div>
      </div>
      
      <!-- CSV 데이터 개요 -->
      <div class="data-overview-section">
        <h4>📈 업로드된 데이터 개요</h4>
        <div class="overview-charts">
          <div class="chart-card">
            <h5>전체 예측 분포</h5>
            <div class="pie-chart">
              <div class="pie-slice" :style="{ '--percentage': result.overall_statistics.positive_rate * 100 }"></div>
              <div class="pie-center">
                <span class="pie-value">{{ (result.overall_statistics.positive_rate * 100).toFixed(1) }}%</span>
              </div>
            </div>
            <div class="chart-legend">
              <div class="legend-item">
                <span class="legend-color positive"></span>
                <span>양성: {{ result.overall_statistics.positive_predictions }}개</span>
              </div>
              <div class="legend-item">
                <span class="legend-color negative"></span>
                <span>음성: {{ result.total_samples - result.overall_statistics.positive_predictions }}개</span>
              </div>
            </div>
          </div>
          
          <div class="chart-card">
            <h5>정확도 분포</h5>
            <div class="accuracy-histogram">
              <div v-for="range in accuracyRanges" :key="range.label" class="histogram-bar">
                <div class="bar-container">
                  <div class="bar" :style="{ height: (range.count / result.num_batches * 100) + '%' }"></div>
                </div>
                <div class="bar-label">{{ range.label }}</div>
                <div class="bar-count">{{ range.count }}</div>
              </div>
            </div>
          </div>
        </div>
      </div>
      
      <!-- 배치별 정확도 그래프 -->
      <div class="batch-accuracy-chart-section">
        <h4>📊 배치별 정확도 추이</h4>
        <div class="line-chart-container">
          <div class="line-chart">
            <svg width="100%" height="300" viewBox="0 0 800 300">
              <!-- 격자 -->
              <defs>
                <pattern id="grid" width="40" height="30" patternUnits="userSpaceOnUse">
                  <path d="M 40 0 L 0 0 0 30" fill="none" stroke="#e0e0e0" stroke-width="1"/>
                </pattern>
              </defs>
              <rect width="100%" height="100%" fill="url(#grid)" />
              
              <!-- Y축 라벨 -->
              <text v-for="i in 5" :key="i" :x="30" :y="60 + (i-1) * 48" text-anchor="end" class="axis-label">
                {{ (100 - (i-1) * 25) }}%
              </text>
              
              <!-- 정확도 라인 -->
              <polyline 
                :points="accuracyLinePoints" 
                fill="none" 
                stroke="#3498db" 
                stroke-width="3"
              />
              
              <!-- 임계값 라인 -->
              <line x1="50" :y1="thresholdY" x2="750" :y2="thresholdY" stroke="#e74c3c" stroke-width="2" stroke-dasharray="5,5" />
              <text :x="760" :y="thresholdY + 5" class="threshold-label">임계값</text>
              
              <!-- 데이터 포인트 -->
              <circle 
                v-for="(batch, index) in result.batch_results" 
                :key="batch.batch_number"
                :cx="50 + index * (700 / (result.num_batches - 1))"
                :cy="60 + (1 - batch.accuracy) * 192"
                r="4"
                :fill="batch.accuracy < 0.86 ? '#e74c3c' : '#27ae60'"
              />
              
              <!-- X축 라벨 -->
              <text v-for="(batch, index) in result.batch_results.filter((_, i) => i % Math.ceil(result.num_batches / 10) === 0)" 
                    :key="batch.batch_number" 
                    :x="50 + result.batch_results.indexOf(batch) * (700 / (result.num_batches - 1))" 
                    y="280" 
                    text-anchor="middle" 
                    class="axis-label">
                배치{{ batch.batch_number }}
              </text>
            </svg>
          </div>
        </div>
      </div>
      
      <!-- 시각화 섹션 -->
      <div class="visualization-section">
        <h4>📊 배치별 정확도 분포</h4>
        <div class="chart-container">
          <div class="batch-chart">
            <div 
              v-for="batch in result.batch_results" 
              :key="batch.batch_number"
              class="batch-bar"
            >
              <div class="bar-label">배치 {{ batch.batch_number }}</div>
              <div class="bar">
                <div 
                  class="bar-fill" 
                  :style="{ width: (batch.accuracy * 100) + '%' }"
                  :class="getAccuracyClass(batch.accuracy)"
                ></div>
              </div>
              <div class="bar-value">{{ (batch.accuracy * 100).toFixed(1) }}%</div>
            </div>
          </div>
        </div>
      </div>
      
      <!-- 재학습 히스토리 섹션 -->
      <div v-if="result.retraining_info && result.retraining_info.retraining_history.length > 0" class="retraining-history-section">
        <h4>🔄 재학습 히스토리</h4>
        <div class="history-overview">
          <div class="history-stats">
            <div class="stat-card">
              <h6>총 재학습 횟수</h6>
              <div class="stat-value">{{ result.retraining_info.retraining_history.length }}회</div>
            </div>
            <div class="stat-card">
              <h6>마지막 재학습</h6>
              <div class="stat-value">{{ formatDate(result.retraining_info.retraining_history[result.retraining_info.retraining_history.length - 1].timestamp) }}</div>
            </div>
            <div class="stat-card">
              <h6>평균 소요시간</h6>
              <div class="stat-value">{{ averageRetrainingTime }}초</div>
            </div>
          </div>
          
          <div class="retraining-performance-chart">
            <h5>재학습 성능 추이</h5>
            <div class="performance-chart-container">
              <svg width="100%" height="250" viewBox="0 0 600 250">
                <!-- 격자 -->
                <defs>
                  <pattern id="historyGrid" width="30" height="25" patternUnits="userSpaceOnUse">
                    <path d="M 30 0 L 0 0 0 25" fill="none" stroke="#e0e0e0" stroke-width="1"/>
                  </pattern>
                </defs>
                <rect width="100%" height="100%" fill="url(#historyGrid)" />
                
                <!-- Y축 라벨 -->
                <text x="25" y="30" text-anchor="end" class="axis-label">1.0</text>
                <text x="25" y="80" text-anchor="end" class="axis-label">0.8</text>
                <text x="25" y="130" text-anchor="end" class="axis-label">0.6</text>
                <text x="25" y="180" text-anchor="end" class="axis-label">0.4</text>
                <text x="25" y="230" text-anchor="end" class="axis-label">0.2</text>
                
                <!-- AUC 개선 라인 -->
                <polyline v-if="result.retraining_info.retraining_history.length > 1"
                  :points="retrainingAucPoints" 
                  fill="none" 
                  stroke="#27ae60" 
                  stroke-width="3"
                />
                
                <!-- 데이터 포인트 -->
                <circle 
                  v-for="(record, index) in result.retraining_info.retraining_history" 
                  :key="index"
                  :cx="40 + index * (520 / Math.max(result.retraining_info.retraining_history.length - 1, 1))"
                  :cy="30 + (1 - record.final_auc) * 180"
                  r="5"
                  fill="#27ae60"
                  :title="`재학습 ${index + 1}: AUC ${record.final_auc.toFixed(3)}`"
                />
                
                <!-- X축 라벨 -->
                <text v-for="(record, index) in result.retraining_info.retraining_history" 
                      :key="index" 
                      :x="40 + index * (520 / Math.max(result.retraining_info.retraining_history.length - 1, 1))" 
                      y="245" 
                      text-anchor="middle" 
                      class="axis-label">
                  #{{ index + 1 }}
                </text>
              </svg>
            </div>
          </div>
        </div>
        
        <div class="retraining-details">
          <h5>상세 재학습 기록</h5>
          <div class="retraining-table-container">
            <table class="retraining-table">
              <thead>
                <tr>
                  <th>#</th>
                  <th>시간</th>
                  <th>소요시간</th>
                  <th>에폭</th>
                  <th>초기 AUC</th>
                  <th>최종 AUC</th>
                  <th>개선도</th>
                  <th>데이터 수</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="(record, index) in result.retraining_info.retraining_history" :key="index">
                  <td>{{ index + 1 }}</td>
                  <td>{{ formatDate(record.timestamp) }}</td>
                  <td>{{ record.duration_seconds.toFixed(1) }}초</td>
                  <td>{{ record.epochs_completed }}</td>
                  <td>{{ record.initial_auc.toFixed(3) }}</td>
                  <td>{{ record.final_auc.toFixed(3) }}</td>
                  <td :class="getImprovementClass(record.final_auc - record.initial_auc)">
                    {{ (record.final_auc - record.initial_auc > 0 ? '+' : '') }}{{ (record.final_auc - record.initial_auc).toFixed(3) }}
                  </td>
                  <td>{{ record.data_samples_used }}개</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      </div>
      
      <!-- 재학습 정보 섹션 -->
      <div v-if="result.retraining_info" class="retraining-section">
        <h4>🔄 모델 재학습 정보</h4>
        <div class="retraining-info">
          <div class="info-card">
            <h5>재학습 상태</h5>
            <p :class="['retrain-status', result.retraining_info.retrain_triggered ? 'triggered' : 'normal']">
              {{ result.retraining_info.retrain_triggered ? '🔄 재학습 실행됨' : '✅ 정상 상태' }}
            </p>
            <p><strong>메시지:</strong> {{ result.retraining_info.retrain_message }}</p>
          </div>
          
          <div class="info-card">
            <h5>모델 정보</h5>
            <p><strong>현재 모델:</strong> {{ result.retraining_info.current_model_version }}</p>
            <p><strong>임계값:</strong> {{ (result.retraining_info.retraining_threshold * 100).toFixed(1) }}%</p>
            <p><strong>재학습 데이터:</strong> {{ result.retraining_info.retraining_data_count }}개 배치</p>
          </div>
        </div>
      </div>
      
      <!-- 실시간 재학습 모니터링 -->
      <div v-if="isRetraining" class="realtime-retraining">
        <h4>📊 실시간 재학습 모니터링</h4>
        <div class="retraining-status">
          <div class="status-indicator">
            <div class="pulse-dot"></div>
            <span>재학습 진행 중...</span>
          </div>
          <div class="current-epoch">
            <strong>현재 에폭:</strong> {{ currentEpoch }} / {{ totalEpochs }}
          </div>
        </div>
        
        <div class="metrics-grid">
          <div class="metric-card">
            <h6>Loss</h6>
            <div class="metric-value">{{ currentMetrics.loss.toFixed(4) }}</div>
            <div class="metric-trend" :class="getTrendClass('loss')">
              {{ getTrendIcon('loss') }}
            </div>
          </div>
          <div class="metric-card">
            <h6>AUC</h6>
            <div class="metric-value">{{ currentMetrics.auc.toFixed(4) }}</div>
            <div class="metric-trend" :class="getTrendClass('auc')">
              {{ getTrendIcon('auc') }}
            </div>
          </div>
          <div class="metric-card">
            <h6>Val Loss</h6>
            <div class="metric-value">{{ currentMetrics.val_loss.toFixed(4) }}</div>
            <div class="metric-trend" :class="getTrendClass('val_loss')">
              {{ getTrendIcon('val_loss') }}
            </div>
          </div>
          <div class="metric-card">
            <h6>Val AUC</h6>
            <div class="metric-value">{{ currentMetrics.val_auc.toFixed(4) }}</div>
            <div class="metric-trend" :class="getTrendClass('val_auc')">
              {{ getTrendIcon('val_auc') }}
            </div>
          </div>
        </div>
        
        <!-- 실시간 차트 -->
        <div class="realtime-charts">
          <div class="chart-container">
            <h6>Loss 추이</h6>
            <div class="svg-chart">
              <svg width="100%" height="200" viewBox="0 0 400 200">
                <!-- 격자 -->
                <defs>
                  <pattern id="realtimeGrid" width="20" height="20" patternUnits="userSpaceOnUse">
                    <path d="M 20 0 L 0 0 0 20" fill="none" stroke="rgba(255,255,255,0.2)" stroke-width="1"/>
                  </pattern>
                </defs>
                <rect width="100%" height="100%" fill="url(#realtimeGrid)" />
                
                <!-- Loss 라인 -->
                <polyline v-if="epochHistory.length > 1"
                  :points="lossLinePoints" 
                  fill="none" 
                  stroke="#e74c3c" 
                  stroke-width="2"
                />
                
                <!-- 데이터 포인트 -->
                <circle 
                  v-for="(epoch, index) in epochHistory" 
                  :key="index"
                  :cx="30 + index * (340 / Math.max(epochHistory.length - 1, 1))"
                  :cy="30 + (1 - (epoch.loss / maxLoss)) * 140"
                  r="3"
                  :fill="epoch.epoch === currentEpoch ? '#fff' : '#e74c3c'"
                  :stroke="epoch.epoch === currentEpoch ? '#e74c3c' : 'none'"
                  :stroke-width="2"
                />
                
                <!-- Y축 라벨 -->
                <text x="25" y="35" text-anchor="end" class="chart-axis-label">{{ maxLoss.toFixed(3) }}</text>
                <text x="25" y="105" text-anchor="end" class="chart-axis-label">{{ (maxLoss/2).toFixed(3) }}</text>
                <text x="25" y="175" text-anchor="end" class="chart-axis-label">0</text>
              </svg>
            </div>
          </div>
          
          <div class="chart-container">
            <h6>AUC 추이</h6>
            <div class="svg-chart">
              <svg width="100%" height="200" viewBox="0 0 400 200">
                <rect width="100%" height="100%" fill="url(#realtimeGrid)" />
                
                <!-- AUC 라인 -->
                <polyline v-if="epochHistory.length > 1"
                  :points="aucLinePoints" 
                  fill="none" 
                  stroke="#27ae60" 
                  stroke-width="2"
                />
                
                <!-- 데이터 포인트 -->
                <circle 
                  v-for="(epoch, index) in epochHistory" 
                  :key="index"
                  :cx="30 + index * (340 / Math.max(epochHistory.length - 1, 1))"
                  :cy="30 + (1 - epoch.auc) * 140"
                  r="3"
                  :fill="epoch.epoch === currentEpoch ? '#fff' : '#27ae60'"
                  :stroke="epoch.epoch === currentEpoch ? '#27ae60' : 'none'"
                  :stroke-width="2"
                />
                
                <!-- Y축 라벨 -->
                <text x="25" y="35" text-anchor="end" class="chart-axis-label">1.0</text>
                <text x="25" y="105" text-anchor="end" class="chart-axis-label">0.5</text>
                <text x="25" y="175" text-anchor="end" class="chart-axis-label">0</text>
              </svg>
            </div>
          </div>
          
          <div class="chart-container">
            <h6>Validation Loss vs AUC</h6>
            <div class="svg-chart">
              <svg width="100%" height="200" viewBox="0 0 400 200">
                <rect width="100%" height="100%" fill="url(#realtimeGrid)" />
                
                <!-- Val Loss 라인 -->
                <polyline v-if="epochHistory.length > 1"
                  :points="valLossLinePoints" 
                  fill="none" 
                  stroke="#f39c12" 
                  stroke-width="2"
                  stroke-dasharray="3,3"
                />
                
                <!-- Val AUC 라인 -->
                <polyline v-if="epochHistory.length > 1"
                  :points="valAucLinePoints" 
                  fill="none" 
                  stroke="#9b59b6" 
                  stroke-width="2"
                />
                
                <!-- 범례 -->
                <text x="50" y="20" class="chart-legend-text" fill="#f39c12">Val Loss</text>
                <text x="150" y="20" class="chart-legend-text" fill="#9b59b6">Val AUC</text>
              </svg>
            </div>
          </div>
        </div>
      </div>
      
      <div class="success-message">
        <p>✅ {{ result.message }}</p>
      </div>
    </div>
    
    <div v-if="error" class="error-message">
      <p>❌ {{ error }}</p>
    </div>
  </div>
</template>

<script>
import axios from 'axios'

export default {
  name: 'FileUpload',
  data() {
    return {
      file: null,
      uploading: false,
      result: null,
      error: null,
      modelInfo: null,
      availableModels: [],
      currentModel: '',
      selectedModel: '',
      // 실시간 재학습 관련
      websocket: null,
      isRetraining: false,
      currentEpoch: 0,
      totalEpochs: 10,
      currentMetrics: {
        loss: 0,
        auc: 0,
        val_loss: 0,
        val_auc: 0
      },
      epochHistory: [],
      previousMetrics: {
        loss: 0,
        auc: 0,
        val_loss: 0,
        val_auc: 0
      }
    }
  },
  async mounted() {
    await this.loadModelInfo()
    await this.loadAvailableModels()
    this.connectWebSocket()
  },
  
  beforeUnmount() {
    if (this.websocket) {
      this.websocket.close()
    }
  },
  
  computed: {
    accuracyRanges() {
      if (!this.result) return []
      
      const ranges = [
        { label: '90-100%', min: 0.9, max: 1.0, count: 0 },
        { label: '80-89%', min: 0.8, max: 0.89, count: 0 },
        { label: '70-79%', min: 0.7, max: 0.79, count: 0 },
        { label: '60-69%', min: 0.6, max: 0.69, count: 0 },
        { label: '0-59%', min: 0, max: 0.59, count: 0 }
      ]
      
      this.result.batch_results.forEach(batch => {
        ranges.forEach(range => {
          if (batch.accuracy >= range.min && batch.accuracy <= range.max) {
            range.count++
          }
        })
      })
      
      return ranges
    },
    
    accuracyLinePoints() {
      if (!this.result) return ''
      
      return this.result.batch_results.map((batch, index) => {
        const x = 50 + index * (700 / (this.result.num_batches - 1))
        const y = 60 + (1 - batch.accuracy) * 192
        return `${x},${y}`
      }).join(' ')
    },
    
    thresholdY() {
      return 60 + (1 - 0.835) * 192
    },
    
    maxLoss() {
      if (!this.epochHistory.length) return 1
      return Math.max(...this.epochHistory.map(e => e.loss), 0.1)
    },
    
    lossLinePoints() {
      if (this.epochHistory.length < 2) return ''
      return this.epochHistory.map((epoch, index) => {
        const x = 30 + index * (340 / Math.max(this.epochHistory.length - 1, 1))
        const y = 30 + (1 - (epoch.loss / this.maxLoss)) * 140
        return `${x},${y}`
      }).join(' ')
    },
    
    aucLinePoints() {
      if (this.epochHistory.length < 2) return ''
      return this.epochHistory.map((epoch, index) => {
        const x = 30 + index * (340 / Math.max(this.epochHistory.length - 1, 1))
        const y = 30 + (1 - epoch.auc) * 140
        return `${x},${y}`
      }).join(' ')
    },
    
    valLossLinePoints() {
      if (this.epochHistory.length < 2) return ''
      const maxValLoss = Math.max(...this.epochHistory.map(e => e.val_loss), 0.1)
      return this.epochHistory.map((epoch, index) => {
        const x = 30 + index * (340 / Math.max(this.epochHistory.length - 1, 1))
        const y = 30 + (1 - (epoch.val_loss / maxValLoss)) * 140
        return `${x},${y}`
      }).join(' ')
    },
    
    valAucLinePoints() {
      if (this.epochHistory.length < 2) return ''
      return this.epochHistory.map((epoch, index) => {
        const x = 30 + index * (340 / Math.max(this.epochHistory.length - 1, 1))
        const y = 30 + (1 - epoch.val_auc) * 140
        return `${x},${y}`
      }).join(' ')
    },
    
    averageRetrainingTime() {
      if (!this.result?.retraining_info?.retraining_history?.length) return 0
      const total = this.result.retraining_info.retraining_history.reduce((sum, record) => sum + record.duration_seconds, 0)
      return (total / this.result.retraining_info.retraining_history.length).toFixed(1)
    },
    
    retrainingAucPoints() {
      if (!this.result?.retraining_info?.retraining_history?.length || this.result.retraining_info.retraining_history.length < 2) return ''
      return this.result.retraining_info.retraining_history.map((record, index) => {
        const x = 40 + index * (520 / Math.max(this.result.retraining_info.retraining_history.length - 1, 1))
        const y = 30 + (1 - record.final_auc) * 180
        return `${x},${y}`
      }).join(' ')
    }
  },
  methods: {
    async loadModelInfo() {
      try {
        const response = await axios.get('http://localhost:8021/model/info')
        this.modelInfo = response.data
      } catch (error) {
        console.error('모델 정보 로드 실패:', error)
      }
    },
    
    async loadAvailableModels() {
      try {
        const response = await axios.get('http://localhost:8021/models')
        this.availableModels = response.data.models
        this.currentModel = response.data.current_model
        this.selectedModel = response.data.current_model
      } catch (error) {
        console.error('모델 목록 로드 실패:', error)
      }
    },
    
    async switchModel() {
      if (this.selectedModel === this.currentModel) return
      
      try {
        const response = await axios.post('http://localhost:8021/models/switch', {
          model_name: this.selectedModel
        })
        
        if (response.data.success) {
          this.currentModel = response.data.current_model
          await this.loadModelInfo() // 모델 정보 새로고침
        }
      } catch (error) {
        console.error('모델 변경 실패:', error)
        this.selectedModel = this.currentModel // 원래 모델로 되돌리기
      }
    },
    
    handleFileSelect(event) {
      const file = event.target.files[0]
      if (file && file.type === 'text/csv') {
        this.file = file
        this.error = null
        this.result = null
      } else {
        this.error = 'CSV 파일만 업로드 가능합니다.'
      }
    },
    
    handleDrop(event) {
      event.preventDefault()
      const file = event.dataTransfer.files[0]
      if (file && file.type === 'text/csv') {
        this.file = file
        this.error = null
        this.result = null
      } else {
        this.error = 'CSV 파일만 업로드 가능합니다.'
      }
    },
    
    handleDragOver(event) {
      event.preventDefault()
    },
    
    handleDragLeave(event) {
      event.preventDefault()
    },
    
    removeFile() {
      this.file = null
      this.result = null
      this.error = null
    },
    
    async uploadFile() {
      if (!this.file) return
      
      this.uploading = true
      this.error = null
      
      try {
        const formData = new FormData()
        formData.append('file', this.file)
        
        const response = await axios.post('http://localhost:8021/upload', formData, {
          headers: {
            'Content-Type': 'multipart/form-data'
          }
        })
        
        this.result = response.data
      } catch (error) {
        this.error = error.response?.data?.detail || '파일 업로드 중 오류가 발생했습니다.'
      } finally {
        this.uploading = false
      }
    },
    
    getStatusClass(confidence) {
      if (confidence > 0.8) return 'high'
      if (confidence > 0.6) return 'medium'
      return 'low'
    },
    
    getStatusText(confidence) {
      if (confidence > 0.8) return '높음'
      if (confidence > 0.6) return '보통'
      return '낮음'
    },
    
    getAccuracyClass(accuracy) {
      if (accuracy >= 0.8) return 'excellent'
      if (accuracy >= 0.6) return 'good'
      if (accuracy >= 0.4) return 'fair'
      return 'poor'
    },
    
    getBatchStatusClass(accuracy, confidence) {
      if (accuracy >= 0.8 && confidence >= 0.7) return 'excellent'
      if (accuracy >= 0.6 && confidence >= 0.5) return 'good'
      if (accuracy >= 0.4) return 'fair'
      return 'poor'
    },
    
    getBatchStatusText(accuracy, confidence) {
      if (accuracy >= 0.8 && confidence >= 0.7) return '우수'
      if (accuracy >= 0.6 && confidence >= 0.5) return '양호'
      if (accuracy >= 0.4) return '보통'
      return '개선필요'
    },
    
    connectWebSocket() {
      try {
        this.websocket = new WebSocket('ws://localhost:8021/ws/retraining')
        
        this.websocket.onopen = () => {
          console.log('WebSocket 연결 성공')
        }
        
        this.websocket.onmessage = (event) => {
          const data = JSON.parse(event.data)
          this.handleWebSocketMessage(data)
        }
        
        this.websocket.onclose = () => {
          console.log('WebSocket 연결 종료')
        }
        
        this.websocket.onerror = (error) => {
          console.error('WebSocket 오류:', error)
        }
      } catch (error) {
        console.error('WebSocket 연결 실패:', error)
      }
    },
    
    handleWebSocketMessage(data) {
      console.log('WebSocket 메시지 수신:', data)
      
      switch (data.type) {
        case 'connection':
          console.log('WebSocket 연결 확인:', data.message)
          break
          
        case 'training_start':
          this.$nextTick(() => {
            this.isRetraining = true
            this.epochHistory = []
            this.currentEpoch = 0
            this.currentMetrics = {
              loss: 0,
              auc: 0,
              val_loss: 0,
              val_auc: 0
            }
          })
          console.log('재학습 시작:', data.message)
          break
          
        case 'epoch_update':
          this.$nextTick(() => {
            this.updateEpochData(data.data)
          })
          break
          
        case 'training_end':
          this.$nextTick(() => {
            this.isRetraining = false
            if (data.final_metrics) {
              this.currentMetrics = { ...data.final_metrics }
            }
          })
          console.log('재학습 완료:', data.message)
          break
      }
    },
    
    updateEpochData(epochData) {
      console.log('에폭 데이터 업데이트:', epochData)
      
      this.currentEpoch = epochData.epoch
      this.previousMetrics = { ...this.currentMetrics }
      
      this.currentMetrics = {
        loss: epochData.loss || 0,
        auc: epochData.auc || 0,
        val_loss: epochData.val_loss || 0,
        val_auc: epochData.val_auc || 0
      }
      
      this.epochHistory.push({ ...epochData })
      
      // 최대 20개 에폭만 유지
      if (this.epochHistory.length > 20) {
        this.epochHistory = this.epochHistory.slice(-20)
      }
      
      // 강제로 화면 업데이트
      this.$forceUpdate()
    },
    
    getTrendClass(metric) {
      if (!this.previousMetrics[metric]) return 'neutral'
      const current = this.currentMetrics[metric]
      const previous = this.previousMetrics[metric]
      
      if (metric === 'loss' || metric === 'val_loss') {
        return current < previous ? 'improving' : 'declining'
      } else {
        return current > previous ? 'improving' : 'declining'
      }
    },
    
    getTrendIcon(metric) {
      const trendClass = this.getTrendClass(metric)
      switch (trendClass) {
        case 'improving': return '📈'
        case 'declining': return '📉'
        default: return '➡️'
      }
    },
    
    formatDate(timestamp) {
      return new Date(timestamp).toLocaleString('ko-KR')
    },
    
    getImprovementClass(improvement) {
      if (improvement > 0) return 'improvement-positive'
      if (improvement < 0) return 'improvement-negative'
      return 'improvement-neutral'
    }
  }
}
</script>

<style scoped>
.file-upload-container {
  max-width: 1200px;
  margin: 0 auto;
  padding: 20px;
  font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', 'Roboto', sans-serif;
}

h2 {
  text-align: center;
  color: #2c3e50;
  margin-bottom: 10px;
  font-size: 2.2rem;
  font-weight: 600;
}

.subtitle {
  text-align: center;
  color: #7f8c8d;
  margin-bottom: 30px;
  font-size: 1.1rem;
}

.upload-area {
  border: 2px dashed #003478;
  border-radius: 15px;
  padding: 40px;
  text-align: center;
  margin-bottom: 20px;
  transition: all 0.3s ease;
  background: linear-gradient(135deg, #f8f9fa 0%, #e8e8e8 100%);
}

.upload-area:hover {
  border-color: #1e3a5f;
  transform: translateY(-2px);
  box-shadow: 0 8px 25px rgba(0, 52, 120, 0.15);
}

.upload-placeholder {
  color: #34495e;
}

.upload-icon {
  font-size: 48px;
  display: block;
  margin-bottom: 15px;
}

.upload-button {
  background: linear-gradient(135deg, #003478 0%, #1e3a5f 100%);
  color: white;
  border: none;
  padding: 12px 24px;
  border-radius: 8px;
  cursor: pointer;
  font-size: 16px;
  margin-top: 15px;
  transition: all 0.3s ease;
}

.upload-button:hover {
  transform: translateY(-2px);
  box-shadow: 0 5px 15px rgba(0, 52, 120, 0.3);
}

.file-selected {
  display: flex;
  align-items: center;
  justify-content: center;
  gap: 15px;
}

.file-icon {
  font-size: 32px;
}

.file-name {
  font-weight: 600;
  color: #2c3e50;
  font-size: 1.1rem;
}

.remove-button {
  background-color: #e74c3c;
  color: white;
  border: none;
  border-radius: 50%;
  width: 35px;
  height: 35px;
  cursor: pointer;
  font-size: 20px;
  transition: all 0.3s ease;
}

.remove-button:hover {
  background-color: #c0392b;
  transform: scale(1.1);
}

.upload-actions {
  text-align: center;
  margin-bottom: 30px;
}

.submit-button {
  background: linear-gradient(135deg, #27ae60 0%, #229954 100%);
  color: white;
  border: none;
  padding: 15px 30px;
  border-radius: 10px;
  cursor: pointer;
  font-size: 18px;
  font-weight: 600;
  transition: all 0.3s ease;
}

.submit-button:hover:not(:disabled) {
  transform: translateY(-2px);
  box-shadow: 0 8px 25px rgba(39, 174, 96, 0.3);
}

.submit-button:disabled {
  background: #95a5a6;
  cursor: not-allowed;
  transform: none;
}

.model-info {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  border-radius: 15px;
  padding: 25px;
  margin-bottom: 30px;
}

.model-info h3 {
  margin-bottom: 20px;
  font-size: 1.5rem;
}

.info-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
  gap: 15px;
}

.info-item {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 10px;
  background: rgba(255, 255, 255, 0.1);
  border-radius: 8px;
}

.label {
  font-weight: 600;
}

.value {
  font-weight: 500;
}

.result-container {
  background: #ffffff;
  border-radius: 15px;
  padding: 30px;
  margin-top: 20px;
  box-shadow: 0 10px 30px rgba(0, 0, 0, 0.1);
}

.result-container h3 {
  color: #2c3e50;
  margin-bottom: 25px;
  font-size: 1.8rem;
  text-align: center;
}

.result-info {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 20px;
  margin-bottom: 30px;
}

.info-card {
  background: #f8f9fa;
  padding: 20px;
  border-radius: 12px;
  border-left: 4px solid #3498db;
}

.info-card h4 {
  color: #2c3e50;
  margin-bottom: 15px;
  font-size: 1.2rem;
}

.info-card p {
  margin: 8px 0;
  color: #34495e;
}

.predictions-section {
  margin-bottom: 30px;
}

.predictions-section h4 {
  color: #2c3e50;
  margin-bottom: 20px;
  font-size: 1.4rem;
}

.table-container {
  overflow-x: auto;
  border-radius: 10px;
  box-shadow: 0 4px 15px rgba(0, 0, 0, 0.1);
}

.batch-table {
  width: 100%;
  border-collapse: collapse;
  background: white;
}

.batch-table th {
  background: #34495e;
  color: white;
  padding: 15px 10px;
  text-align: left;
  font-weight: 600;
}

.batch-table td {
  padding: 12px 10px;
  border-bottom: 1px solid #ecf0f1;
}

.batch-table tr:hover {
  background: #f8f9fa;
}

.batch-number {
  font-weight: 600;
  color: #2c3e50;
}

.sample-range {
  font-family: 'Courier New', monospace;
  color: #7f8c8d;
}

.accuracy-display, .confidence-display {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.accuracy-value, .confidence-value {
  font-weight: 600;
  font-size: 0.9rem;
}

.accuracy-bar, .confidence-bar {
  height: 8px;
  background: #ecf0f1;
  border-radius: 4px;
  overflow: hidden;
}

.accuracy-fill, .confidence-fill {
  height: 100%;
  transition: width 0.3s ease;
}

.accuracy-fill.excellent {
  background: linear-gradient(90deg, #27ae60 0%, #2ecc71 100%);
}

.accuracy-fill.good {
  background: linear-gradient(90deg, #f39c12 0%, #e67e22 100%);
}

.accuracy-fill.fair {
  background: linear-gradient(90deg, #e67e22 0%, #d35400 100%);
}

.accuracy-fill.poor {
  background: linear-gradient(90deg, #e74c3c 0%, #c0392b 100%);
}

.prediction-value {
  font-family: 'Courier New', monospace;
  font-weight: 600;
  color: #3498db;
}

.binary-badge {
  padding: 4px 12px;
  border-radius: 20px;
  font-size: 0.9rem;
  font-weight: 600;
}

.binary-badge.positive {
  background: #d5f4e6;
  color: #27ae60;
}

.binary-badge.negative {
  background: #fadbd8;
  color: #e74c3c;
}

.confidence-bar {
  position: relative;
  background: #ecf0f1;
  height: 20px;
  border-radius: 10px;
  overflow: hidden;
}

.confidence-fill {
  height: 100%;
  background: linear-gradient(90deg, #e74c3c 0%, #f39c12 50%, #27ae60 100%);
  transition: width 0.3s ease;
}

.confidence-text {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  font-size: 0.8rem;
  font-weight: 600;
  color: #2c3e50;
}

.status-badge {
  padding: 4px 8px;
  border-radius: 12px;
  font-size: 0.8rem;
  font-weight: 600;
}

.status-badge.high {
  background: #d5f4e6;
  color: #27ae60;
}

.status-badge.medium {
  background: #fef9e7;
  color: #f39c12;
}

.status-badge.low {
  background: #fadbd8;
  color: #e74c3c;
}

.status-badge.excellent {
  background: #d5f4e6;
  color: #27ae60;
}

.status-badge.good {
  background: #fef9e7;
  color: #f39c12;
}

.status-badge.fair {
  background: #fadbd8;
  color: #e67e22;
}

.status-badge.poor {
  background: #fadbd8;
  color: #e74c3c;
}

.visualization-section {
  margin-bottom: 30px;
}

.retraining-section {
  margin-bottom: 30px;
}

.retraining-section h4 {
  color: #2c3e50;
  margin-bottom: 20px;
  font-size: 1.4rem;
}

.retraining-info {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 20px;
}

.retraining-info .info-card {
  background: #f8f9fa;
  padding: 20px;
  border-radius: 12px;
  border-left: 4px solid #3498db;
}

.retraining-info .info-card h5 {
  color: #2c3e50;
  margin-bottom: 15px;
  font-size: 1.1rem;
}

.retrain-status {
  font-weight: 600;
  padding: 8px 12px;
  border-radius: 6px;
  margin-bottom: 10px;
}

.retrain-status.normal {
  background: #d5f4e6;
  color: #27ae60;
}

.retrain-status.triggered {
  background: #fef9e7;
  color: #f39c12;
  animation: pulse 2s infinite;
}

@keyframes pulse {
  0% { opacity: 1; }
  50% { opacity: 0.7; }
  100% { opacity: 1; }
}

.realtime-retraining {
  background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
  color: white;
  border-radius: 15px;
  padding: 25px;
  margin-bottom: 30px;
}

.realtime-retraining h4 {
  color: white;
  margin-bottom: 20px;
  font-size: 1.5rem;
}

.retraining-status {
  display: flex;
  justify-content: space-between;
  align-items: center;
  margin-bottom: 20px;
  padding: 15px;
  background: rgba(255, 255, 255, 0.1);
  border-radius: 10px;
}

.status-indicator {
  display: flex;
  align-items: center;
  gap: 10px;
  font-weight: 600;
}

.pulse-dot {
  width: 12px;
  height: 12px;
  background: #2ecc71;
  border-radius: 50%;
  animation: pulse 1.5s infinite;
}

.current-epoch {
  font-size: 1.1rem;
}

.metrics-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 15px;
  margin-bottom: 25px;
}

.metric-card {
  background: rgba(255, 255, 255, 0.1);
  padding: 15px;
  border-radius: 10px;
  text-align: center;
  position: relative;
}

.metric-card h6 {
  margin-bottom: 8px;
  font-size: 0.9rem;
  opacity: 0.9;
}

.metric-value {
  font-size: 1.3rem;
  font-weight: 600;
  margin-bottom: 5px;
}

.metric-trend {
  font-size: 1.2rem;
  position: absolute;
  top: 10px;
  right: 10px;
}

.metric-trend.improving {
  color: #2ecc71;
}

.metric-trend.declining {
  color: #e74c3c;
}

.metric-trend.neutral {
  color: #f39c12;
}

.realtime-charts {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 20px;
}

.realtime-charts .chart-container {
  background: rgba(255, 255, 255, 0.1);
  padding: 20px;
  border-radius: 10px;
}

.realtime-charts .chart-container h6 {
  color: white;
  margin-bottom: 15px;
  text-align: center;
}

.svg-chart {
  background: rgba(255, 255, 255, 0.05);
  border-radius: 8px;
  padding: 10px;
}

.chart-axis-label {
  font-size: 10px;
  fill: rgba(255, 255, 255, 0.8);
}

.chart-legend-text {
  font-size: 12px;
  font-weight: 600;
}

.visualization-section h4 {
  color: #2c3e50;
  margin-bottom: 20px;
  font-size: 1.4rem;
}

.chart-container {
  background: #f8f9fa;
  padding: 20px;
  border-radius: 12px;
}

.batch-chart {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
  gap: 15px;
}

.batch-bar {
  display: flex;
  flex-direction: column;
  gap: 8px;
  padding: 15px;
  background: white;
  border-radius: 8px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
}

.chart-bar {
  display: flex;
  align-items: center;
  margin-bottom: 15px;
  gap: 15px;
}

.bar-label {
  min-width: 100px;
  font-weight: 600;
  color: #2c3e50;
}

.bar {
  flex: 1;
  height: 25px;
  background: #ecf0f1;
  border-radius: 12px;
  overflow: hidden;
  position: relative;
}

.bar-fill {
  height: 100%;
  transition: width 0.8s ease;
}

.bar-fill.positive {
  background: linear-gradient(90deg, #27ae60 0%, #2ecc71 100%);
}

.bar-fill.negative {
  background: linear-gradient(90deg, #e74c3c 0%, #c0392b 100%);
}

.bar-value {
  min-width: 60px;
  text-align: right;
  font-weight: 600;
  color: #2c3e50;
}

.success-message {
  background: #d5f4e6;
  color: #27ae60;
  padding: 15px;
  border-radius: 10px;
  text-align: center;
  font-weight: 600;
}

.error-message {
  background: #fadbd8;
  color: #e74c3c;
  padding: 15px;
  border-radius: 10px;
  margin-top: 20px;
  text-align: center;
  font-weight: 600;
}

.data-overview-section {
  margin-bottom: 30px;
}

.data-overview-section h4 {
  color: #2c3e50;
  margin-bottom: 20px;
  font-size: 1.4rem;
}

.overview-charts {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
  gap: 20px;
}

.chart-card {
  background: #f8f9fa;
  padding: 20px;
  border-radius: 12px;
  text-align: center;
}

.chart-card h5 {
  color: #2c3e50;
  margin-bottom: 15px;
}

.pie-chart {
  position: relative;
  width: 150px;
  height: 150px;
  margin: 0 auto 15px;
  border-radius: 50%;
  background: conic-gradient(#27ae60 0deg calc(var(--percentage) * 3.6deg), #e74c3c calc(var(--percentage) * 3.6deg) 360deg);
}

.pie-center {
  position: absolute;
  top: 50%;
  left: 50%;
  transform: translate(-50%, -50%);
  background: white;
  border-radius: 50%;
  width: 80px;
  height: 80px;
  display: flex;
  flex-direction: column;
  justify-content: center;
  align-items: center;
}

.pie-value {
  font-weight: 600;
  color: #2c3e50;
}

.chart-legend {
  display: flex;
  flex-direction: column;
  gap: 8px;
}

.legend-item {
  display: flex;
  align-items: center;
  gap: 8px;
  justify-content: center;
}

.legend-color {
  width: 12px;
  height: 12px;
  border-radius: 2px;
}

.legend-color.positive {
  background: #27ae60;
}

.legend-color.negative {
  background: #e74c3c;
}

.accuracy-histogram {
  display: flex;
  justify-content: space-around;
  align-items: end;
  height: 120px;
  padding: 10px;
}

.histogram-bar {
  display: flex;
  flex-direction: column;
  align-items: center;
  gap: 5px;
}

.bar-container {
  height: 80px;
  width: 30px;
  display: flex;
  align-items: end;
}

.histogram-bar .bar {
  width: 100%;
  background: #3498db;
  border-radius: 2px 2px 0 0;
  min-height: 2px;
}

.histogram-bar .bar-label {
  font-size: 0.8rem;
  color: #7f8c8d;
}

.histogram-bar .bar-count {
  font-weight: 600;
  color: #2c3e50;
  font-size: 0.9rem;
}

.batch-accuracy-chart-section {
  margin-bottom: 30px;
}

.batch-accuracy-chart-section h4 {
  color: #2c3e50;
  margin-bottom: 20px;
  font-size: 1.4rem;
}

.line-chart-container {
  background: #f8f9fa;
  padding: 20px;
  border-radius: 12px;
  overflow-x: auto;
}

.line-chart {
  min-width: 800px;
}

.axis-label {
  font-size: 12px;
  fill: #7f8c8d;
}

.threshold-label {
  font-size: 12px;
  fill: #e74c3c;
  font-weight: 600;
}

@media (max-width: 768px) {
  .file-upload-container {
    padding: 15px;
  }
  
  .result-info {
    grid-template-columns: 1fr;
  }
  
  .info-grid {
    grid-template-columns: 1fr;
  }
  
  .chart-bar {
    flex-direction: column;
    align-items: stretch;
    gap: 8px;
  }
  
  .bar-label {
    min-width: auto;
  }
  
  .overview-charts {
    grid-template-columns: 1fr;
  }
}

.retraining-history-section {
  margin-bottom: 30px;
}

.retraining-history-section h4 {
  color: #2c3e50;
  margin-bottom: 20px;
  font-size: 1.4rem;
}

.history-overview {
  display: grid;
  grid-template-columns: 1fr 2fr;
  gap: 20px;
  margin-bottom: 25px;
}

.history-stats {
  display: flex;
  flex-direction: column;
  gap: 15px;
}

.stat-card {
  background: #f8f9fa;
  padding: 15px;
  border-radius: 8px;
  text-align: center;
}

.stat-card h6 {
  color: #7f8c8d;
  margin-bottom: 8px;
  font-size: 0.9rem;
}

.stat-value {
  font-size: 1.3rem;
  font-weight: 600;
  color: #2c3e50;
}

.performance-chart-container {
  background: #f8f9fa;
  padding: 15px;
  border-radius: 8px;
}

.performance-chart-container h5 {
  color: #2c3e50;
  margin-bottom: 15px;
  text-align: center;
}

.retraining-details h5 {
  color: #2c3e50;
  margin-bottom: 15px;
}

.retraining-table-container {
  overflow-x: auto;
  border-radius: 8px;
  box-shadow: 0 2px 8px rgba(0, 0, 0, 0.1);
}

.retraining-table {
  width: 100%;
  border-collapse: collapse;
  background: white;
}

.retraining-table th {
  background: #34495e;
  color: white;
  padding: 12px 8px;
  text-align: center;
  font-size: 0.9rem;
}

.retraining-table td {
  padding: 10px 8px;
  border-bottom: 1px solid #ecf0f1;
  text-align: center;
  font-size: 0.9rem;
}

.retraining-table tr:hover {
  background: #f8f9fa;
}

.improvement-positive {
  color: #27ae60;
  font-weight: 600;
}

.improvement-negative {
  color: #e74c3c;
  font-weight: 600;
}

.improvement-neutral {
  color: #7f8c8d;
}

.main-title {
  text-align: center;
  margin-bottom: 2rem;
}

.engine-badge {
  font-size: 3rem;
  margin-bottom: 1rem;
  animation: pulse 2s infinite;
}

@keyframes pulse {
  0%, 100% { transform: scale(1); }
  50% { transform: scale(1.1); }
}

.main-title h2 {
  color: #ffffffd5;
  font-size: 2.2rem;
  margin-bottom: 0.5rem;
  font-weight: 700;
}

.main-title .subtitle {
  color: #ffffffd5;
  font-size: 1.1rem;
  opacity: 0.9;
}

.model-selection-section {
  background: linear-gradient(135deg, #003478 0%, #1e3a5f 100%);
  color: white;
  border-radius: 15px;
  padding: 25px;
  margin-bottom: 30px;
  border: 2px solid rgba(192, 192, 192, 0.2);
}

.model-selection-section h3 {
  margin-bottom: 20px;
  font-size: 1.5rem;
}

.model-selector {
  display: flex;
  align-items: center;
  gap: 20px;
  flex-wrap: wrap;
}

.current-model {
  display: flex;
  align-items: center;
  gap: 10px;
  background: rgba(255, 255, 255, 0.1);
  padding: 10px 15px;
  border-radius: 8px;
}

.current-model .label {
  font-weight: 600;
  opacity: 0.9;
}

.current-model-name {
  font-weight: 600;
  background: rgba(255, 255, 255, 0.2);
  padding: 5px 10px;
  border-radius: 5px;
}

.model-dropdown select {
  background: rgba(255, 255, 255, 0.9);
  color: #2c3e50;
  border: none;
  padding: 10px 15px;
  border-radius: 8px;
  font-size: 14px;
  min-width: 200px;
  cursor: pointer;
}

.model-dropdown select:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}
</style>
