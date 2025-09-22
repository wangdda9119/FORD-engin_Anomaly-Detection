<template>
  <div id="app">
    <header class="app-header">
      <div class="header-content">
        <div class="logo-section">
          <div class="ford-logo">🚗</div>
          <div class="title-section">
            <h1>Ford Engine CBM</h1>
            <p class="subtitle">Condition-Based Maintenance with MLOps Intelligence</p>
          </div>
        </div>
        <div class="engine-indicator">
          <div class="engine-icon">⚙️</div>
          <span>LSTM Hybrid Engine</span>
        </div>
      </div>
    </header>
    
    <main class="app-main">
      <FileUpload />
    </main>
    
    <footer class="app-footer">
      <div class="footer-content">
        <div class="ford-branding">
          <span class="ford-text">Ford Motor Company</span>
          <span class="tech-stack">MLOps • TensorFlow • Vue.js</span>
        </div>
        <div class="year">© 2024</div>
      </div>
    </footer>
  </div>
</template>

<script setup>
import FileUpload from './components/FileUpload.vue'
</script>

<style>
* {
  margin: 0;
  padding: 0;
  box-sizing: border-box;
}

body {
  font-family: 'Segoe UI', 'Roboto', 'Arial', sans-serif;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  background: linear-gradient(135deg, #003478 0%, #1e3a5f 50%, #2c3e50 100%);
  min-height: 100vh;
}

#app {
  min-height: 100vh;
  display: flex;
  flex-direction: column;
}

.app-header {
  background: linear-gradient(135deg, #003478 0%, #1e3a5f 100%);
  color: white;
  padding: 2rem 0;
  box-shadow: 0 4px 20px rgba(0, 0, 0, 0.2);
}

.header-content {
  max-width: 1200px;
  margin: 0 auto;
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0 2rem;
}

.logo-section {
  display: flex;
  align-items: center;
  gap: 1.5rem;
}

.ford-logo {
  font-size: 3rem;
  background: linear-gradient(45deg, #c0c0c0, #ffffff);
  -webkit-background-clip: text;
  -webkit-text-fill-color: transparent;
  filter: drop-shadow(2px 2px 4px rgba(0, 0, 0, 0.3));
}

.title-section h1 {
  font-size: 2.5rem;
  margin: 0;
  font-weight: 700;
  color: #c0c0c0;
  text-shadow: 2px 2px 4px rgba(0, 0, 0, 0.3);
}

.title-section .subtitle {
  font-size: 1rem;
  margin: 0.5rem 0 0 0;
  opacity: 0.9;
  color: #e8e8e8;
}

.engine-indicator {
  display: flex;
  align-items: center;
  gap: 0.5rem;
  background: rgba(192, 192, 192, 0.1);
  padding: 0.8rem 1.2rem;
  border-radius: 25px;
  border: 1px solid rgba(192, 192, 192, 0.3);
}

.engine-icon {
  font-size: 1.2rem;
  animation: rotate 3s linear infinite;
}

@keyframes rotate {
  from { transform: rotate(0deg); }
  to { transform: rotate(360deg); }
}

.app-main {
  flex: 1;
  padding: 2rem 0;
  background: rgba(192, 192, 192, 0.05);
  backdrop-filter: blur(10px);
}

.app-footer {
  background: linear-gradient(135deg, #1e3a5f 0%, #003478 100%);
  color: white;
  padding: 1.5rem 0;
  margin-top: auto;
  box-shadow: 0 -4px 20px rgba(0, 0, 0, 0.2);
}

.footer-content {
  max-width: 1200px;
  margin: 0 auto;
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0 2rem;
}

.ford-branding {
  display: flex;
  flex-direction: column;
  gap: 0.3rem;
}

.ford-text {
  font-weight: 600;
  color: #c0c0c0;
}

.tech-stack {
  font-size: 0.9rem;
  opacity: 0.8;
}

.year {
  font-weight: 500;
  color: #c0c0c0;
}

@media (max-width: 768px) {
  .app-header h1 {
    font-size: 2.2rem;
  }
  
  .app-header p {
    font-size: 1rem;
  }
  
  .app-main {
    padding: 2rem 0;
  }
}
</style>
