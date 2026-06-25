# Intelligent Proof Verification Gate (Edge AI Monorepo)

A production-grade, multi-stage image verification pipeline for retail audit verification. This repository contains the edge AI backend, the React web dashboard, and the React Native cross-platform mobile client.

## Repository Structure

```
├── backend/                       # FastAPI Offline Edge AI backend
│   ├── server.py                  # API service preloading ONNX & SLM
│   ├── test_pipeline.py           # Integration test script for the pipeline
│   ├── requirements.txt           # Backend Python package list
│   └── mobilenetv4_step2_quality (1).onnx # 10MB trained MobileNetV4 ONNX model
│
├── mobile/                        # React Native (v0.86.0) Mobile Application
│   ├── android/                   # Native Android Studio Project (SDK 34)
│   ├── ios/                       # Native Xcode Project (Xcode 15)
│   ├── src/
│   │   ├── components/            # AuditCameraScreen (with Gyro/Exposure HUD alerts)
│   │   └── services/              # ValidationPipelineEngine (ONNX, OpenCV, SLM router)
│   └── package.json               # Mobile npm configurations
│
├── web/                           # React TypeScript + Vite Web Dashboard
│   ├── src/
│   │   ├── App.tsx                # Main verification dashboard (Webcam, Dropzone, Stats)
│   │   └── App.css                # Premium styling (glowing cards, responsive dashboard)
│   └── package.json               # Web npm configurations
│
└── .gitignore                     # Git ignore rules (ignores heavy GGUF models & build folders)
```

---

## Getting Started

### 1. Run the Backend API
The Python backend loads the heavy ONNX models and offline GGUF language models to translate image validation errors.

1. Ensure dependencies are installed in your virtual environment:
   ```bash
   source ./venv/bin/activate
   pip install -r backend/requirements.txt
   ```
2. Navigate to the backend directory and start the FastAPI server on port `8000`:
   ```bash
   cd backend
   python3 server.py
   ```
   *Note: If you run it locally on port `8000`, the mobile and web clients will connect to it automatically.*

### 2. Run the React Web UI
The web dashboard allows testing the camera frame validation directly from any web browser.

1. Navigate to the web folder and install dependencies:
   ```bash
   cd web
   npm install
   ```
2. Run the local Vite dev server:
   ```bash
   npm run dev
   ```
3. Open `http://localhost:5173` in your browser.

### 3. Run the React Native Mobile App (iOS / Android)
The mobile app features real-time 60Hz gyroscope HUD stabilizers and VisionCamera framing grid indicators.

1. Navigate to the mobile folder and install dependencies:
   ```bash
   cd mobile
   npm install
   ```
2. **For iOS Devices/Simulators:**
   Set Xcode Command Line Tools to your installed Xcode 15 path:
   ```bash
   sudo xcode-select --switch /Applications/Xcode.app/Contents/Developer
   cd ios && bundle exec pod install && cd ..
   npx react-native run-ios --simulator="iPhone 14"
   ```
3. **For Android Devices/Emulators:**
   ```bash
   npx react-native run-android
   ```
