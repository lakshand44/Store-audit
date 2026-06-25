import React, { useState, useEffect, useRef } from 'react';
import './App.css';

interface TelemetryData {
  sharpness_score: number;
  brightness_score: number;
  latency: {
    math_gate_ms: number;
    neural_quality_ms: number;
    slm_translation_ms: number;
    total_ms: number;
  };
}

interface ValidationResponse {
  status: 'PASS' | 'FAIL';
  error_code: string | null;
  instruction: string | null;
  telemetry: TelemetryData;
}

export default function App() {
  // Mode selection: 'camera' or 'file'
  const [currentMode, setCurrentMode] = useState<'camera' | 'file'>('camera');
  const [stream, setStream] = useState<MediaStream | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [isProcessing, setIsProcessing] = useState(false);
  const [isDragging, setIsDragging] = useState(false);

  // STEP 0: Real-Time Hardware HUD Pre-Check Warning States
  const [isTooShaky, setIsTooShaky] = useState(false);
  const [isLowLight, setIsLowLight] = useState(false);

  // Configuration Sliders
  const [sharpnessThreshold, setSharpnessThreshold] = useState(100);
  const [brightnessThreshold, setBrightnessThreshold] = useState(40);
  const [slmChoice, setSlmChoice] = useState<'qwen' | 'llama'>('qwen');

  // Response Results & Telemetry
  const [validationResult, setValidationResult] = useState<ValidationResponse | null>(null);
  const [apiError, setApiError] = useState<string | null>(null);
  const [clientDuration, setClientDuration] = useState<string | null>(null);
  const [showSuccessModal, setShowSuccessModal] = useState(false);

  // Element Refs
  const videoRef = useRef<HTMLVideoElement | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const analysisCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const frameIntervalRef = useRef<number | null>(null);
  const lastMousePos = useRef({ x: 0, y: 0, time: 0 });

  // Initialize camera and motion sensors when mode is 'camera'
  useEffect(() => {
    if (currentMode === 'camera') {
      startCamera();
      setupSensors();
    } else {
      stopCamera();
      teardownSensors();
      setIsTooShaky(false);
      setIsLowLight(false);
    }
    return () => {
      stopCamera();
      teardownSensors();
    };
  }, [currentMode]);

  // Request & Bind Camera Stream
  const startCamera = async () => {
    try {
      const mediaStream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: 'environment', width: 640, height: 480 },
        audio: false,
      });
      setStream(mediaStream);
      if (videoRef.current) {
        videoRef.current.srcObject = mediaStream;
        // Start Step 0 Frame analyzer loop
        videoRef.current.onloadedmetadata = () => {
          startRealTimeFrameAnalyzer();
        };
      }
    } catch (err) {
      console.warn('Failed to access environment camera, falling back to default:', err);
      try {
        const fallbackStream = await navigator.mediaDevices.getUserMedia({
          video: true,
          audio: false,
        });
        setStream(fallbackStream);
        if (videoRef.current) {
          videoRef.current.srcObject = fallbackStream;
          videoRef.current.onloadedmetadata = () => {
            startRealTimeFrameAnalyzer();
          };
        }
      } catch (fallbackErr) {
        console.error('Camera block / access error:', fallbackErr);
        alert('Webcam access unavailable. Switching to File Upload mode.');
        setCurrentMode('file');
      }
    }
  };

  const stopCamera = () => {
    if (stream) {
      stream.getTracks().forEach((track) => track.stop());
      setStream(null);
    }
    if (frameIntervalRef.current) {
      cancelAnimationFrame(frameIntervalRef.current);
      frameIntervalRef.current = null;
    }
  };

  // Real-Time Frame exposure coefficient estimator (Step 0 low light check)
  const startRealTimeFrameAnalyzer = () => {
    if (frameIntervalRef.current) cancelAnimationFrame(frameIntervalRef.current);

    const checkFrame = () => {
      if (videoRef.current && !videoRef.current.paused && !videoRef.current.ended) {
        // Render 20x20 preview of video frame onto a hidden canvas for light analysis
        const canvas = analysisCanvasRef.current || document.createElement('canvas');
        canvas.width = 20;
        canvas.height = 20;
        const ctx = canvas.getContext('2d');
        
        if (ctx) {
          ctx.drawImage(videoRef.current, 0, 0, 20, 20);
          const imgData = ctx.getImageData(0, 0, 20, 20);
          const data = imgData.data;
          
          let totalLuminance = 0;
          for (let i = 0; i < data.length; i += 4) {
            const r = data[i];
            const g = data[i + 1];
            const b = data[i + 2];
            // Standard relative luminance formula
            const luma = 0.299 * r + 0.587 * g + 0.114 * b;
            totalLuminance += luma;
          }
          
          const averageLuminance = totalLuminance / (20 * 20);
          
          // Trigger warning if average luminance is below brightnessThreshold
          setIsLowLight(averageLuminance < brightnessThreshold);
        }
      }
      frameIntervalRef.current = requestAnimationFrame(checkFrame);
    };

    frameIntervalRef.current = requestAnimationFrame(checkFrame);
  };

  // Setup Gyroscope Motion Listeners (Step 0 motion check)
  const setupSensors = () => {
    // 1. Mobile Gyroscope sensor check
    if (window.DeviceMotionEvent) {
      window.addEventListener('devicemotion', handleDeviceMotion);
    }

    // 2. Desktop Fallback: Measure Mouse velocity to simulate camera shake on desktop computers
    window.addEventListener('mousemove', handleMouseMove);
  };

  const teardownSensors = () => {
    if (window.DeviceMotionEvent) {
      window.removeEventListener('devicemotion', handleDeviceMotion);
    }
    window.removeEventListener('mousemove', handleMouseMove);
  };

  const handleDeviceMotion = (e: DeviceMotionEvent) => {
    const rotation = e.rotationRate;
    if (rotation) {
      // Calculate rotation delta magnitude (|x| + |y| + |z|)
      const magnitude =
        Math.abs(rotation.alpha || 0) +
        Math.abs(rotation.beta || 0) +
        Math.abs(rotation.gamma || 0);
      
      // If magnitude > 2.5, flag shake
      setIsTooShaky(magnitude > 2.5);
    }
  };

  // Simulates camera shake based on high mouse speed (for desktop developers to test the HUD)
  const handleMouseMove = (e: MouseEvent) => {
    const now = performance.now();
    const dt = now - lastMousePos.current.time;
    if (dt > 10) {
      const dx = e.clientX - lastMousePos.current.x;
      const dy = e.clientY - lastMousePos.current.y;
      const distance = Math.sqrt(dx * dx + dy * dy);
      const speed = distance / dt; // pixels per millisecond

      // If mouse speed is fast, trigger Hold Steady warning
      if (speed > 2.8) {
        setIsTooShaky(true);
        // Clear warning after 1 second of mouse stillness
        setTimeout(() => setIsTooShaky(false), 1000);
      }
      
      lastMousePos.current = { x: e.clientX, y: e.clientY, time: now };
    }
  };

  // Drag and Drop triggers
  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };

  const handleDragLeave = () => {
    setIsDragging(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileSelect(e.dataTransfer.files[0]);
    }
  };

  const handleFileSelect = (file: File) => {
    if (!file.type.startsWith('image/')) {
      alert('Please upload a valid image file.');
      return;
    }
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setValidationResult(null);
    setApiError(null);
  };

  const handleClearPreview = () => {
    setSelectedFile(null);
    setPreviewUrl(null);
    setValidationResult(null);
    setApiError(null);
    if (currentMode === 'camera') {
      startCamera();
    }
  };

  // Pipeline submission
  const executeValidation = async () => {
    if (isProcessing || isTooShaky || isLowLight) return;

    let imageBlob: Blob | null = null;

    if (currentMode === 'camera') {
      if (!stream || !videoRef.current) {
        alert('Webcam is not active.');
        return;
      }
      // Capture frame from video player to hidden canvas
      const canvas = document.createElement('canvas');
      canvas.width = videoRef.current.videoWidth || 640;
      canvas.height = videoRef.current.videoHeight || 480;
      const ctx = canvas.getContext('2d');
      if (ctx) {
        ctx.drawImage(videoRef.current, 0, 0, canvas.width, canvas.height);
      }
      imageBlob = await new Promise<Blob | null>((resolve) =>
        canvas.toBlob((blob) => resolve(blob), 'image/jpeg', 0.95)
      );
      if (imageBlob) {
        setPreviewUrl(canvas.toDataURL('image/jpeg'));
        stopCamera();
      }
    } else {
      if (!selectedFile) {
        alert('Please drop or select an image file first.');
        return;
      }
      imageBlob = selectedFile;
    }

    if (!imageBlob) {
      alert('Failed to process image frame.');
      return;
    }

    // Build payload
    const formData = new FormData();
    formData.append('image', imageBlob, 'frame.jpg');
    formData.append('sharpness_threshold', sharpnessThreshold.toString());
    formData.append('brightness_threshold', brightnessThreshold.toString());
    formData.append('slm_choice', slmChoice);

    setIsProcessing(true);
    setValidationResult(null);
    setApiError(null);

    const clientStartTime = performance.now();

    try {
      // Connect to FastAPI server running locally
      const response = await fetch('http://localhost:8000/validate-frame', {
        method: 'POST',
        body: formData,
      });

      if (!response.ok) {
        throw new Error(`API returned error status: ${response.status}`);
      }

      const data: ValidationResponse = await response.json();
      setValidationResult(data);
      setClientDuration((performance.now() - clientStartTime).toFixed(1));
    } catch (err: any) {
      console.error(err);
      setApiError(err.message || 'Failed to connect to local verification server.');
    } finally {
      setIsProcessing(false);
    }
  };

  // Lock shutter button state if any Step 0 warning is active
  const isShutterLocked = isTooShaky || isLowLight || isProcessing;

  return (
    <div className="dashboard-container">
      <canvas ref={analysisCanvasRef} style={{ display: 'none' }} />
      {/* Background ambient glows */}
      <div className="glow-bg glow-1"></div>
      <div className="glow-bg glow-2"></div>

      {/* Info Panel (Left side) */}
      <div className="desktop-info">
        <div className="app-branding">
          <span className="badge">Phase 1 Operational</span>
          <h1>Intelligent Proof<br /><span className="gradient-text">Verification Gate</span></h1>
          <p>An edge-based proof validator executing local computer vision algorithms and a MobileNetV4 deep CNN prior to cloud uploading. Error codes are translated locally on failure using local Small Language Models (SLM).</p>
        </div>

        <div className="pipeline-flow">
          <h3>Validation Stages</h3>
          <div className="flow-step completed">
            <div className="step-num">0</div>
            <div className="step-details">
              <h4>Real-Time HUD Pre-Check</h4>
              <p>Monitors hardware gyroscope stability (60Hz) and average light exposure coefficients in the browser preview.</p>
            </div>
          </div>
          <div className="flow-step completed">
            <div className="step-num">1</div>
            <div className="step-details">
              <h4>OpenCV Pre-AI Math Gate</h4>
              <p>Checks image sharpness via Laplacian Variance and brightness via pixel mean.</p>
            </div>
          </div>
          <div className="flow-step completed">
            <div className="step-num">2</div>
            <div className="step-details">
              <h4>MobileNetV4 CNN Quality Check</h4>
              <p>Performs semantic validation checks using a local ONNX runtime engine.</p>
            </div>
          </div>
          <div className="flow-step deferred">
            <div className="step-num">3</div>
            <div className="step-details">
              <h4>YOLO Object Detection</h4>
              <p>Deferred to future sprints for bounding-box and receipt logo matching.</p>
            </div>
          </div>
        </div>

        <div className="environment-card">
          <h3>Active Environment Settings</h3>
          <div className="env-row">
            <span className="label">Endpoint:</span>
            <span className="value font-mono">http://localhost:8000</span>
          </div>
          <div className="env-row">
            <span className="label">SLM Accel:</span>
            <span className="value font-mono">llama-cpp-python (Metal GPU)</span>
          </div>
        </div>
      </div>

      {/* Device frame preview panel (Right side) */}
      <div className="phone-wrapper">
        <div className="phone-frame">
          <div className="phone-notch"></div>
          <div className="phone-screen">
            <header className="app-header">
              <div className="status-indicator">
                <span className="status-dot online"></span>
                <span className="status-text font-mono">STEP 0 PRE-CHECK ACTIVE</span>
              </div>
              <div className="logo">
                <svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                  <path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z" />
                </svg>
                <span>StoreVerify Web</span>
              </div>
            </header>

            <main className="app-content">
              {/* Media Mode Toggler */}
              <div className="source-toggle">
                <button
                  onClick={() => setCurrentMode('camera')}
                  className={`toggle-btn ${currentMode === 'camera' ? 'active' : ''}`}
                >
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M23 19a2 2 0 0 1-2 2H3a2 2 0 0 1-2-2V8a2 2 0 0 1 2-2h4l2-3h6l2 3h4a2 2 0 0 1 2 2z" />
                    <circle cx="12" cy="13" r="4" />
                  </svg>
                  Live Camera
                </button>
                <button
                  onClick={() => setCurrentMode('file')}
                  className={`toggle-btn ${currentMode === 'file' ? 'active' : ''}`}
                >
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4M17 8l-5-5-5 5M12 3v12" />
                  </svg>
                  Upload Photo
                </button>
              </div>

              {/* Viewport Box */}
              <div className="media-container">
                {previewUrl ? (
                  <div className="media-viewport">
                    <img id="preview-image" src={previewUrl} alt="Capture preview" />
                    <button onClick={handleClearPreview} className="btn-icon">
                      <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                        <line x1="18" y1="6" x2="6" y2="18" />
                        <line x1="6" y1="6" x2="18" y2="18" />
                      </svg>
                    </button>
                  </div>
                ) : currentMode === 'camera' ? (
                  <div className="media-viewport">
                    <video ref={videoRef} autoPlay playsInline muted></video>
                    <div className="camera-grid-overlay"></div>

                    {/* Step 0 Real-time HUD Alerts Overlay */}
                    <div className="hud-overlay">
                      {isTooShaky && (
                        <div className="hud-alert danger-alert">
                          <span>🛑 HOLD CAMERA STEADY</span>
                        </div>
                      )}
                      {isLowLight && (
                        <div className="hud-alert warning-alert">
                          <span>⚠️ LOW LIGHT DETECTED</span>
                        </div>
                      )}
                    </div>
                  </div>
                ) : (
                  <div
                    className={`drop-zone ${isDragging ? 'dragging' : ''}`}
                    onDragOver={handleDragOver}
                    onDragLeave={handleDragLeave}
                    onDrop={handleDrop}
                    onClick={() => fileInputRef.current?.click()}
                  >
                    <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5">
                      <rect x="3" y="3" width="18" height="18" rx="2" ry="2" />
                      <circle cx="8.5" cy="8.5" r="1.5" />
                      <polyline points="21 15 16 10 5 21" />
                    </svg>
                    <p className="drop-title">Drag & Drop Image</p>
                    <p className="drop-subtitle">or click to choose file</p>
                    <input
                      ref={fileInputRef}
                      type="file"
                      accept="image/*"
                      onChange={(e) => e.target.files?.[0] && handleFileSelect(e.target.files[0])}
                      style={{ display: 'none' }}
                    />
                  </div>
                )}
              </div>

              {/* Validation Trigger Action - Locked when Step 0 flags are active */}
              <button
                onClick={executeValidation}
                className={`btn btn-primary ${isShutterLocked ? 'btn-locked' : ''}`}
                disabled={isShutterLocked || (!previewUrl && currentMode === 'file' && !selectedFile)}
              >
                <span>
                  {isProcessing
                    ? 'RUNNING PIPELINE...'
                    : isTooShaky
                    ? '🛑 SHUTTER LOCKED (SHAKY)'
                    : isLowLight
                    ? '⚠️ SHUTTER LOCKED (DARK)'
                    : 'VALIDATE PROOF FRAME'}
                </span>
                {isProcessing && <div className="spinner"></div>}
              </button>

              {/* Dynamic Results Status Panel */}
              {(validationResult || apiError || isProcessing) && (
                <div className="result-panel">
                  {isProcessing && (
                    <div className="loading-state">
                      <div className="pulse-loader"></div>
                      <p>Evaluating edge constraints on local server...</p>
                    </div>
                  )}

                  {apiError && (
                    <div className="status-card fail">
                      <div className="status-header">
                        <div className="status-icon">❌</div>
                        <div className="status-meta">
                          <h3>CONNECTION ERROR</h3>
                          <p className="font-mono text-danger">API_OFFLINE</p>
                        </div>
                      </div>
                      <div className="slm-instruction-box">
                        <p className="instruction-text">{apiError}</p>
                      </div>
                    </div>
                  )}

                  {validationResult && !isProcessing && (
                    <>
                      {validationResult.status === 'PASS' ? (
                        <div className="status-card pass">
                          <div className="status-header">
                            <div className="status-icon">✓</div>
                            <div className="status-meta">
                              <h3>PASSED VERIFICATION</h3>
                              <p>Mathematical & Neural criteria met.</p>
                            </div>
                          </div>
                          <button onClick={() => setShowSuccessModal(true)} className="btn btn-success">
                            <span>ALLOW CLOUD UPLOAD</span>
                          </button>
                        </div>
                      ) : (
                        <div className="status-card fail">
                          <div className="status-header">
                            <div className="status-icon">!</div>
                            <div className="status-meta">
                              <h3>VALIDATION FAILED</h3>
                              <p className="font-mono text-danger">{validationResult.error_code}</p>
                            </div>
                          </div>
                          <div className="slm-instruction-box">
                            <div className="slm-header">
                              <span>SLM Translated Guidance</span>
                            </div>
                            <p className="instruction-text">{validationResult.instruction}</p>
                          </div>
                        </div>
                      )}
                    </>
                  )}
                </div>
              )}

              {/* Config Panel */}
              <div className="config-panel">
                <h3 className="panel-title">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <circle cx="12" cy="12" r="3" />
                    <path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 0 1-4 0v-.09A1.65 1.65 0 0 0 9 19.4a1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 0 1 0-4h.09A1.65 1.65 0 0 0 4.6 9a1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33H9a1.65 1.65 0 0 0 1-1.51V3a2 2 0 0 1 4 0v.09a1.65 1.65 0 0 0 1 1.51 1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82V9a1.65 1.65 0 0 0 1.51 1H21a2 2 0 0 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z" />
                  </svg>
                  Validation Thresholds
                </h3>

                <div className="config-row">
                  <div className="slider-header">
                    <span className="label">Sharpness Threshold:</span>
                    <span className="val-badge">{sharpnessThreshold}</span>
                  </div>
                  <input
                    type="range"
                    min="10"
                    max="300"
                    value={sharpnessThreshold}
                    onChange={(e) => setSharpnessThreshold(parseInt(e.target.value))}
                  />
                  <span className="help-text">Laplacian variance sharpness limit.</span>
                </div>

                <div className="config-row">
                  <div className="slider-header">
                    <span className="label">Brightness Threshold:</span>
                    <span className="val-badge">{brightnessThreshold}</span>
                  </div>
                  <input
                    type="range"
                    min="10"
                    max="150"
                    value={brightnessThreshold}
                    onChange={(e) => setBrightnessThreshold(parseInt(e.target.value))}
                  />
                  <span className="help-text">Grayscale pixel intensity average limit.</span>
                </div>

                <div className="config-row">
                  <span className="label select-label">offline SLM model:</span>
                  <div className="engine-selector">
                    <label className="engine-opt">
                      <input
                        type="radio"
                        name="slm"
                        value="qwen"
                        checked={slmChoice === 'qwen'}
                        onChange={() => setSlmChoice('qwen')}
                      />
                      <div className="opt-card">
                        <span>Qwen 2.5 (1.5B)</span>
                        <small>Detailed & Friendly</small>
                      </div>
                    </label>
                    <label className="engine-opt">
                      <input
                        type="radio"
                        name="slm"
                        value="llama"
                        checked={slmChoice === 'llama'}
                        onChange={() => setSlmChoice('llama')}
                      />
                      <div className="opt-card">
                        <span>Llama 3.2 (1B)</span>
                        <small>Fast Offline Edge</small>
                      </div>
                    </label>
                  </div>
                </div>
              </div>

              {/* Core Telemetry Panel */}
              <div className="telemetry-panel">
                <h3 className="panel-title">
                  <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2">
                    <line x1="18" y1="20" x2="18" y2="10" />
                    <line x1="12" y1="20" x2="12" y2="4" />
                    <line x1="6" y1="20" x2="6" y2="14" />
                  </svg>
                  Core Telemetry Metrics
                </h3>
                <div className="metric-grid">
                  <div className="metric-card">
                    <div className="label">Sharpness</div>
                    <div className="value font-mono">
                      {validationResult ? Math.round(validationResult.telemetry.sharpness_score) : '--'}
                    </div>
                  </div>
                  <div className="metric-card">
                    <div className="label">Brightness</div>
                    <div className="value font-mono">
                      {validationResult ? Math.round(validationResult.telemetry.brightness_score) : '--'}
                    </div>
                  </div>
                </div>

                <div className="latency-list">
                  <div className="latency-row">
                    <span>Math Gates (OpenCV)</span>
                    <span className="time-val">
                      {validationResult ? `${validationResult.telemetry.latency.math_gate_ms.toFixed(1)} ms` : '--'}
                    </span>
                  </div>
                  <div className="latency-row">
                    <span>Neural CNN Quality (ONNX)</span>
                    <span className="time-val">
                      {validationResult
                        ? validationResult.telemetry.latency.neural_quality_ms > 0
                          ? `${validationResult.telemetry.latency.neural_quality_ms.toFixed(1)} ms`
                          : 'Skipped'
                        : '--'}
                    </span>
                  </div>
                  <div className="latency-row">
                    <span>Error Translation (SLM)</span>
                    <span className="time-val">
                      {validationResult
                        ? validationResult.telemetry.latency.slm_translation_ms > 0
                          ? `${validationResult.telemetry.latency.slm_translation_ms.toFixed(1)} ms`
                          : 'Skipped'
                        : '--'}
                    </span>
                  </div>
                  <div className="latency-row total">
                    <span>Total Duration (Client-Side)</span>
                    <span className="time-val">{clientDuration ? `${clientDuration} ms` : '--'}</span>
                  </div>
                </div>
              </div>
            </main>

            <div className="home-indicator"></div>
          </div>
        </div>
      </div>

      {/* Success Modal */}
      {showSuccessModal && (
        <div className="modal-overlay">
          <div className="modal-card">
            <div className="modal-icon">✓</div>
            <h2>Verification Approved</h2>
            <p>Image proof has successfully passed all mathematical and neural deep learning constraints. The package has been finalized and queued for upload.</p>
            <button onClick={() => setShowSuccessModal(false)} className="btn btn-success">Done</button>
          </div>
        </div>
      )}
    </div>
  );
}
