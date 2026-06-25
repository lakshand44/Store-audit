import { NativeModules, Platform } from 'react-native';
import { OrtSession } from 'react-native-onnx'; // Assuming react-native-onnx package usage

// Configuration for local server connections depending on platform emulators
const LOCAL_BACKEND_URL = Platform.OS === 'android' ? 'http://10.0.2.2:8000' : 'http://localhost:8000';

interface PipelineTelemetry {
  sharpness_score: number;
  brightness_score: number;
  latency: {
    math_gate_ms: number;
    neural_quality_ms: number;
    object_detect_ms: number;
    slm_translation_ms: number;
    total_ms: number;
  };
}

interface PipelineResult {
  status: 'PASS' | 'FAIL';
  error_code: string | null;
  instruction: string | null;
  telemetry: PipelineTelemetry;
}

export class ValidationPipelineEngine {
  private static onnxSession: any = null;

  /**
   * Initialize local ONNX Session using mobilenetv4_step2_quality.onnx
   */
  private static async initOnnxSession() {
    if (this.onnxSession) return;
    try {
      console.log('Loading mobilenetv4_step2_quality.onnx...');
      // In React Native, the file is referenced from assets or local path
      this.onnxSession = await OrtSession.create('file:///android_asset/mobilenetv4_step2_quality.onnx'); 
    } catch (err) {
      console.error('Failed to initialize ONNX Runtime session:', err);
    }
  }

  /**
   * Runs the complete sequential validation pipeline
   */
  public static async runPipeline(frameUri: string): Promise<PipelineResult> {
    const startTime = Date.now();
    const latencies = {
      math_gate_ms: 0,
      neural_quality_ms: 0,
      object_detect_ms: 0,
      slm_translation_ms: 0,
      total_ms: 0,
    };

    let sharpness = 0;
    let brightness = 0;
    let failureCode: string | null = null;

    // -------------------------------------------------------------
    // STEP 1: OpenCV Local Math Gate (Native Bridge)
    // -------------------------------------------------------------
    const step1Start = Date.now();
    try {
      if (NativeModules.OpenCVBridge) {
        // Native Module performs Laplacian Variance & Grayscale Mean
        const result = await NativeModules.OpenCVBridge.analyzeFrame(frameUri);
        sharpness = result.sharpness;
        brightness = result.brightness;
      } else {
        // Simulated fallback values for mock/emulator testing
        console.warn('OpenCVBridge NativeModule is not linked. Using mock math gate results.');
        sharpness = 120; // Passes sharpness (> 100)
        brightness = 55;  // Passes exposure (> 40)
      }
      
      latencies.math_gate_ms = Date.now() - step1Start;

      // Check Math Gate boundaries
      if (brightness < 40) {
        failureCode = 'DARK_MATH_GATE';
      } else if (sharpness < 100) {
        failureCode = 'BLURRY_MATH_GATE';
      }
    } catch (err) {
      console.error('Native OpenCV execution failed:', err);
      failureCode = 'BLURRY_MATH_GATE'; // Safe fallback
      latencies.math_gate_ms = Date.now() - step1Start;
    }

    // -------------------------------------------------------------
    // STEP 2: MobileNetV4 Neural Quality Validation (ONNX Runtime Mobile)
    // -------------------------------------------------------------
    if (!failureCode) {
      const step2Start = Date.now();
      try {
        await this.initOnnxSession();
        
        // 1. Image preprocessing: resize to 224x224 and normalize.
        // Usually handled via custom native helper or js typed arrays.
        const inputTensor = await this.preprocessImageToTensor(frameUri);
        
        if (this.onnxSession) {
          const outputs = await this.onnxSession.run({ input: inputTensor });
          const logits = outputs.output.data; // Expected output tensor shape [2]
          
          // Index argmax logic: 0 = Quality failure, 1 = Quality passes
          const predictedIndex = logits[0] > logits[1] ? 0 : 1;
          
          if (predictedIndex === 0) {
            failureCode = 'FAIL_NEURAL_QUALITY';
          }
        } else {
          // Simulation fallback if ONNX session is uninitialized
          console.warn('ONNX Session not available. Simulating neural pass.');
        }
      } catch (err) {
        console.error('ONNX Runtime execution failed:', err);
        failureCode = 'FAIL_NEURAL_QUALITY';
      }
      latencies.neural_quality_ms = Date.now() - step2Start;
    }

    // -------------------------------------------------------------
    // STEP 3: YOLO Object Detection Compliance (Deferred Sprint Feature)
    // -------------------------------------------------------------
    if (!failureCode) {
      const step3Start = Date.now();
      const step3Passed = await this.executeStep3ObjectDetection(frameUri);
      latencies.object_detect_ms = Date.now() - step3Start;
      
      if (!step3Passed) {
        failureCode = 'FAIL_OBJECT_DETECTION';
      }
    }

    // -------------------------------------------------------------
    // STEP 4: Local SLM Offline Failure Translation
    // -------------------------------------------------------------
    let slmInstruction: string | null = null;
    if (failureCode) {
      const slmStart = Date.now();
      try {
        slmInstruction = await this.fetchSLMTranslation(failureCode);
      } catch (err) {
        console.error('Failed to translate error code via offline SLM:', err);
        // Direct local fallbacks
        const localFallbacks: Record<string, string> = {
          BLURRY_MATH_GATE: 'The photo is blurry. Please hold your camera steady and try again.',
          DARK_MATH_GATE: 'The scene is too dark. Move to a well-lit area or turn on your flash.',
          FAIL_NEURAL_QUALITY: 'Document quality is low. Ensure the document is flat and readable.',
        };
        slmInstruction = localFallbacks[failureCode] || 'Image validation failed.';
      }
      latencies.slm_translation_ms = Date.now() - slmStart;
    }

    latencies.total_ms = Date.now() - startTime;

    return {
      status: failureCode ? 'FAIL' : 'PASS',
      error_code: failureCode,
      instruction: slmInstruction,
      telemetry: {
        sharpness_score: sharpness,
        brightness_score: brightness,
        latency: latencies,
      },
    };
  }

  /**
   * YOLO Bounding Box Object Detection (Deferred Feature Stub)
   */
  private static async executeStep3ObjectDetection(frameUri: string): Promise<boolean> {
    return new Promise((resolve) => {
      // Defaults to true during sprint prototyping phase
      setTimeout(() => resolve(true), 5); 
    });
  }

  /**
   * Fetches friendly translations from local FastAPI SLM proxy
   */
  private static async fetchSLMTranslation(errorCode: string): Promise<string> {
    const response = await fetch(`${LOCAL_BACKEND_URL}/validate-frame`, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/x-www-form-urlencoded',
      },
      // Send a small stub request to trigger SLM translation flow
      body: `sharpness_threshold=100&brightness_threshold=40&slm_choice=qwen`, 
    });
    
    if (!response.ok) {
      throw new Error(`Failed to contact local SLM server: ${response.statusText}`);
    }
    
    const data = await response.json();
    return data.instruction || 'Verification failed. Please retake the photo.';
  }

  /**
   * Upload frame image payload to server (Only when a clean sweep pass occurs)
   */
  public static async uploadProof(frameUri: string): Promise<void> {
    const formData = new FormData();
    formData.append('file', {
      uri: frameUri,
      name: 'proof_frame.jpg',
      type: 'image/jpeg',
    } as any);

    const response = await fetch(`${LOCAL_BACKEND_URL}/upload-proof`, {
      method: 'POST',
      body: formData,
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });

    if (!response.ok) {
      throw new Error(`Upload server returned code ${response.status}`);
    }
    console.log('Proof uploaded successfully!');
  }

  /**
   * Mock Image tensor normalization utility (224x224 CHW Float32Array)
   */
  private static async preprocessImageToTensor(frameUri: string): Promise<Float32Array> {
    // Allocation for 3 channels x 224 height x 224 width
    const totalPixels = 3 * 224 * 224;
    const tensorBuffer = new Float32Array(totalPixels);
    
    // In production, load pixels from native side and fill tensorBuffer
    for (let i = 0; i < totalPixels; i++) {
      tensorBuffer[i] = Math.random(); // Mock preprocessed float inputs
    }
    return tensorBuffer;
  }
}
