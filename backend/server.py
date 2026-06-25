import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
import time
import gc
import cv2
import numpy as np
import onnxruntime as ort
import llama_cpp
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware

app = FastAPI(title="Intelligent Proof Verification System API")

# Enable CORS for local testing and mobile web integration
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Constants & Paths
ONNX_MODEL_PATH = "mobilenetv4_step2_quality (1).onnx"
QWEN_MODEL_PATH = "qwen2.5-1.5b-instruct-q4_k_m.gguf"
LLAMA_MODEL_PATH = "Llama-3.2-1B-Instruct-Q4_K_M.gguf"

# Preload ONNX session
print(f"Loading ONNX Model: {ONNX_MODEL_PATH}...")
if not os.path.exists(ONNX_MODEL_PATH):
    raise FileNotFoundError(f"Missing ONNX model: {ONNX_MODEL_PATH}. Make sure to export it first.")
ort_session = ort.InferenceSession(ONNX_MODEL_PATH)
print("ONNX model loaded successfully!")

# Global cache for the SLM model
cached_slm = None
cached_slm_path = None

def get_slm(model_path: str):
    """Retrieve or load a GGUF SLM model with Metal GPU offloading."""
    global cached_slm, cached_slm_path
    if cached_slm is not None and cached_slm_path == model_path:
        return cached_slm
    
    # Free memory from previous model if loaded
    if cached_slm is not None:
        print(f"Unloading model {cached_slm_path} to free memory...")
        del cached_slm
        gc.collect()
        time.sleep(0.5) # Allow garbage collection to settle
        
    print(f"Loading SLM from: {model_path} with Metal (GPU) enabled...")
    start_time = time.time()
    # n_gpu_layers=-1 maps all layers to Metal GPU on Mac
    cached_slm = llama_cpp.Llama(
        model_path=model_path,
        n_ctx=512,
        n_gpu_layers=-1,
        verbose=False
    )
    cached_slm_path = model_path
    print(f"SLM loaded successfully in {time.time() - start_time:.2f}s!")
    return cached_slm

def preprocess_for_onnx(img_bgr: np.ndarray) -> np.ndarray:
    """Preprocess image for MobileNetV4: RGB, 224x224, normalized to ImageNet statistics."""
    # Convert BGR to RGB
    rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    # Resize
    resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_LINEAR)
    # Scale to [0.0, 1.0]
    normalized = resized.astype(np.float32) / 255.0
    # ImageNet mean & std normalization
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    normalized = (normalized - mean) / std
    # Transpose to CHW shape: (3, 224, 224)
    chw = np.transpose(normalized, (2, 0, 1))
    # Add batch dimensions: (1, 3, 224, 224)
    batch = np.expand_dims(chw, axis=0)
    return batch

def generate_actionable_instruction(error_code: str, slm_choice: str) -> str:
    """Generate friendly, jargon-free instruction for store agents via offline SLM."""
    model_path = QWEN_MODEL_PATH if slm_choice == "qwen" else LLAMA_MODEL_PATH
    
    # Fallback checks if the selected file is missing
    if not os.path.exists(model_path):
        print(f"Warning: Selected SLM {model_path} not found. Checking fallbacks...")
        if os.path.exists(QWEN_MODEL_PATH):
            model_path = QWEN_MODEL_PATH
        elif os.path.exists(LLAMA_MODEL_PATH):
            model_path = LLAMA_MODEL_PATH
        else:
            return "Validation failed. Please capture a clear, well-lit photo of the proof/document."

    llm = get_slm(model_path)
    
    system_prompt = (
        "You are an AI retail assistant. Translate technical image validation error codes into short, "
        "friendly, jargon-free, actionable instructions for a store employee on the UI. "
        "You MUST output ONLY the final friendly instruction, without any explanations, preambles, or quotes."
    )
    
    # Choose prompt format based on model type (Qwen Chat vs Llama Instruct)
    if "qwen" in model_path.lower():
        prompt = (
            f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
            f"<|im_start|>user\nTranslate error: BLURRY_MATH_GATE<|im_end|>\n"
            f"<|im_start|>assistant\nThe photo is blurry. Please hold the camera steady and retake the photo in focus.<|im_end|>\n"
            f"<|im_start|>user\nTranslate error: DARK_MATH_GATE<|im_end|>\n"
            f"<|im_start|>assistant\nThe photo is too dark. Please turn on the lights or move to a brighter spot and retake the photo.<|im_end|>\n"
            f"<|im_start|>user\nTranslate error: FAIL_NEURAL_QUALITY<|im_end|>\n"
            f"<|im_start|>assistant\nThe image quality is low. Please check the lighting, keep the paper flat, and try taking the photo again.<|im_end|>\n"
            f"<|im_start|>user\nTranslate error: {error_code}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        stop_tokens = ["<|im_end|>", "\n"]
    else:
        prompt = (
            f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{system_prompt}<|eot_id|>\n"
            f"<|start_header_id|>user<|end_header_id|>\n\nTranslate error: BLURRY_MATH_GATE<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\nThe photo is blurry. Please hold the camera steady and retake the photo in focus.<|eot_id|>\n"
            f"<|start_header_id|>user<|end_header_id|>\n\nTranslate error: DARK_MATH_GATE<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\nThe photo is too dark. Please turn on the lights or move to a brighter spot and retake the photo.<|eot_id|>\n"
            f"<|start_header_id|>user<|end_header_id|>\n\nTranslate error: FAIL_NEURAL_QUALITY<|eot_id|>"
            f"<|start_header_id|>assistant<|end_header_id|>\n\nThe image quality is low. Please check the lighting, keep the paper flat, and try taking the photo again.<|eot_id|>\n"
            f"<|start_header_id|>user<|end_header_id|>\n\nTranslate error: {error_code}<|eot_id|>\n"
            f"<|start_header_id|>assistant<|end_header_id|>\n\n"
        )
        stop_tokens = ["<|eot_id|>", "<|end_of_text|>", "\n"]
        
    start_time = time.time()
    output = llm(prompt, max_tokens=100, stop=stop_tokens)
    raw_response = output["choices"][0]["text"].strip()
    
    # Strip enclosing quotes if generated
    if raw_response.startswith('"') and raw_response.endswith('"'):
        raw_response = raw_response[1:-1]
        
    print(f"SLM generated translation in {time.time() - start_time:.4f}s: '{raw_response}'")
    return raw_response

@app.post("/validate-frame")
async def validate_frame(
    image: UploadFile = File(...),
    sharpness_threshold: int = Form(100),
    brightness_threshold: int = Form(40),
    slm_choice: str = Form("qwen") # 'qwen' or 'llama'
):
    start_total = time.time()
    
    # 1. Read uploaded image bytes
    try:
        content = await image.read()
        nparr = np.frombuffer(content, np.uint8)
        img_bgr = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise HTTPException(status_code=400, detail="Invalid image encoding.")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse uploaded image: {str(e)}")

    metrics = {
        "math_gate_ms": 0.0,
        "neural_quality_ms": 0.0,
        "slm_translation_ms": 0.0,
        "total_ms": 0.0
    }
    
    # -------------------------------------------------------------
    # STEP 1: OpenCV Pre-AI Math Gate
    # -------------------------------------------------------------
    start_math = time.time()
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    
    # A. Sharpness: Laplacian Variance
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    # B. Exposure: Grayscale Luminance Mean
    brightness_mean = np.mean(gray)
    
    metrics["math_gate_ms"] = (time.time() - start_math) * 1000.0
    print(f"STEP 1 METRICS - Sharpness: {laplacian_var:.2f} (Thresh: {sharpness_threshold}), Brightness: {brightness_mean:.2f} (Thresh: {brightness_threshold})")
    
    # Evaluate Math Gate failures (Brightness/Exposure checked first to prevent dark images from triggering blur checks)
    failure_code = None
    if brightness_mean < brightness_threshold:
        failure_code = "DARK_MATH_GATE"
    elif laplacian_var < sharpness_threshold:
        failure_code = "BLURRY_MATH_GATE"
        
    # -------------------------------------------------------------
    # STEP 2: Neural Quality CNN (MobileNetV4)
    # -------------------------------------------------------------
    if not failure_code:
        start_neural = time.time()
        try:
            # Preprocess
            input_tensor = preprocess_for_onnx(img_bgr)
            
            # ONNX Inference
            input_name = ort_session.get_inputs()[0].name
            ort_outputs = ort_session.run(None, {input_name: input_tensor})
            logits = ort_outputs[0][0] # shape [2]
            
            # Predict class with highest logit
            prediction = int(np.argmax(logits))
            metrics["neural_quality_ms"] = (time.time() - start_neural) * 1000.0
            print(f"STEP 2 METRICS - Logits: {logits}, Predicted Index: {prediction}")
            
            # Index 0 indicates quality failure
            if prediction == 0:
                failure_code = "FAIL_NEURAL_QUALITY"
        except Exception as e:
            print(f"ONNX Inference Error: {str(e)}")
            failure_code = "FAIL_NEURAL_QUALITY" # safe fallback
            
    # -------------------------------------------------------------
    # STEP 3: SLM Error Translation
    # -------------------------------------------------------------
    slm_instruction = None
    status = "PASS"
    
    if failure_code:
        status = "FAIL"
        start_slm = time.time()
        try:
            slm_instruction = generate_actionable_instruction(failure_code, slm_choice)
        except Exception as e:
            print(f"SLM Translation Error: {str(e)}")
            # Fallback static messages
            fallbacks = {
                "BLURRY_MATH_GATE": "The image is blurry. Please hold the camera steady and retake the photo in focus.",
                "DARK_MATH_GATE": "The image is too dark. Please turn on the lights or move to a brighter spot.",
                "FAIL_NEURAL_QUALITY": "The document quality is poor. Please ensure the document is flat, well-lit, and in focus."
            }
            slm_instruction = fallbacks.get(failure_code, "Verification failed. Please capture and upload a clearer photo.")
        metrics["slm_translation_ms"] = (time.time() - start_slm) * 1000.0
        
    # Final Telemetry
    metrics["total_ms"] = (time.time() - start_total) * 1000.0
    
    return {
        "status": status,
        "error_code": failure_code,
        "instruction": slm_instruction,
        "telemetry": {
            "sharpness_score": float(laplacian_var),
            "brightness_score": float(brightness_mean),
            "latency": metrics
        }
    }

if __name__ == "__main__":
    import uvicorn
    # Start FastAPI server on port 8000
    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
