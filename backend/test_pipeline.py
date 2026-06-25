import os
import cv2
import numpy as np
from fastapi.testclient import TestClient

# Create the test images directory in the workspace
TEST_IMG_DIR = "test_images"
os.makedirs(TEST_IMG_DIR, exist_ok=True)

# Generate synthetic test images
def generate_test_images():
    print("Generating synthetic test images for validation...")
    
    # 1. Clear / Sharp Image
    clear_img = np.ones((400, 400, 3), dtype=np.uint8) * 240 # Light background
    # Draw some high contrast crisp shapes and text
    cv2.rectangle(clear_img, (50, 50), (350, 350), (0, 0, 0), 3)
    cv2.putText(clear_img, "STORE AUDIT PROOF", (70, 200), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    cv2.putText(clear_img, "ID: 987654321", (70, 250), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
    clear_path = os.path.join(TEST_IMG_DIR, "clear.jpg")
    cv2.imwrite(clear_path, clear_img)
    
    # 2. Blurry Image (Apply strong Gaussian Blur)
    blurry_img = cv2.GaussianBlur(clear_img, (25, 25), 0)
    blurry_path = os.path.join(TEST_IMG_DIR, "blurry.jpg")
    cv2.imwrite(blurry_path, blurry_img)
    
    # 3. Dark Image (Scale pixel values down)
    dark_img = (clear_img * 0.1).astype(np.uint8)
    dark_path = os.path.join(TEST_IMG_DIR, "dark.jpg")
    cv2.imwrite(dark_path, dark_img)
    
    print("Synthetic images saved to:", TEST_IMG_DIR)
    return clear_path, blurry_path, dark_path

def test_pipeline():
    clear_path, blurry_path, dark_path = generate_test_images()
    
    # Import app from server.py (which preloads ONNX)
    from server import app
    client = TestClient(app)
    
    # --- TEST 1: Blurry image check ---
    print("\n--- Running Test 1: Blurry Image Gate ---")
    with open(blurry_path, "rb") as f:
        response = client.post(
            "/validate-frame",
            files={"image": ("blurry.jpg", f, "image/jpeg")},
            data={"sharpness_threshold": 100, "brightness_threshold": 40, "slm_choice": "qwen"}
        )
    assert response.status_code == 200
    res_data = response.json()
    print("Response for blurry image:", res_data)
    assert res_data["status"] == "FAIL"
    assert res_data["error_code"] == "BLURRY_MATH_GATE"
    assert "blurry" in res_data["instruction"].lower()
    
    # --- TEST 2: Dark image check ---
    print("\n--- Running Test 2: Dark Image Gate ---")
    with open(dark_path, "rb") as f:
        response = client.post(
            "/validate-frame",
            files={"image": ("dark.jpg", f, "image/jpeg")},
            data={"sharpness_threshold": 100, "brightness_threshold": 40, "slm_choice": "qwen"}
        )
    assert response.status_code == 200
    res_data = response.json()
    print("Response for dark image:", res_data)
    assert res_data["status"] == "FAIL"
    assert res_data["error_code"] == "DARK_MATH_GATE"
    assert "dark" in res_data["instruction"].lower() or "lighting" in res_data["instruction"].lower()
    
    # --- TEST 3: Clear image check (should pass Math Gates, and proceed to ONNX) ---
    print("\n--- Running Test 3: Clear Image Gate (ONNX Routing) ---")
    with open(clear_path, "rb") as f:
        response = client.post(
            "/validate-frame",
            files={"image": ("clear.jpg", f, "image/jpeg")},
            data={"sharpness_threshold": 100, "brightness_threshold": 40, "slm_choice": "qwen"}
        )
    assert response.status_code == 200
    res_data = response.json()
    print("Response for clear image:", res_data)
    # The clear image should successfully pass step 1 math gates, and neural classification is checked.
    # Depending on whether the network classifies the synthetic text box as PASS or FAIL, it will report PASS/FAIL.
    # We assert that it didn't trigger Math Gates (i.e. error_code is not BLURRY_MATH_GATE and not DARK_MATH_GATE).
    assert res_data["error_code"] != "BLURRY_MATH_GATE"
    assert res_data["error_code"] != "DARK_MATH_GATE"
    
    # If the network fails it, ensure SLM translated FAIL_NEURAL_QUALITY
    if res_data["status"] == "FAIL":
        assert res_data["error_code"] == "FAIL_NEURAL_QUALITY"
        assert res_data["instruction"] is not None
        print("Model flagged clear image as FAIL_NEURAL_QUALITY. SLM translation:", res_data["instruction"])
    else:
        assert res_data["status"] == "PASS"
        print("Model flagged clear image as PASSED!")
        
    print("\nAll pipeline tests completed successfully!")

if __name__ == "__main__":
    test_pipeline()
