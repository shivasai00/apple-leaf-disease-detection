import os
import sys
sys.stdout.reconfigure(encoding='utf-8')
import requests

BASE_URL = "http://127.0.0.1:5000"

print("--- Test 1: Testing Homepage GET / ---")
resp = requests.get(f"{BASE_URL}/")
print(f"Homepage status code: {resp.status_code}")
assert resp.status_code == 200
assert "Crop Disease Detector" in resp.text or "Apple" in resp.text
print("Homepage test passed!\n")

test_cases = [
    ("Healthy Leaf (English)", r"c:\Intership_Project\apple_disease_detection-main\PAT\test\healthy\01b32971-5125-4982-98e2-22daa9ae864a___RS_HL 7977.JPG", "en"),
    ("Apple Scab (English)", r"c:\Intership_Project\apple_disease_detection-main\PAT\test\apple_scab\00075aa8-d81a-4184-8541-b692b78d398a___FREC_Scab 3335_270deg.JPG", "en"),
    ("Black Rot (Hindi)", r"c:\Intership_Project\apple_disease_detection-main\PAT\test\black_rot\0139bc6d-391c-4fd1-bcae-cc74dabfddd7___JR_FrgE.S 2734_270deg.JPG", "hi"),
    ("Cedar Apple Rust (Telugu)", r"c:\Intership_Project\apple_disease_detection-main\PAT\test\cedar_apple_rust\025b2b9a-0ec4-4132-96ac-7f2832d0db4a___FREC_C.Rust 3655_newGRR.JPG", "te")
]

for label, img_path, lang in test_cases:
    print(f"--- Testing POST /predict: {label} ---")
    with open(img_path, "rb") as f:
        files = {"file": (os.path.basename(img_path), f, "image/jpeg")}
        data = {"lang": lang}
        resp = requests.post(f"{BASE_URL}/predict", files=files, data=data)
    
    print(f"Status Code: {resp.status_code}")
    assert resp.status_code == 200
    assert "result-card" in resp.text
    print(f"{label} passed!\n")

print("--- Test 3: Testing Non-Leaf Image Validation ---")
noise_path = r"c:\Intership_Project\apple_disease_detection-main\static\uploads\test_noise.jpg"
with open(noise_path, "rb") as f:
    files = {"file": ("test_noise.jpg", f, "image/jpeg")}
    resp = requests.post(f"{BASE_URL}/predict", files=files, data={"lang": "en"})
print(f"Status Code: {resp.status_code}")
assert resp.status_code == 200
assert "Non-Leaf" in resp.text
print("Non-leaf rejection passed!\n")

print("--- Test 4: Testing Invalid File Format ---")
resp = requests.post(f"{BASE_URL}/predict", files={"file": ("test.txt", b"plain text", "text/plain")})
print(f"Invalid format status: {resp.status_code}")
assert resp.status_code == 400
print("Invalid format rejection passed!\n")

print("===========================================")
print("ALL FLASK WEB APPLICATION TESTS PASSED 100%!")
print("===========================================")
