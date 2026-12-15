import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import sys
import json
import numpy as np
from PIL import Image

def load_inference_model():
    import tensorflow as tf
    model_paths = [
        r"c:\Intership_Project\apple_disease_detection-main\model\apple_disease_model.keras",
        r"c:\Intership_Project\apple_disease_detection-main\model\apple_disease_model.h5",
        r"c:\Intership_Project\apple_disease_detection-main\apple_disease_model.h5"
    ]
    model = None
    chosen_path = None
    for p in model_paths:
        if os.path.exists(p) and os.path.getsize(p) > 1000000:
            try:
                model = tf.keras.models.load_model(p)
                chosen_path = p
                break
            except Exception as e:
                continue
    if model is None:
        raise RuntimeError("No valid trained model found in model/ or root directory.")
    
    class_names_path = r"c:\Intership_Project\apple_disease_detection-main\model\class_names.json"
    if os.path.exists(class_names_path):
        with open(class_names_path, "r") as f:
            class_names = json.load(f)
    else:
        class_names = ["apple_scab", "black_rot", "cedar_apple_rust", "healthy"]
        
    return model, chosen_path, class_names

def predict_image(img_path, threshold=0.65):
    if not os.path.exists(img_path):
        print(f"Error: File does not exist at {img_path}")
        return None

    model, chosen_path, class_names = load_inference_model()
    
    # Preprocess
    img = Image.open(img_path).convert("RGB")
    img_resized = img.resize((224, 224), Image.Resampling.BILINEAR)
    img_array = np.array(img_resized, dtype=np.float32)
    img_batch = np.expand_dims(img_array, axis=0)
    
    # Model inference
    preds = model.predict(img_batch, verbose=0)[0]
    pred_idx = int(np.argmax(preds))
    confidence = float(preds[pred_idx])
    predicted_class = class_names[pred_idx]
    
    # Human-readable labels
    display_names = {
        "apple_scab": "Apple Scab",
        "black_rot": "Black Rot",
        "cedar_apple_rust": "Cedar Apple Rust",
        "healthy": "Healthy Leaf"
    }
    
    # Top predictions sorted
    sorted_indices = np.argsort(preds)[::-1]
    top_preds = [
        f"{display_names.get(class_names[i], class_names[i])}: {preds[i]*100:.2f}%"
        for i in sorted_indices[:3]
    ]
    
    if confidence < threshold:
        decision = f"Low Confidence ({confidence*100:.2f}% < {threshold*100:.0f}%) - Please upload a clearer apple leaf image."
    else:
        decision = f"High Confidence Diagnosis: {display_names.get(predicted_class, predicted_class)}"

    result = {
        "Image": img_path,
        "Predicted class": display_names.get(predicted_class, predicted_class),
        "Raw class": predicted_class,
        "Confidence": f"{confidence*100:.2f}%",
        "Top predictions": ", ".join(top_preds),
        "Decision": decision,
        "Preprocessing": "224x224 RGB, MobileNetV2 preprocess_input [-1, 1]",
        "Model used": chosen_path
    }
    return result

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python test_model.py path/to/image.jpg [threshold]")
        sys.exit(1)
        
    image_arg = sys.argv[1]
    thresh_arg = float(sys.argv[2]) if len(sys.argv) > 2 else 0.65
    
    res = predict_image(image_arg, threshold=thresh_arg)
    if res:
        print("\n" + "="*50)
        print("APPLE LEAF DISEASE DETECTION - INFERENCE RESULT")
        print("="*50)
        for k, v in res.items():
            print(f"{k:<18}: {v}")
        print("="*50)
