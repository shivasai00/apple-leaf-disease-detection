import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import time
import json
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models, applications, callbacks
from sklearn.utils import class_weight
from sklearn.metrics import classification_report, confusion_matrix
# pyrefly: ignore [missing-import]
import matplotlib.pyplot as plt
import seaborn as sns

tf.random.set_seed(42)
np.random.seed(42)

WORKSPACE = r"c:\EDP project\apple_disease_detection-main"
PAT_DIR = os.path.join(WORKSPACE, "PAT")
TRAIN_DIR = os.path.join(PAT_DIR, "train")
TEST_DIR = os.path.join(PAT_DIR, "test")
MODEL_DIR = os.path.join(WORKSPACE, "model")
REPORTS_DIR = os.path.join(WORKSPACE, "reports")

os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)

IMG_SIZE = (224, 224)
BATCH_SIZE = 32

print("=========================================================")
print("  STEP 1: LOADING DATASETS (PAT/train and PAT/test)      ")
print("=========================================================")
train_raw_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="training",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=True
)

val_raw_ds = tf.keras.utils.image_dataset_from_directory(
    TRAIN_DIR,
    validation_split=0.2,
    subset="validation",
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

test_raw_ds = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    seed=42,
    image_size=IMG_SIZE,
    batch_size=BATCH_SIZE,
    label_mode="categorical",
    shuffle=False
)

class_names = train_raw_ds.class_names
print(f"Verified Class Order ({len(class_names)} classes): {class_names}")

class_names_path = os.path.join(MODEL_DIR, "class_names.json")
with open(class_names_path, "w") as f:
    json.dump(class_names, f, indent=4)
print(f"Authoritative class mapping saved to: {class_names_path}")

# Class weights
y_train_list = []
for _, labels in train_raw_ds:
    y_train_list.extend(np.argmax(labels.numpy(), axis=1))
y_train_arr = np.array(y_train_list)
computed_weights = class_weight.compute_class_weight(
    class_weight="balanced",
    classes=np.unique(y_train_arr),
    y=y_train_arr
)
class_weights_dict = {i: float(w) for i, w in enumerate(computed_weights)}
print(f"Computed Class Weights: {class_weights_dict}")

print("\n=========================================================")
print("  STEP 2: PRE-EXTRACTING MOBILENETV2 FEATURES            ")
print("=========================================================")
mobilenet_base = applications.MobileNetV2(
    input_shape=(IMG_SIZE[0], IMG_SIZE[1], 3),
    include_top=False,
    weights="imagenet",
    pooling="avg"
)
mobilenet_base.trainable = False

def extract_features(dataset, desc="Dataset"):
    print(f"Extracting features for {desc}...")
    all_features = []
    all_labels = []
    t0 = time.time()
    for batch_images, batch_labels in dataset:
        preprocessed = applications.mobilenet_v2.preprocess_input(batch_images)
        feats = mobilenet_base(preprocessed, training=False)
        all_features.append(feats.numpy())
        all_labels.append(batch_labels.numpy())
    X = np.vstack(all_features)
    y = np.vstack(all_labels)
    print(f"Extracted {len(X)} samples in {time.time()-t0:.1f}s. Shape: {X.shape}")
    return X, y

X_train, y_train = extract_features(train_raw_ds, "Training Set")
X_val, y_val = extract_features(val_raw_ds, "Validation Set")

print("\n=========================================================")
print("  STEP 3: STAGE 1 - TRAINING CLASSIFICATION HEAD         ")
print("=========================================================")
# Head Architecture
head_input = layers.Input(shape=(1280,), name="feature_input")
x = layers.BatchNormalization()(head_input)
x = layers.Dropout(0.4)(x)
x = layers.Dense(256, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.3)(x)
x = layers.Dense(128, activation="relu", kernel_regularizer=tf.keras.regularizers.l2(1e-4))(x)
x = layers.BatchNormalization()(x)
x = layers.Dropout(0.2)(x)
head_output = layers.Dense(len(class_names), activation="softmax", name="predictions")(x)

head_model = models.Model(head_input, head_output, name="head_classifier")
head_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)
head_model.summary()

cb_early = callbacks.EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True, verbose=1)
cb_reduce_lr = callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1)

history_head = head_model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=20,
    batch_size=32,
    class_weight=class_weights_dict,
    callbacks=[cb_early, cb_reduce_lr]
)

print("\n=========================================================")
print("  STEP 4: ASSEMBLING END-TO-END MODEL                    ")
print("=========================================================")
full_inputs = layers.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="image_input")
prep = applications.mobilenet_v2.preprocess_input(full_inputs)
base_feats = mobilenet_base(prep, training=False)
final_preds = head_model(base_feats)

full_model = models.Model(full_inputs, final_preds, name="apple_disease_mobilenetv2_e2e")
full_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Quick validation check of end-to-end model
val_eval = full_model.evaluate(val_raw_ds, verbose=0)
print(f"End-to-End Initial Val Accuracy: {val_eval[1]*100:.2f}%, Val Loss: {val_eval[0]:.4f}")

print("\n=========================================================")
print("  STEP 5: STAGE 2 - FINE-TUNING TOP BACKBONE LAYERS      ")
print("=========================================================")
mobilenet_base.trainable = True
# Fine-tune only the last convolutional block (top 15 layers)
for layer in mobilenet_base.layers[:-15]:
    layer.trainable = False

full_model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# Prepare cached tf.data datasets for efficient end-to-end training
train_ds = train_raw_ds.prefetch(tf.data.AUTOTUNE)
val_ds = val_raw_ds.prefetch(tf.data.AUTOTUNE)

history_fine = full_model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=3,
    class_weight=class_weights_dict,
    callbacks=[cb_reduce_lr]
)

print("\n=========================================================")
print("  STEP 6: SAVING FINAL MODEL ARTIFACTS                   ")
print("=========================================================")
keras_save_path = os.path.join(MODEL_DIR, "apple_disease_model.keras")
h5_save_path = os.path.join(MODEL_DIR, "apple_disease_model.h5")
root_h5_path = os.path.join(WORKSPACE, "apple_disease_model.h5")

full_model.save(keras_save_path)
full_model.save(h5_save_path)
full_model.save(root_h5_path)
print(f"Successfully saved full real model to:")
print(f"  - {keras_save_path}")
print(f"  - {h5_save_path}")
print(f"  - {root_h5_path}")

print("\n=========================================================")
print("  STEP 7: GENERATING TRAINING HISTORY PLOTS              ")
print("=========================================================")
all_acc = history_head.history["accuracy"] + history_fine.history["accuracy"]
all_val_acc = history_head.history["val_accuracy"] + history_fine.history["val_accuracy"]
all_loss = history_head.history["loss"] + history_fine.history["loss"]
all_val_loss = history_head.history["val_loss"] + history_fine.history["val_loss"]

plt.figure(figsize=(14, 5))
plt.subplot(1, 2, 1)
plt.plot(all_acc, label="Train Accuracy", lw=2, marker="o")
plt.plot(all_val_acc, label="Validation Accuracy", lw=2, marker="s")
plt.axvline(x=len(history_head.history["accuracy"])-0.5, color="red", linestyle="--", label="Fine-Tuning Start")
plt.title("Model Accuracy Across Epochs", fontsize=13, fontweight="bold")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True, alpha=0.3)

plt.subplot(1, 2, 2)
plt.plot(all_loss, label="Train Loss", lw=2, marker="o")
plt.plot(all_val_loss, label="Validation Loss", lw=2, marker="s")
plt.axvline(x=len(history_head.history["loss"])-0.5, color="red", linestyle="--", label="Fine-Tuning Start")
plt.title("Model Loss Across Epochs", fontsize=13, fontweight="bold")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
history_plot_file = os.path.join(REPORTS_DIR, "training_history.png")
plt.savefig(history_plot_file, dpi=200)
plt.close()
print(f"Training history saved to {history_plot_file}")

print("\n=========================================================")
print("  STEP 8: COMPREHENSIVE TEST SET EVALUATION              ")
print("=========================================================")
y_test_true = []
for _, labels in test_raw_ds:
    y_test_true.extend(np.argmax(labels.numpy(), axis=1))
y_test_true = np.array(y_test_true)

test_preds_raw = full_model.predict(test_raw_ds)
y_test_pred = np.argmax(test_preds_raw, axis=1)
confidences = np.max(test_preds_raw, axis=1)

test_loss, test_accuracy = full_model.evaluate(test_raw_ds, verbose=0)
print(f"\nFinal Test Accuracy: {test_accuracy*100:.2f}% | Test Loss: {test_loss:.4f}")

# Confusion matrix
cm = confusion_matrix(y_test_true, y_test_pred)
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, cbar=False)
plt.title(f"Test Confusion Matrix (Accuracy: {test_accuracy*100:.2f}%)", fontsize=13, fontweight="bold")
plt.ylabel("Actual True Class")
plt.xlabel("Predicted Class")
plt.tight_layout()
cm_file = os.path.join(REPORTS_DIR, "confusion_matrix.png")
plt.savefig(cm_file, dpi=200)
plt.close()
print(f"Confusion matrix saved to {cm_file}")

# Classification Report
clf_dict = classification_report(y_test_true, y_test_pred, target_names=class_names, output_dict=True)
clf_text = classification_report(y_test_true, y_test_pred, target_names=class_names, digits=4)
print("\nClassification Report:\n" + clf_text)

# Detailed Healthy Leaf Analysis
healthy_idx = class_names.index("healthy")
total_actual_healthy = int(np.sum(y_test_true == healthy_idx))
correct_healthy = int(cm[healthy_idx, healthy_idx])
misclassified_as_disease = int(total_actual_healthy - correct_healthy)
healthy_false_disease_rate = (misclassified_as_disease / total_actual_healthy) * 100.0
healthy_precision = clf_dict["healthy"]["precision"] * 100.0
healthy_recall = clf_dict["healthy"]["recall"] * 100.0
healthy_f1 = clf_dict["healthy"]["f1-score"] * 100.0

print(f"\nHealthy Leaf Specific Metrics:")
print(f"  - Actual Healthy Samples: {total_actual_healthy}")
print(f"  - Correctly Predicted Healthy: {correct_healthy}")
print(f"  - Healthy Misclassified as Disease: {misclassified_as_disease}")
print(f"  - Healthy Precision: {healthy_precision:.2f}%")
print(f"  - Healthy Recall: {healthy_recall:.2f}%")
print(f"  - Healthy F1-Score: {healthy_f1:.2f}%")
print(f"  - Healthy-to-Disease False Prediction Rate: {healthy_false_disease_rate:.2f}%")

# Confidence Threshold Selection
correct_indices = (y_test_true == y_test_pred)
avg_conf_correct = float(np.mean(confidences[correct_indices])) * 100.0
avg_conf_incorrect = float(np.mean(confidences[~correct_indices])) * 100.0 if np.sum(~correct_indices) > 0 else 0.0

# 5th percentile of correct predictions gives a data-backed floor
candidate_threshold = float(np.percentile(confidences[correct_indices], 5))
selected_threshold = max(0.60, min(0.75, round(candidate_threshold, 2)))

print(f"\nConfidence Analysis:")
print(f"  - Average Confidence on Correct Predictions: {avg_conf_correct:.2f}%")
print(f"  - Average Confidence on Incorrect Predictions: {avg_conf_incorrect:.2f}%")
print(f"  - Selected Confidence Threshold: {selected_threshold*100:.0f}%")

# Save Metrics JSON
metrics_data = {
    "model_architecture": "MobileNetV2 Transfer Learning",
    "input_shape": [224, 224, 3],
    "class_names": class_names,
    "test_accuracy": round(float(test_accuracy), 4),
    "test_loss": round(float(test_loss), 4),
    "healthy_precision": round(float(healthy_precision), 2),
    "healthy_recall": round(float(healthy_recall), 2),
    "healthy_f1": round(float(healthy_f1), 2),
    "healthy_false_disease_rate": round(float(healthy_false_disease_rate), 2),
    "confidence_threshold": round(float(selected_threshold), 2),
    "per_class_metrics": {c: {k: round(v, 4) for k, v in clf_dict[c].items()} for c in class_names},
    "macro_f1": round(float(clf_dict["macro avg"]["f1-score"]), 4),
    "weighted_f1": round(float(clf_dict["weighted avg"]["f1-score"]), 4)
}
metrics_json_path = os.path.join(REPORTS_DIR, "metrics.json")
with open(metrics_json_path, "w", encoding="utf-8") as f:
    json.dump(metrics_data, f, indent=4)
print(f"Metrics JSON saved to {metrics_json_path}")

# Save Classification Report TXT
report_txt = f"""=====================================================
APPLE LEAF DISEASE DETECTION - TEST EVALUATION REPORT
=====================================================
Model Architecture: MobileNetV2 Transfer Learning
Input Dimensions: 224x224 RGB
Normalization: MobileNetV2 preprocess_input [-1, 1]
Classes ({len(class_names)}): {class_names}
Total Test Samples: {len(y_test_true)}
Test Loss: {test_loss:.4f}
Test Accuracy: {test_accuracy*100:.2f}%
Macro F1-Score: {clf_dict['macro avg']['f1-score']*100:.2f}%
Weighted F1-Score: {clf_dict['weighted avg']['f1-score']*100:.2f}%

CLASSIFICATION REPORT:
-----------------------------------------------------
{clf_text}

HEALTHY CLASS IN-DEPTH ANALYSIS:
-----------------------------------------------------
Actual Healthy Leaves: {total_actual_healthy}
Correctly Identified Healthy: {correct_healthy}
Misclassified as Diseased: {misclassified_as_disease}
Healthy Precision: {healthy_precision:.2f}%
Healthy Recall: {healthy_recall:.2f}%
Healthy F1-Score: {healthy_f1:.2f}%
Healthy-to-Disease False Prediction Rate: {healthy_false_disease_rate:.2f}%

CONFIDENCE THRESHOLD ANALYSIS:
-----------------------------------------------------
Average Confidence on Correct Predictions: {avg_conf_correct:.2f}%
Average Confidence on Incorrect Predictions: {avg_conf_incorrect:.2f}%
Selected Confidence Threshold: {selected_threshold*100:.0f}%
Threshold Selection Rationale:
  Predictions with confidence below {selected_threshold*100:.0f}% represent lower certainty
  (often caused by blur, non-apple foliage, or ambiguous leaf features). Images below
  this threshold are flagged as 'Low Confidence / Unknown' to avoid false disease diagnoses.
=====================================================
"""
report_txt_file = os.path.join(REPORTS_DIR, "classification_report.txt")
with open(report_txt_file, "w", encoding="utf-8") as f:
    f.write(report_txt)
print(f"Classification report text saved to {report_txt_file}")

print("\nAll Training and Evaluation tasks completed successfully!")
