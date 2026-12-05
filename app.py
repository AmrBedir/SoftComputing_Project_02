"""
Lung Cancer Classification System
=================================

A Tkinter desktop app that classifies lung CT scan images into
Normal, Benign, or Malignant using a Random Forest classifier
trained on raw grayscale pixel features.

Usage:
    python app.py
"""

import os
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, Label, Button, Frame, Text

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from PIL import Image, ImageTk
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

# ====================== Configuration ======================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "lung_cancer_dataset")
MODEL_PATH = os.path.join(BASE_DIR, "models", "random_forest.joblib")
IMG_SIZE = 128
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")

CLASS_NAMES = ["Normal", "Benign", "Malignant"]
# Directory name -> label index (directory names follow the original dataset,
# including its "bengin" spelling).
CLASS_DIRS = {
    "normal": 0,
    "bengin_cases": 1,
    "malignant_cases": 2,
}
CLASS_COLORS = ["green", "#FF9800", "#D32F2F"]


# ====================== Image Helpers ======================
def read_image(path, flags=cv2.IMREAD_GRAYSCALE):
    """Read an image with OpenCV, supporting non-ASCII paths on Windows."""
    try:
        data = np.fromfile(path, dtype=np.uint8)
    except OSError:
        return None
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def preprocess(img_gray):
    """Resize a grayscale image and flatten it into a feature vector."""
    return cv2.resize(img_gray, (IMG_SIZE, IMG_SIZE)).flatten()


def load_dataset(data_dir, log=print):
    """Load every image under data_dir/<class_dir>/ into (X, y)."""
    images, labels = [], []
    log("Scanning directory structure...")

    for class_dir_name, class_label in CLASS_DIRS.items():
        class_dir = os.path.join(data_dir, class_dir_name)
        if not os.path.isdir(class_dir):
            log(f"Warning: Directory '{class_dir_name}' not found.")
            continue

        files = [f for f in os.listdir(class_dir) if f.lower().endswith(IMAGE_EXTENSIONS)]
        loaded = 0
        for img_file in files:
            img = read_image(os.path.join(class_dir, img_file))
            if img is None:
                continue  # skip unreadable / corrupt images
            images.append(preprocess(img))
            labels.append(class_label)
            loaded += 1
        log(f"Loaded {loaded} images from '{class_dir_name}'")

    if not images:
        raise ValueError(
            f"No valid images found in '{data_dir}'. "
            "See README.md for the expected folder structure."
        )

    return np.array(images), np.array(labels)


def train_model(X, y):
    """Split the data, train a Random Forest, and return (model, X_test, y_test)."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",  # dataset is imbalanced (few benign cases)
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    return model, X_train, X_test, y_test


# ====================== GUI Application Class ======================
class LungCancerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Lung Cancer Classification System")
        self.root.geometry("900x750")
        self.root.configure(bg="#e6e6e6")

        self.model = None
        self.X_test = None
        self.y_test = None

        self._build_ui()

        self.log("System initialized.")
        self.log(f"Dataset folder: {os.path.relpath(DATA_DIR, BASE_DIR)}")
        self._try_load_saved_model()

    # ---------------------- UI ----------------------
    def _build_ui(self):
        root = self.root

        # Title
        header_frame = Frame(root, bg="#333", height=60)
        header_frame.pack(fill=tk.X)
        Label(header_frame, text="Lung Cancer Detection System",
              font=("Segoe UI", 20, "bold"), bg="#333", fg="white").pack(pady=15)

        # Control buttons
        control_frame = Frame(root, bg="#e6e6e6", pady=15)
        control_frame.pack()
        btn_style = {"font": ("Segoe UI", 11, "bold"), "width": 22, "height": 2}

        self.btn_train = Button(control_frame, text="1. Load & Train",
                                command=self.start_training, bg="#2196F3", fg="white", **btn_style)
        self.btn_train.grid(row=0, column=0, padx=10)

        self.btn_eval = Button(control_frame, text="2. Evaluate Model",
                               command=self.evaluate_model_gui, bg="#FF9800", fg="white",
                               state=tk.DISABLED, **btn_style)
        self.btn_eval.grid(row=0, column=1, padx=10)

        self.btn_predict = Button(control_frame, text="3. Predict Image",
                                  command=self.predict_image_gui, bg="#4CAF50", fg="white",
                                  state=tk.DISABLED, **btn_style)
        self.btn_predict.grid(row=0, column=2, padx=10)

        # Content area: logs on the left, image/result on the right
        content_frame = Frame(root, bg="#e6e6e6")
        content_frame.pack(fill=tk.BOTH, expand=True, padx=20, pady=10)

        log_frame = Frame(content_frame, bg="white", bd=2, relief=tk.SUNKEN)
        log_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        Label(log_frame, text="System Logs", bg="#eee",
              font=("Segoe UI", 10, "bold")).pack(fill=tk.X)
        self.log_text = Text(log_frame, height=15, width=50, font=("Consolas", 10), state=tk.DISABLED)
        self.log_text.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)

        result_frame = Frame(content_frame, bg="white", bd=2, relief=tk.SUNKEN, width=350)
        result_frame.pack(side=tk.RIGHT, fill=tk.BOTH, padx=(10, 0))
        Label(result_frame, text="Scan Preview & Analysis", bg="#eee",
              font=("Segoe UI", 10, "bold")).pack(fill=tk.X)

        self.image_label = Label(result_frame, text="No Image Loaded", bg="#f0f0f0")
        self.image_label.pack(pady=10, expand=True)

        self.result_label = Label(result_frame, text="---", font=("Segoe UI", 16, "bold"),
                                  bg="white", fg="#333")
        self.result_label.pack(pady=(0, 5))

        self.confidence_label = Label(result_frame, text="Confidence: N/A", font=("Segoe UI", 11),
                                      bg="white", fg="#666")
        self.confidence_label.pack(pady=(0, 10))

        self.breakdown_label = Label(result_frame, text="", font=("Segoe UI", 10), bg="#f9f9f9",
                                     justify=tk.LEFT, relief=tk.GROOVE, padx=10, pady=5)
        self.breakdown_label.pack(pady=(0, 20), padx=20, fill=tk.X)

    def log(self, message):
        """Append a line to the log box. Safe to call from any thread."""
        if threading.current_thread() is not threading.main_thread():
            self.root.after(0, self.log, message)
            return
        self.log_text.config(state=tk.NORMAL)
        self.log_text.insert(tk.END, ">> " + message + "\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def _set_buttons(self, training=False):
        self.btn_train.config(state=tk.DISABLED if training else tk.NORMAL)
        trained_state = tk.NORMAL if (self.model is not None and not training) else tk.DISABLED
        self.btn_predict.config(state=trained_state)
        eval_state = trained_state if self.X_test is not None else tk.DISABLED
        self.btn_eval.config(state=eval_state)

    # ---------------------- Saved model ----------------------
    def _try_load_saved_model(self):
        if not os.path.exists(MODEL_PATH):
            self.log("No saved model found. Click 'Load & Train' to train one.")
            return
        try:
            self.model = joblib.load(MODEL_PATH)
            self.log("Loaded saved model. You can predict right away,")
            self.log("or retrain to enable evaluation.")
            self._set_buttons()
        except Exception as e:
            self.log(f"Could not load saved model: {e}")

    # ---------------------- 1. Training ----------------------
    def start_training(self):
        self._set_buttons(training=True)
        self.log("Starting data loading process...")
        threading.Thread(target=self._train_worker, daemon=True).start()

    def _train_worker(self):
        try:
            X, y = load_dataset(DATA_DIR, log=self.log)
            self.log(f"Total images: {X.shape[0]} | Features per image: {X.shape[1]}")
            self.log("Training Random Forest classifier (100 trees)...")
            model, X_train, X_test, y_test = train_model(X, y)
            self.log(f"Split: {len(X_train)} train | {len(X_test)} test")
            acc = accuracy_score(y_test, model.predict(X_test))

            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            joblib.dump(model, MODEL_PATH)
            self.root.after(0, self._on_training_done, model, X_test, y_test, acc)
        except Exception as e:
            self.root.after(0, self._on_training_failed, e)

    def _on_training_done(self, model, X_test, y_test, acc):
        self.model, self.X_test, self.y_test = model, X_test, y_test
        self.log(f"Training completed. Test accuracy: {acc * 100:.2f}%")
        self.log(f"Model saved to '{os.path.relpath(MODEL_PATH, BASE_DIR)}'")
        self._set_buttons()
        messagebox.showinfo("Success", f"Model trained successfully!\nTest accuracy: {acc * 100:.2f}%")

    def _on_training_failed(self, error):
        self.log(f"Error: {error}")
        self._set_buttons()
        messagebox.showerror("Error", f"Training failed: {error}")

    # ---------------------- 2. Evaluation ----------------------
    def evaluate_model_gui(self):
        if self.model is None or self.X_test is None:
            return

        self.log("--- Model Evaluation ---")
        y_pred = self.model.predict(self.X_test)
        report = classification_report(self.y_test, y_pred, target_names=CLASS_NAMES)
        for line in report.splitlines():
            self.log(line)

        cm = confusion_matrix(self.y_test, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES)
        plt.title("Confusion Matrix")
        plt.xlabel("Predicted Class")
        plt.ylabel("Actual Class")
        plt.tight_layout()
        plt.show()

    # ---------------------- 3. Prediction ----------------------
    def predict_image_gui(self):
        if self.model is None:
            messagebox.showwarning("Warning", "Please train the model first.")
            return

        file_path = filedialog.askopenfilename(
            title="Select Medical Scan",
            initialdir=os.path.join(BASE_DIR, "test_cases"),
            filetypes=[("Image Files", "*.png *.jpg *.jpeg *.bmp")],
        )
        if not file_path:
            return

        img_gray = read_image(file_path)
        if img_gray is None:
            self.log(f"Error: Unable to read '{os.path.basename(file_path)}'")
            return

        features = preprocess(img_gray).reshape(1, -1)
        probabilities = self.model.predict_proba(features)[0]
        prediction_idx = int(np.argmax(probabilities))
        result_text = CLASS_NAMES[prediction_idx]
        confidence = probabilities[prediction_idx] * 100

        self.log(f"Analyzing: {os.path.basename(file_path)}")
        self.log(f"Result: {result_text} ({confidence:.2f}%)")

        breakdown = "Analysis Breakdown:\n"
        for name, prob in zip(CLASS_NAMES, probabilities):
            self.log(f" - {name}: {prob * 100:.2f}%")
            breakdown += f"• {name}: {prob * 100:.1f}%\n"

        self.result_label.config(text=result_text, fg=CLASS_COLORS[prediction_idx])
        self.confidence_label.config(text=f"Confidence: {confidence:.2f}%")
        self.breakdown_label.config(text=breakdown.rstrip(), fg="#333")

        img_color = read_image(file_path, cv2.IMREAD_COLOR)
        img_pil = Image.fromarray(cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB))
        img_pil.thumbnail((250, 250))
        img_tk = ImageTk.PhotoImage(img_pil)
        self.image_label.config(image=img_tk, text="", bg="white")
        self.image_label.image = img_tk  # keep a reference


# ====================== Main Execution ======================
if __name__ == "__main__":
    root = tk.Tk()
    app = LungCancerApp(root)
    root.mainloop()
