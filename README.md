# Lung Cancer Classification System

A desktop app that classifies lung CT scan images as **Normal**, **Benign**, or **Malignant**. It uses a Random Forest classifier and has a Tkinter GUI.

I built it as a Soft Computing course project.

![App screenshot](docs/app_screenshot.png)

> ⚠️ **Disclaimer:** This is an educational project. It is **not** a medical device and must not be used for real diagnosis.

## Features

- **Train** a Random Forest model on a folder of labeled CT scans, with live logs in the GUI. Training runs in the background, so the window stays responsive.
- **Evaluate** the model on a held-out test split. You get a classification report and a confusion matrix plot.
- **Predict** the class of any scan image. The app shows the result, its confidence and the probability for each class.
- **Saves the trained model** to `models/random_forest.joblib`, so you can make predictions on the next launch without training again.

## How It Works

1. Each image is read in grayscale and resized to **128 × 128**.
2. The pixels are flattened into a **16,384-value feature vector**.
3. The data is split **80/20** with stratification, so each class keeps its share in both sets.
4. A `RandomForestClassifier` is trained with 100 trees and `class_weight="balanced"`, because the dataset has far fewer benign cases than the other classes.

## Results

These results come from the stratified test split (220 images, `random_state=42`):

| Class     | Precision | Recall | F1-score | Support |
|-----------|-----------|--------|----------|---------|
| Normal    | 0.97      | 1.00   | 0.98     | 83      |
| Benign    | 1.00      | 0.88   | 0.93     | 24      |
| Malignant | 1.00      | 1.00   | 1.00     | 113     |
| **Accuracy** |        |        | **0.99** | 220     |

![Confusion matrix](docs/confusion_matrix.png)

> The dataset contains several slices from the same patient. A random image-level split can therefore put very similar images in both the training and the test set, which makes these scores optimistic.

## Dataset

The project uses the **IQ-OTH/NCCD Lung Cancer Dataset**: 1,097 CT scan images (416 normal, 120 benign, 561 malignant). You can download it from [Kaggle](https://www.kaggle.com/datasets/adityamahimkar/iqothnccd-lung-cancer-dataset) or [Mendeley Data](https://data.mendeley.com/datasets/bhmdr45bh2/1).

The dataset is not included in this repository. After downloading it, place the images like this:

```
lung_cancer_dataset/
├── bengin_cases/      # benign (folder name keeps the original dataset spelling)
├── malignant_cases/
└── normal/
```

The `test_cases/` folder has one sample image from each class for quick predictions.

## Installation

You need **Python 3.8+** with Tkinter. Tkinter comes with the python.org installer on Windows and macOS.

```bash
git clone https://github.com/AmrBedir/SoftComputing_Project_02.git
cd SoftComputing_Project_02
pip install -r requirements.txt
```

You can also run a setup script:

- **Windows:** `install_requirements.bat`
- **Debian/Ubuntu:** `bash install_requirements.sh` (this also installs `python3-tk`)

## Usage

```bash
python app.py
```

1. Click **Load & Train** to train on `lung_cancer_dataset/`.
2. Click **Evaluate Model** to see the classification report and confusion matrix.
3. Click **Predict Image** and pick a scan, for example one from `test_cases/`.

## Project Structure

```
├── app.py                    # GUI application + data loading / training logic
├── requirements.txt          # Python dependencies
├── install_requirements.bat  # Windows setup
├── install_requirements.sh   # Debian/Ubuntu setup
├── test_cases/               # Sample images for prediction
└── docs/                     # README assets
```

## Tech Stack

Python · scikit-learn · OpenCV · NumPy · Tkinter · Pillow · Matplotlib · Seaborn

## License

This project is under the [MIT License](LICENSE). The dataset has its own license, set by its authors.

## Author

**Amr Bedir** — [GitHub](https://github.com/AmrBedir)
