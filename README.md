# Palmprint-Based Age and Gender Identification

## Overview

This research project explores the use of palmprint images for identifying a person's age group and gender using deep learning techniques.

The project investigates different image preprocessing approaches and develops deep learning models to classify palmprint images.

Two main model approaches are included:

- **SHM1:** Trained using normal preprocessed palmprint images.
- **SHM10:** Final model trained using forensic-style preprocessed palmprint images.

Both models perform age-group and gender classification.

## Project Objectives

- Explore palmprint-based biometric identification.
- Apply image preprocessing techniques to enhance palmprint features.
- Develop deep learning models for age-group and gender classification.
- Compare normal and forensic-style image preprocessing approaches.
- Evaluate model performance using testing notebooks.

## Project Structure

```text
Palmprint-Biometrics-Research/
│
├── models/
│   ├── shm1.keras
│   └── shm10.keras
│
├── notebooks/
│   ├── imageload.ipynb
│   ├── SHM1_Normal_Preprocessed_Training.ipynb
│   ├── shm1t1_Normal_Image_Testing.ipynb
│   ├── shm10_Forensic_Preprocessed_Training.ipynb
│   └── shm10t1_Forensic_Image_Testing.ipynb
│
├── preprocessing/
│   └── image_preprocessing.py
│
├── results/
│
├── screenshots/
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Models

### SHM1: Normal Preprocessed Model

- Uses normal preprocessed grayscale palmprint images.
- Performs age-group and gender classification.
- Trained model: `models/shm1.keras`
- Training notebook: `SHM1_Normal_Preprocessed_Training.ipynb`
- Testing notebook: `shm1t1_Normal_Image_Testing.ipynb`

### SHM10: Final Forensic Preprocessed Model

- Uses forensic-style preprocessed palmprint images.
- Performs age-group and gender classification.
- Trained model: `models/shm10.keras`
- Training notebook: `shm10_Forensic_Preprocessed_Training.ipynb`
- Testing notebook: `shm10t1_Forensic_Image_Testing.ipynb`

SHM2 to SHM9 represent earlier experimental versions and are not included in the main project release.

## Image Preprocessing

The preprocessing workflow includes:

- Grayscale conversion.
- Image resizing to 224 × 224 pixels.
- Pixel normalization.
- LAB colour-space enhancement.
- Histogram equalization.
- CLAHE contrast enhancement.
- Adaptive thresholding.
- Edge enhancement and texture processing.

The preprocessing notebook is available in `notebooks/imageload.ipynb`, with the Python implementation in `preprocessing/image_preprocessing.py`.

## Technologies Used

- Python
- TensorFlow / Keras
- OpenCV
- NumPy
- Pandas
- Scikit-learn
- Google Colab
- Jupyter Notebook

## Installation

Clone the repository:

```bash
git clone https://github.com/LahiruKekulandara/Palmprint-Biometrics-Research.git
cd Palmprint-Biometrics-Research
```

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Dataset

The original palmprint images, testing images, CSV metadata and preprocessed datasets are not included in this public repository because of biometric data privacy considerations.

Authorized researchers must obtain the necessary dataset access and permissions before reproducing the experiments.

## Research Note

This project was developed as an academic research project exploring deep learning approaches to palmprint-based age-group and gender identification.

The SHM10 model represents the final experimental model developed in this research.

## Author

**Lahiru Kekulandara**

BSc (Hons) in Computer Science

## License

See the `LICENSE` file for licensing information.
