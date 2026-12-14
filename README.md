# Diabetic Retinopathy Grading (APTOS 2019)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square) ![TensorFlow](https://img.shields.io/badge/TensorFlow-FF6F00?style=flat-square) ![Keras](https://img.shields.io/badge/Keras-D00000?style=flat-square)

> اكتشاف اعتلال شبكية العين السكري وتصنيف شدته إلى 5 درجات باستخدام التعلم بالنقل (EfficientNetB0).

Classifies retinal fundus images into the **5 severity grades** of diabetic retinopathy (0 = none … 4 = proliferative) using **transfer learning with EfficientNetB0**.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Hamza123dwai/diabetic-retinopathy-detection/blob/main/notebooks/aptos2019_efficientnetb0.ipynb)

## Method

- Stratified train / val / test split from the APTOS 2019 CSV.
- **Class weights** against strong class imbalance (most images are grade 0).
- Augmentation: rotation, shifts, zoom, flips.
- Two phases: train the classification head on a frozen backbone, then fine-tune. Uses EarlyStopping, ReduceLROnPlateau and ModelCheckpoint.

## Results

Test accuracy **0.67** (weighted F1 0.61, 353 images). The model separates *no DR* well (F1 0.90) and is reasonable on *moderate* cases (F1 0.63). The rare severe grades (3–4) remain the main challenge.

| Planned improvement | Why |
|---|---|
| Ben Graham preprocessing (circle crop + Gaussian blur subtraction) | Standard for fundus images |
| Regression head with optimised thresholds, evaluated with **Quadratic Weighted Kappa** | Matches the ordinal nature of the grades |
| Higher resolution, EfficientNetB3+ | Lesions are small |

## Repository structure

```text
notebooks/aptos2019_efficientnetb0.ipynb
```

## Data

[APTOS 2019 Blindness Detection (Kaggle)](https://www.kaggle.com/competitions/aptos2019-blindness-detection). Put your own `kaggle.json` in Colab and never commit it.

## How to run

The notebooks were developed on **Google Colab** (GPU runtime recommended).

1. Open a notebook with the Colab badge above, or clone the repo:
   ```bash
   git clone https://github.com/Hamza123dwai/diabetic-retinopathy-detection.git
   cd diabetic-retinopathy-detection
   pip install -r requirements.txt
   ```
2. In Colab choose **Runtime → Change runtime type → GPU**.
3. Update the Google Drive paths at the top of each notebook (`/content/drive/MyDrive/...`) to where you keep the data.
4. Run the cells from top to bottom.

> Datasets and trained weights are not stored in this repository because of their size. Each notebook downloads or loads them as described in the **Data** section.
