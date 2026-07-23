# Cyberbullying Detection

A machine learning web application that classifies text into one of six cyberbullying categories using a TF-IDF + classical Machine Learning pipeline, built with **Streamlit**.

---

## 📌 Features

- Detects six cyberbullying categories
- TF-IDF text vectorization
- Classical Machine Learning classifier
- Interactive Streamlit interface with a probability chart

---

## 🧠 Classes

The model predicts one of the following categories:

- Age
- Ethnicity
- Gender
- Religion
- Other Cyberbullying
- Not Cyberbullying

---

## 🛠️ Tech Stack

- Python
- Streamlit
- Scikit-learn
- XGBoost
- NLTK
- Joblib

---

## 📂 Project Structure

```
Cyberbully/
│
├── app.py
├── requirements.txt
├── README.md
│
└── artifacts/
    ├── best_model_random_forest.joblib   (downloaded automatically on first run)
    ├── tfidf_vectorizer.joblib
    └── label_encoder.joblib
```

> **Note:** `best_model_random_forest.joblib` is ~368 MB, which exceeds GitHub's 100 MB per-file limit, so it isn't stored directly in this repository. Instead, it's hosted as a [GitHub Release](https://github.com/Ayeza-Irfan/Cyberbully/releases) asset and downloaded automatically into `artifacts/` the first time the app runs.

---

## ⚙️ Local Installation

Clone the repository

```bash
git clone https://github.com/Ayeza-Irfan/cyberbully-detection-app.git
cd cyberbully-detection-app
```

Install dependencies

```bash
pip install -r requirements.txt
```

Run the application

```bash
streamlit run app.py
```

On first launch, the application will automatically:

- Download the trained model from the project's GitHub Release (if not already present locally)
- Load the TF-IDF vectorizer
- Load the label encoder
- Launch the Streamlit interface at `http://localhost:8501`

Subsequent runs skip the download step since the model is cached in `artifacts/`.

---

## 📊 Model Pipeline

```
Input Text
      │
      ▼
Text Cleaning
      │
      ▼
TF-IDF Vectorizer
      │
      ▼
Machine Learning Classifier
      │
      ▼
Predicted Category
```

---

## 📄 Requirements

```
streamlit>=1.37
pandas>=2.0
scikit-learn>=1.4
xgboost>=2.0
joblib>=1.3
nltk>=3.8
requests>=2.31
```

---

## 📚 Dataset

Cyberbullying Classification Dataset

https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification

---

## 👩‍💻 Author

**Ayeza Irfan**

GitHub

https://github.com/Ayeza-Irfan

---

## 📜 License

This project is intended for educational purposes.

It is **not** designed to be used as a production content moderation system.

Predictions should not be used for automated moderation decisions without additional evaluation and human oversight.
