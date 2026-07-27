# Emotion Detection from Social Media Text

A comparison of a traditional **TF-IDF + Linear SVM** baseline and a fine-tuned **DistilRoBERTa** transformer for **multi-label emotion detection** using Google's **GoEmotions** dataset.

---

## Project Overview

Emotion detection is an important Natural Language Processing (NLP) task with applications in social media analysis, customer feedback, mental health monitoring, and conversational AI. Unlike traditional sentiment analysis, a single piece of text may express multiple emotions simultaneously.

This project investigates the effectiveness of modern transformer models by comparing them against a traditional machine learning baseline.

The project includes:

- TF-IDF + Linear SVM baseline
- Fine-tuned DistilRoBERTa transformer
- Multi-label classification of 28 emotions
- Per-emotion performance analysis
- Confusion matrix visualisation
- Interactive prediction tool for custom text

---

## Dataset

The models were trained and evaluated using the **Google GoEmotions** dataset, containing Reddit comments labelled with **28 emotion categories**.

Unlike single-label classification, each Reddit comment may contain **multiple emotions simultaneously**, making this a **multi-label classification** problem.

---

## Models Compared

| Model | Description |
|--------|-------------|
| TF-IDF + Linear SVM | Traditional NLP pipeline using TF-IDF features and One-vs-Rest Linear SVM classification |
| DistilRoBERTa | Fine-tuned transformer model using contextual language representations from Hugging Face |

---

## Features

- Text preprocessing
- Traditional machine learning baseline
- Transformer-based deep learning model
- Multi-label emotion classification
- Interactive prediction interface
- Per-emotion F1 evaluation
- Confusion matrix visualisation
- Training and validation performance plots

---

# Results

## Baseline (TF-IDF + Linear SVM)

### Per-Emotion F1 Scores

![Baseline F1](plots/baseline_f1.png)

The TF-IDF + Linear SVM baseline performs well on common emotions such as **gratitude**, **love**, and **amusement**, but struggles with less frequent emotions including **grief**, **embarrassment**, and **disappointment**.

---

## DistilRoBERTa

### Per-Emotion F1 Scores

![Transformer F1](plots/transformer_f1.png)

Fine-tuning DistilRoBERTa substantially improves performance across most emotion categories, particularly those requiring contextual understanding. The transformer consistently outperforms the traditional baseline on the majority of emotion classes.

---

## Confusion Matrix

![Confusion Matrix](plots/confusion_matrix.png)

> **Note:** GoEmotions is a **multi-label** dataset, meaning each post can express multiple emotions simultaneously. As a result, each emotion is evaluated independently as a binary classification task. The confusion matrix shown above illustrates model performance for the **"confusion"** emotion only and is intended as a representative example rather than a summary of overall model performance.
>
> Since the model predicts each emotion independently, the per-emotion F1 scores shown above provide a more comprehensive evaluation across all 28 emotion classes.

---

## Training Curves

![Training Curves](plots/training_curves.png)

Training and validation loss curves were monitored throughout fine-tuning alongside the validation Micro F1 score to evaluate convergence and generalisation performance.

---

## Repository Structure

```text
emotion-detection-social-media/
│
├── README.md
├── LICENSE
├── requirements.txt
│
├── baseline.py
├── train.py
├── evaluate.py
├── predict.py
│
├── best_distilroberta_model.pt
│
└── plots/
    ├── baseline_f1.png
    ├── transformer_f1.png
    ├── confusion_matrix.png
    └── training_curves.png
```

---

## Installation

Clone the repository:

```bash
git clone https://github.com/adam-lea/emotion-detection-social-media.git
```

Install the required dependencies:

```bash
pip install -r requirements.txt
```

---

## Running the Project

Train the transformer model:

```bash
python train.py
```

Run the baseline model:

```bash
python baseline.py
```

Launch the interactive prediction tool:

```bash
python predict.py
```

---

## Technologies

- Python
- PyTorch
- Hugging Face Transformers
- Scikit-learn
- NumPy
- Matplotlib

---

## Future Improvements

Potential future work includes:

- Hyperparameter optimisation
- Emotion-specific threshold tuning
- Larger transformer architectures
- ONNX model export for faster inference
- Web deployment using FastAPI or Streamlit

---

## Licence

This project is licensed under the MIT License.
