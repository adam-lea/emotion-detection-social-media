import re
from datasets import load_dataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from evaluate import evaluate, plot_emotion_f1, PLOTS_FOLDER, labels_to_multihot


def load_splits():
    print("Loading dataset from HuggingFace")
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    return ds["train"], ds["validation"], ds["test"]


def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)    # remove URLs
    text = re.sub(r'@\w+', '', text)              # remove @mentions
    text = re.sub(r'#', '', text)                 # remove # but keep the word
    text = re.sub(r'\s+', ' ', text).strip()      # collapse extra whitespace
    return text


def main():
    # Load the three dataset splits
    train, dev, test = load_splits()

    # Clean the raw text for each split
    strings_train = [preprocess(row['text']) for row in train]
    strings_val = [preprocess(row['text']) for row in dev]
    strings_test = [preprocess(row['text']) for row in test]

    # Convert emotion label indices to a binary matrix (one column per emotion)
    labels_train = labels_to_multihot([row['labels'] for row in train])
    labels_val = labels_to_multihot([row['labels'] for row in dev])
    labels_test = labels_to_multihot([row['labels'] for row in test])

    # Build the combined model:
    # TF-IDF converts each post into word importance scores,
    # then one LinearSVC is trained per emotion (One-vs-Rest strategy)
    combined_model = Pipeline([
        ('tfidf', TfidfVectorizer(
            ngram_range=(1, 2),   # use single words and two-word pairs
            max_features=50000,   # keep the 50k most useful features
            sublinear_tf=True     # apply log normalisation to term frequencies
        )),
        ('clf', OneVsRestClassifier(LinearSVC(max_iter=2000)))
    ])

    # Train the model on the training set
    print("Training baseline (TF-IDF + SVM)...")
    combined_model.fit(strings_train, labels_train)

    # Evaluate on the validation set
    print("\nVal Set")
    val_predicted = combined_model.predict(strings_val)
    evaluate(labels_val, val_predicted)

    # Evaluate on the test set and save the F1 chart
    print("\nTest Set")
    test_predicted = combined_model.predict(strings_test)
    _, _, per_emotion_f1 = evaluate(labels_test, test_predicted)

    # Plot and save the per-emotion F1 bar chart
    plot_emotion_f1(
        per_emotion_f1,
        title="Baseline: TF-IDF + SVM — Per-Emotion F1",
        save_path=f"{PLOTS_FOLDER}/baseline_f1.png"
    )


if __name__ == "__main__":
    main()
