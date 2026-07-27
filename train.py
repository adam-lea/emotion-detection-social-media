import os
import random
import re
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel, set_seed
from datasets import load_dataset
from tqdm import tqdm
from evaluate import evaluate, plot_emotion_f1, PLOTS_FOLDER, labels_to_multihot, NUM_EMOTIONS
from sklearn.metrics import confusion_matrix

# ── Config ────────────────────────────────────────────────────────────────────
SEED = 42
MODEL_NAME = "distilroberta-base"               # smaller pre-trained model from HuggingFace
SAVE_PATH = "best_distilroberta_model.pt"       # file to save the best model weights

POSTS_SIZE = 16     # number of posts processed at once during training
MAX_LENGTH = 64     # maximum token length per post (longer posts get truncated)
EPOCHS = 0
LEARNING_RATE = 2e-5   # how fast the model updates its weights each step
THRESHOLD = 0.3    # minimum confidence to count an emotion as detected


# ── Data loading ──────────────────────────────────────────────────────────────
def load_splits():
    print("Loading dataset from HuggingFace")
    ds = load_dataset("google-research-datasets/go_emotions", "simplified")
    return ds["train"], ds["validation"], ds["test"]


def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+', '', text)
    text = re.sub(r'#', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text


# PyTorch Dataset, takes raw text and labels, clean it, tokenises it, returns tensors for training.
class EmotionDataset(Dataset):
    def __init__(self, hf_split, tokeniser):  # hf_split is dataset from HuggingFace
        self.texts = [preprocess(row['text']) for row in hf_split]
        self.labels = labels_to_multihot([row['labels'] for row in hf_split])  # Represents data as a binary vector
        self.tokeniser = tokeniser

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        # Tokenise the post — convert text to input IDs and attention mask
        encoding = self.tokeniser(
            self.texts[idx],
            max_length=MAX_LENGTH,
            padding='max_length',   # pad shorter posts to MAX_LENGTH
            truncation=True,        # cut longer posts to MAX_LENGTH
            return_tensors='pt'
        )
        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': torch.tensor(self.labels[idx], dtype=torch.float32)
        }


# Model using RoBERTa which is a pre-trained NLP model as the backbone,
# converts text into contextual embeddings, extracts a sentence-level representation using the CLS token.
class EmotionClassifier(nn.Module):
    def __init__(self, model_name, num_labels):
        super().__init__()
        self.roberta = AutoModel.from_pretrained(model_name)  # Loads a pre-trained transformer
        self.dropout = nn.Dropout(0.1)  # Prevents overfitting by randomly setting 10% of values to 0
        self.classifier = nn.Linear(self.roberta.config.hidden_size, num_labels)  # Takes 768 features and outputs emotion scores

    def forward(self, input_ids, attention_mask):
        outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # A summary of the whole sequence
        cls_output = self.dropout(cls_output)  # Adds regularisation
        return self.classifier(cls_output)


# Training loop - goes through every batch and improves model by adjusting weights
def train_epoch(model, loader, optimiser, loss_function, device):
    model.train()
    total_loss = 0

    for batch in tqdm(loader, desc="Training", leave=False):
        # Move batch data to the correct device (CPU or GPU)
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        optimiser.zero_grad()                        # Clear gradients
        logits = model(input_ids, attention_mask)    # Model prediction logits
        loss = loss_function(logits, labels)         # Calculate how wrong the predictions are
        loss.backward()                              # Compute gradients
        optimiser.step()                             # Update model weights

        total_loss += loss.item()

    return total_loss / len(loader)  # Return average loss across all batches


def evaluate_model(model, loader, loss_function, device):  # Evaluates trained model on dataset and return average loss, true loss, predicted labels
    model.eval()
    total_loss = 0
    all_preds, all_labels = [], []

    with torch.no_grad():
        for batch in tqdm(loader, desc="Evaluating", leave=False):  # Loops through each batch
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            labels = batch['labels'].to(device)

            logits = model(input_ids, attention_mask)  # Gets predictions
            loss = loss_function(logits, labels)  # Calculate loss
            total_loss += loss.item()

            # Convert logits to probabilities then apply threshold
            probs = torch.sigmoid(logits)
            preds = (probs >= THRESHOLD).int()

            all_preds.append(preds.cpu().numpy())
            all_labels.append(labels.cpu().numpy())

    all_preds = np.vstack(all_preds)  # Combine batches into one full array
    all_labels = np.vstack(all_labels).astype(int)

    return total_loss / len(loader), all_labels, all_preds


def plot_training_curves(train_losses, val_losses, val_f1_scores, save_path):
    epochs = range(1, len(train_losses) + 1)
    os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].plot(epochs, train_losses, marker='o', label='Training Loss')
    axes[0].plot(epochs, val_losses, marker='o', label='Validation Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Loss')
    axes[0].set_title('Loss Curves')
    axes[0].legend()

    axes[1].plot(epochs, val_f1_scores, marker='o', color='#2ecc71')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Validation Micro F1')
    axes[1].set_title('Validation F1 Curve')
    axes[1].set_ylim(0, 1)

    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Plot saved: {save_path}")
    plt.close(fig)


# Main
def main():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    set_seed(SEED)

    device = torch.device("cpu")

    # Load dataset splits from HuggingFace
    train_split, val_split, test_split = load_splits()

    # Load the tokeniser
    print(f"\nLoading tokeniser: {MODEL_NAME}")
    tokeniser = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Wrap each split in a PyTorch Dataset
    train_dataset = EmotionDataset(train_split, tokeniser)
    val_dataset = EmotionDataset(val_split, tokeniser)
    test_dataset = EmotionDataset(test_split, tokeniser)

    # DataLoaders feed batches of posts into the model during training/evaluation
    train_loader = DataLoader(train_dataset, batch_size=POSTS_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=POSTS_SIZE)
    test_loader = DataLoader(test_dataset, batch_size=POSTS_SIZE)

    print(f"Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")

    # Initialise the model, loss function, and optimiser
    model = EmotionClassifier(MODEL_NAME, num_labels=NUM_EMOTIONS).to(device)
    loss_function = nn.BCEWithLogitsLoss()  # Binary cross-entropy per emotion label
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    best_micro_f1 = 0.0
    train_losses = []
    val_losses = []
    val_f1_scores = []

    # Training loop — one iteration per epoch
    for epoch in range(1, EPOCHS + 1):
        print(f"\nEpoch {epoch}/{EPOCHS}")

        # Train for one epoch and evaluate on validation set
        training_loss = train_epoch(model, train_loader, optimiser, loss_function, device)
        validation_loss, y_dev_true, y_dev_pred = evaluate_model(model, val_loader, loss_function, device)

        print(f"Train loss: {training_loss:.4f} | Val loss: {validation_loss:.4f}")
        micro_f1, _, _ = evaluate(y_dev_true, y_dev_pred)
        train_losses.append(training_loss)
        val_losses.append(validation_loss)
        val_f1_scores.append(micro_f1)

        # Save the model if this is the best validation F1 seen so far
        if micro_f1 > best_micro_f1:
            best_micro_f1 = micro_f1
            torch.save(model.state_dict(), SAVE_PATH)
            print(f"New best model saved (Micro F1: {micro_f1:.4f})")

    plot_training_curves(
        train_losses,
        val_losses,
        val_f1_scores,
        save_path=f"{PLOTS_FOLDER}/training_curves.png"
    )

    # Final test evaluation, load the best saved checkpoint and evaluate on the test set
    print("\n\nFinal Test Evaluation (best checkpoint)")
    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    _, y_test_true, y_test_pred = evaluate_model(model, test_loader, loss_function, device)
    _, _, per_emotion_f1 = evaluate(y_test_true, y_test_pred)

    emotion_index = 6

    y_true_emotion = y_test_true[:, emotion_index]
    y_pred_emotion = y_test_pred[:, emotion_index]
    cm = confusion_matrix(y_true_emotion, y_pred_emotion)
    plt.imshow(cm, interpolation='nearest', cmap='Blues')
    plt.colorbar()
    plt.xticks([0, 1], ['Not Present', 'Present'])
    plt.yticks([0, 1], ['Not Present', 'Present'])
    plt.title('Confusion Matrix - Emotion: Confusion')
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.savefig(f"{PLOTS_FOLDER}/confusion_matrix.png", dpi=300, bbox_inches='tight')
    plt.show()

    # Emotion F1 bar chart
    plot_emotion_f1(
        per_emotion_f1,
        title="distilroberta-base — Per-Emotion F1",
        save_path=f"{PLOTS_FOLDER}/transformer_f1.png"
    )


if __name__ == "__main__":
    main()
