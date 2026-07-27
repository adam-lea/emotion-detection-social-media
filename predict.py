import re
import torch
import matplotlib.pyplot as plt
from transformers import AutoTokenizer
from train import EmotionClassifier, MODEL_NAME, MAX_LENGTH, THRESHOLD
from evaluate import EMOTIONS, NUM_EMOTIONS

SAVE_PATH = "best_distilroberta_model.pt"


def preprocess(text):
    text = text.lower()
    text = re.sub(r'http\S+|www\S+', '', text)    # remove URLs
    text = re.sub(r'@\w+', '', text)              # remove @mentions
    text = re.sub(r'#', '', text)                 # remove # but keep the word
    text = re.sub(r'\s+', ' ', text).strip()      # collapse extra whitespace
    return text


def predict(text, model, tokeniser, device):
    model.eval()
    cleaned = preprocess(text)

    # Tokenise the input text into IDs the model can process
    encoding = tokeniser(
        cleaned,
        max_length=MAX_LENGTH,
        padding='max_length',
        truncation=True,
        return_tensors='pt'
    )

    # Run the model without tracking gradients
    with torch.no_grad():
        input_ids = encoding['input_ids'].to(device)
        attention_mask = encoding['attention_mask'].to(device)
        logits = model(input_ids, attention_mask)
        # Convert raw scores to probabilities between 0 and 1
        probs = torch.sigmoid(logits).squeeze(0).cpu().numpy()

    # Return a dictionary mapping each emotion to its probability
    return {emotion: float(prob) for emotion, prob in zip(EMOTIONS, probs)}

def main():
    device = torch.device("cpu")
    # Load the tokeniser matching the pre-trained model
    tokeniser = AutoTokenizer.from_pretrained(MODEL_NAME)

    # Load the trained model weights from the saved checkpoint
    model = EmotionClassifier(MODEL_NAME, num_labels=NUM_EMOTIONS).to(device)
    model.load_state_dict(torch.load(SAVE_PATH, map_location=device))
    print("Model loaded. Type a post to detect its emotions (or 'quit' to exit).\n")

    # Interactive loop — keep predicting until the user quits
    while True:
        text = input("Post: ").strip()
        if text.lower() in ('quit', 'exit', 'q'):
            break
        if not text:
            continue

        # Get emotion probabilities for the input post
        scores = predict(text, model, tokeniser, device)

        # Filter to only emotions above the confidence threshold
        confident_scores = {e: s for e, s in scores.items() if s >= THRESHOLD}

        # Print the detected emotions to the terminal
        print("\nDetected emotions:")
        if confident_scores:
            for emotion, prob in sorted(confident_scores.items(), key=lambda x: -x[1]):
                print(f"  {emotion:<16} {prob:.2%}")
        else:
            # If nothing clears the threshold, show the single top prediction
            top = max(scores, key=scores.get)
            print(f"  {top:<16} {scores[top]:.2%}  (top prediction)")
        print()

        # Build the top 10 list for the chart (reversed so highest is at top)
        top10_emotions = list(reversed(sorted(scores.items(), key=lambda x: -x[1])[:10]))
        labels = [e for e, _ in top10_emotions]
        values = [v for _, v in top10_emotions]

        # Colour bars: green if above threshold, orange if moderate, grey otherwise
        colors = [
            '#2ecc71' if v >= THRESHOLD else '#e67e22' if v >= 0.2 else '#95a5a6'
            for v in values
        ]

        # Draw the horizontal bar chart
        fig, ax = plt.subplots(figsize=(9, 5))
        bars = ax.barh(labels, values, color=colors, edgecolor='white')

        # Add percentage labels at the end of each bar
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.005, bar.get_y() + bar.get_height() / 2,
                    f'{val:.1%}', va='center', fontsize=10)

        # Dashed line showing the detection threshold
        ax.axvline(x=THRESHOLD, color='gray', linestyle='--', alpha=0.5, label=f'Threshold ({THRESHOLD:.0%})')
        ax.set_xlim(0, 1.1)
        ax.set_xlabel('Confidence', fontsize=11)
        # Show the input text in the chart title (truncated if too long)
        ax.set_title(f'Emotion Prediction\n"{text[:60]}{"..." if len(text) > 60 else ""}"',
                     fontsize=11, fontweight='bold')
        ax.legend(fontsize=9)
        plt.tight_layout()
        plt.show()
        plt.close(fig)


if __name__ == "__main__":
    main()
