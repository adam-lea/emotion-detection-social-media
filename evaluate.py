import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

# Full list of 28 emotion labels used by GoEmotions
EMOTIONS = [
    'admiration', 'amusement', 'anger', 'annoyance', 'approval',
    'caring', 'confusion', 'curiosity', 'desire', 'disappointment',
    'disapproval', 'disgust', 'embarrassment', 'excitement', 'fear',
    'gratitude', 'grief', 'joy', 'love', 'nervousness',
    'optimism', 'pride', 'realization', 'relief', 'remorse',
    'sadness', 'surprise', 'neutral'
]

NUM_EMOTIONS = len(EMOTIONS)  # 28

PLOTS_FOLDER = "plots"  # Folder where all charts are saved


def evaluate(y_true, y_pred):
    # Micro F1 — overall score weighted by emotion frequency
    micro_f1 = f1_score(y_true, y_pred, average='micro', zero_division=0)
    # Macro F1 — average F1 across all emotions equally
    macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)

    # Print the results table
    print("Evaluation Results: ")
    print(f"{'Emotion':<16} {'F1':>8}")

    # Calculate and print F1 for each individual emotion
    per_emotion_f1 = f1_score(y_true, y_pred, average=None, zero_division=0)
    for emotion, score in zip(EMOTIONS, per_emotion_f1):
        print(f"{emotion:<16} {score:>8.4f}")

    print(f"{'Micro F1':<16} {micro_f1:>8.4f}")
    print(f"{'Macro F1':<16} {macro_f1:>8.4f}")

    return micro_f1, macro_f1, per_emotion_f1


def plot_emotion_f1(per_emotion_f1, title="Emotion F1 Scores", save_path=None):
    # Sort lowest to highest so the best emotion appears at the top
    sorted_pairs = sorted(zip(EMOTIONS, per_emotion_f1), key=lambda x: x[1])
    emotions_sorted = [p[0] for p in sorted_pairs]
    scores_sorted = [p[1] for p in sorted_pairs]

    # Colour each bar based on how good the F1 score is
    colors = [
        '#2ecc71' if s >= 0.5 else '#e67e22' if s >= 0.3 else '#e74c3c'
        for s in scores_sorted
    ]

    fig, ax = plt.subplots(figsize=(10, 9))
    bars = ax.barh(emotions_sorted, scores_sorted, color=colors, edgecolor='white')

    # Add the F1 value as a label at the end of each bar
    for bar, score in zip(bars, scores_sorted):
        ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                f'{score:.3f}', va='center', fontsize=9)

    ax.set_xlabel('F1 Score', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold', pad=15)
    ax.set_xlim(0, 1.15)
    # Dashed line at 0.5 to show the good/moderate boundary
    ax.axvline(x=0.5, color='gray', linestyle='--', alpha=0.4, label='0.5')

    # Add colour legend explaining the green/orange/red coding
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor='#2ecc71', label='F1 ≥ 0.50 (good)'),
        Patch(facecolor='#e67e22', label='F1 ≥ 0.30 (moderate)'),
        Patch(facecolor='#e74c3c', label='F1 < 0.30 (poor)'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=9)

    plt.tight_layout()
    _save_and_show(fig, save_path)


def _save_and_show(fig, save_path):
    if save_path:
        # Create the plots folder if it doesn't exist yet
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        fig.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved: {save_path}")
    plt.show()
    plt.close(fig)


def labels_to_multihot(label_lists, num_labels=NUM_EMOTIONS):  # Converts label lists into binary multi-hot vectors
    out = np.zeros((len(label_lists), num_labels), dtype=np.float32)  # Output matrix
    for i, labels in enumerate(label_lists):
        for l in labels:
            out[i, l] = 1.0  # mark this emotion as present
    return out
