import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix


def plot_severity_distribution(df, save_path):
    counts = df["severity"].value_counts().sort_index()
    plt.figure(figsize=(9, 5))
    counts.plot(kind="bar", color="#4c78a8")
    plt.title("Severity distribution in cleaned Eclipse JDT dataset")
    plt.xlabel("Severity")
    plt.ylabel("Count")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(save_path, dpi=200)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, labels, save_path, title):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.set_title(title)
    ax.set_xlabel("Predicted severity")
    ax.set_ylabel("Actual severity")
    ax.set_xticks(np.arange(len(labels)))
    ax.set_yticks(np.arange(len(labels)))
    ax.set_xticklabels(labels, rotation=45)
    ax.set_yticklabels(labels)
    fig.colorbar(im, ax=ax)
    for row in range(cm.shape[0]):
        for col in range(cm.shape[1]):
            ax.text(col, row, cm[row, col], ha="center", va="center", color="black")
    fig.tight_layout()
    fig.savefig(save_path, dpi=200)
    plt.close(fig)
