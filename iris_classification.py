"""Iris Flower Species Classification using Logistic Regression.

A beginner-friendly end-to-end machine learning workflow that:
1. Loads and summarizes the Iris dataset.
2. Visualizes feature distributions (saved to feature_distributions.png).
3. Splits the dataset into 80% training and 20% testing sets.
4. Trains a Logistic Regression classifier.
5. Evaluates predictions and saves a confusion matrix heatmap (confusion_matrix.png).
6. Displays a sample prediction and summarizes model performance.
"""

from pathlib import Path

import matplotlib

# Use a non-interactive backend so plots save cleanly when run from a terminal.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def load_and_summarize_data() -> tuple[pd.DataFrame, list[str], list[str]]:
    """Load the Iris dataset into a DataFrame and print a summary."""
    print("=" * 60)
    print("STEP 1: LOAD AND SUMMARIZE THE IRIS DATASET")
    print("=" * 60)

    iris = load_iris(as_frame=True)
    df = iris.frame.copy()
    feature_names = list(iris.feature_names)
    species_names = list(iris.target_names)

    # Map numeric target codes (0, 1, 2) to human-readable species names.
    df["species"] = df["target"].map(dict(enumerate(species_names)))

    print(f"Dataset shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Column names:  {list(df.columns)}\n")

    print("Class counts:")
    print(df["species"].value_counts().to_string())
    print()

    print("Basic feature statistics:")
    print(df[feature_names].describe().round(2).to_string())
    print()

    return df, feature_names, species_names


def save_feature_distributions(
    df: pd.DataFrame, feature_names: list[str], output_path: Path
) -> None:
    """Create and save a pair plot showing feature distributions by species."""
    print("=" * 60)
    print("STEP 2: INSPECT FEATURE DISTRIBUTIONS")
    print("=" * 60)

    sns.set_theme(style="whitegrid")
    pair_grid = sns.pairplot(
        df[feature_names + ["species"]],
        hue="species",
        palette="Set2",
        diag_kind="hist",
        plot_kws={"alpha": 0.85, "s": 45},
    )
    pair_grid.figure.suptitle(
        "Iris Feature Distributions by Species", y=1.02, fontsize=14, fontweight="bold"
    )
    pair_grid.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(pair_grid.figure)

    print(f"Saved feature distribution pair plot to: {output_path.name}\n")


def split_dataset(
    df: pd.DataFrame, feature_names: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split features and labels into 80% training and 20% testing sets."""
    print("=" * 60)
    print("STEP 3: SPLIT DATA INTO TRAINING (80%) AND TESTING (20%) SETS")
    print("=" * 60)

    X = df[feature_names]
    y = df["target"]

    # Stratify keeps the 3 Iris species balanced across train and test splits.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print(f"Training set size: {len(X_train)} samples ({len(X_train) / len(df):.0%})")
    print(f"Testing set size:  {len(X_test)} samples ({len(X_test) / len(df):.0%})\n")

    return X_train, X_test, y_train, y_test


def train_classifier(X_train: pd.DataFrame, y_train: pd.Series) -> LogisticRegression:
    """Train a Logistic Regression classifier on the training data."""
    print("=" * 60)
    print("STEP 4: TRAIN LOGISTIC REGRESSION CLASSIFIER")
    print("=" * 60)

    model = LogisticRegression(max_iter=200, random_state=42)
    model.fit(X_train, y_train)

    print("Logistic Regression model trained successfully.\n")
    return model


def evaluate_model(
    model: LogisticRegression,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    species_names: list[str],
    output_path: Path,
) -> tuple[pd.Series, float]:
    """Evaluate the classifier on the test set and save a confusion matrix heatmap."""
    print("=" * 60)
    print("STEP 5: EVALUATE MODEL PREDICTIONS")
    print("=" * 60)

    y_pred = pd.Series(model.predict(X_test), index=y_test.index)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Overall Test Accuracy: {accuracy:.4f} ({accuracy:.2%})\n")

    print("Classification Report:")
    print(classification_report(y_test, y_pred, target_names=species_names))

    cm = confusion_matrix(y_test, y_pred)
    cm_df = pd.DataFrame(cm, index=species_names, columns=species_names)
    print("Confusion Matrix (rows = actual, columns = predicted):")
    print(cm_df.to_string())
    print()

    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm_df,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=True,
        square=True,
        ax=ax,
    )
    ax.set_title("Iris Classification Confusion Matrix", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Species", fontsize=11)
    ax.set_ylabel("Actual Species", fontsize=11)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved confusion matrix heatmap to: {output_path.name}\n")
    return y_pred, accuracy


def print_sample_and_conclusion(
    model: LogisticRegression,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    y_pred: pd.Series,
    species_names: list[str],
    accuracy: float,
) -> None:
    """Print one test flower prediction and a short performance conclusion."""
    print("=" * 60)
    print("STEP 6: SAMPLE PREDICTION & CONCLUSION")
    print("=" * 60)

    sample_features = X_test.iloc[[0]]
    actual_label = species_names[int(y_test.iloc[0])]
    predicted_label = species_names[int(y_pred.iloc[0])]
    probabilities = model.predict_proba(sample_features)[0]

    print("Sample Test Flower Measurements:")
    for feature, value in sample_features.iloc[0].items():
        print(f"  - {feature}: {value:.2f} cm")

    print(f"Actual Species:    {actual_label}")
    print(f"Predicted Species: {predicted_label}")
    print("Class Probabilities:")
    for name, prob in zip(species_names, probabilities):
        print(f"  - {name:<10s}: {prob:.2%}")
    print()

    correct_count = int((y_test == y_pred).sum())
    total_count = len(y_test)
    print("Conclusion:")
    print(
        f"The Logistic Regression model achieved {accuracy:.2%} accuracy "
        f"({correct_count}/{total_count} test flowers classified correctly). "
        "Because Iris species show strong separation—especially in petal length "
        "and petal width—a simple linear classifier generalizes very well on this dataset."
    )


def main() -> None:
    """Run the complete Iris classification workflow."""
    output_dir = Path(__file__).resolve().parent

    df, feature_names, species_names = load_and_summarize_data()
    save_feature_distributions(df, feature_names, output_dir / "feature_distributions.png")
    X_train, X_test, y_train, y_test = split_dataset(df, feature_names)
    model = train_classifier(X_train, y_train)
    y_pred, accuracy = evaluate_model(
        model, X_test, y_test, species_names, output_dir / "confusion_matrix.png"
    )
    print_sample_and_conclusion(
        model, X_test, y_test, y_pred, species_names, accuracy
    )


if __name__ == "__main__":
    main()
