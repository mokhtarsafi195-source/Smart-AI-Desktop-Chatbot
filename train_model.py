
import json
import pickle
from pathlib import Path

from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer

from sklearn.naive_bayes import (
    MultinomialNB,
    ComplementNB
)

from sklearn.linear_model import LogisticRegression

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "intents.json"
MODEL_DIR = BASE_DIR / "models"
MODEL_FILE = MODEL_DIR / "chatbot_model.pkl"


def load_data():

    with open(DATA_FILE, "r", encoding="utf-8") as file:
        data = json.load(file)

    texts = []
    labels = []

    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            texts.append(pattern)
            labels.append(intent["tag"])

    if not texts:
        raise ValueError("Training data is empty.")

    return texts, labels


def create_pipeline():

    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True)),
        ("classifier", MultinomialNB())
    ])


def find_best_model(X_train, y_train):

    pipeline = create_pipeline()

    parameter_grid = [

        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__sublinear_tf": [True],
            "classifier": [MultinomialNB()],
            "classifier__alpha": [0.1, 0.5, 1.0]
        },

        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__sublinear_tf": [True],
            "classifier": [ComplementNB()],
            "classifier__alpha": [0.1, 0.5, 1.0]
        },

        {
            "tfidf__ngram_range": [(1, 1), (1, 2)],
            "tfidf__sublinear_tf": [True],
            "classifier": [LogisticRegression(max_iter=1000)],
            "classifier__C": [0.5, 1.0, 2.0],
            "classifier__class_weight": [None, "balanced"]
        }
    ]

    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=parameter_grid,
        scoring="accuracy",
        cv=cross_validation,
        n_jobs=1,
        verbose=1
    )

    print("\nComparing Machine Learning algorithms...")
    print("Please wait...\n")

    search.fit(X_train, y_train)

    print("\nBest algorithm and settings:")
    print(search.best_params_)

    print(
        f"\nBest cross-validation accuracy: "
        f"{search.best_score_:.2%}"
    )

    return search.best_estimator_


def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n" + "=" * 55)
    print("FINAL MODEL EVALUATION")
    print("=" * 55)

    print(f"\nTest Accuracy: {accuracy:.2%}")

    print("\nClassification Report:")

    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    labels = sorted(set(y_test))

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    print("\nConfusion Matrix")
    print("Rows = Actual | Columns = Predicted")
    print("\nLabels:")
    print(labels)
    print(matrix)

    print("\nMisclassified Examples")
    print("-" * 55)

    errors = 0

    for text, actual, predicted in zip(
        X_test,
        y_test,
        predictions
    ):

        if actual != predicted:

            errors += 1

            print(f"Text: {text}")
            print(f"Actual: {actual}")
            print(f"Predicted: {predicted}")
            print("-" * 40)

    print(f"\nIncorrect predictions: {errors}")
    print(f"Correct predictions: {len(y_test) - errors}")
    print(f"Total test samples: {len(y_test)}")

    return accuracy


def train_chatbot():

    print("=" * 55)
    print("SMART AI CHATBOT - MODEL TRAINING")
    print("=" * 55)

    texts, labels = load_data()

    print(f"\nTraining examples: {len(texts)}")
    print(f"Number of intents: {len(set(labels))}")

    X_train, X_test, y_train, y_test = train_test_split(
        texts,
        labels,
        test_size=0.25,
        random_state=42,
        stratify=labels
    )

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # Find the best algorithm using training data only.
    best_pipeline = find_best_model(X_train, y_train)

    # Evaluate on unseen test data.
    evaluate_model(best_pipeline, X_test, y_test)

    # Train the selected configuration on all available data.
    print("\nTraining final model using all data...")

    final_pipeline = clone(best_pipeline)
    final_pipeline.fit(texts, labels)

    # Save components for chatbot_engine.py compatibility.
    chatbot_data = {
        "model": final_pipeline.named_steps["classifier"],
        "vectorizer": final_pipeline.named_steps["tfidf"],
        "classes": list(
            final_pipeline.named_steps["classifier"].classes_
        )
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with open(MODEL_FILE, "wb") as file:
        pickle.dump(chatbot_data, file)

    print("\n" + "=" * 55)
    print("TRAINING COMPLETED SUCCESSFULLY!")
    print("=" * 55)

    print(f"Saved model: {MODEL_FILE}")


if __name__ == "__main__":
    train_chatbot()