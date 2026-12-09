
import json
import pickle
import random
import sys
from pathlib import Path

from preprocessing import clean_text


def get_base_dir():
    if getattr(sys, "frozen", False):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent


BASE_DIR = get_base_dir()

MODEL_FILE = BASE_DIR / "models" / "chatbot_model.pkl"
INTENTS_FILE = BASE_DIR / "intents.json"


class ChatbotEngine:

    def __init__(self, confidence_threshold=0.35):
        self.confidence_threshold = confidence_threshold

        self.model = None
        self.vectorizer = None
        self.intents = {}

        self.load_model()
        self.load_intents()

    def load_model(self):
        if not MODEL_FILE.exists():
            raise FileNotFoundError(
                f"Trained model not found: {MODEL_FILE}"
            )

        with open(MODEL_FILE, "rb") as file:
            saved_data = pickle.load(file)

        self.model = saved_data["model"]
        self.vectorizer = saved_data["vectorizer"]

    def load_intents(self):
        if not INTENTS_FILE.exists():
            raise FileNotFoundError(
                f"Intents file not found: {INTENTS_FILE}"
            )

        with open(INTENTS_FILE, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.intents = {
            intent["tag"]: intent
            for intent in data["intents"]
        }

    def predict_intent(self, message):
        cleaned_message = clean_text(message)

        if not cleaned_message:
            return None, 0.0

        features = self.vectorizer.transform(
            [cleaned_message]
        )

        probabilities = self.model.predict_proba(features)[0]

        best_index = probabilities.argmax()

        predicted_intent = self.model.classes_[best_index]
        confidence = float(probabilities[best_index])

        return predicted_intent, confidence

    def get_response(self, message):
        if not message.strip():
            return "Please enter a message."

        intent, confidence = self.predict_intent(message)

        if intent is None:
            return "I could not understand your message."

        if confidence < self.confidence_threshold:
            return (
                "I am not confident about my understanding. "
                "Could you please rephrase your question?"
            )

        if intent not in self.intents:
            return "Sorry, I could not find a suitable response."

        responses = self.intents[intent]["responses"]

        return random.choice(responses)

    def get_prediction_details(self, message):
        intent, confidence = self.predict_intent(message)

        return {
            "intent": intent,
            "confidence": round(confidence, 4)
        }


if __name__ == "__main__":
    chatbot = ChatbotEngine()

    print("Smart AI Chatbot Engine")
    print("Type 'exit' to stop.\n")

    while True:
        user_message = input("You: ")

        if user_message.lower().strip() == "exit":
            print("Assistant: Goodbye!")
            break

        response = chatbot.get_response(user_message)
        details = chatbot.get_prediction_details(user_message)

        print("Assistant:", response)
        print("Intent:", details["intent"])
        print("Confidence:", details["confidence"])
        print()