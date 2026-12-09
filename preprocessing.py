
import re
import string


def clean_text(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokenize(text):
    cleaned_text = clean_text(text)
    return cleaned_text.split()


if __name__ == "__main__":
    sample = "Hello! How are you? Welcome to Smart AI Chatbot."
    
    print("Original:", sample)
    print("Cleaned:", clean_text(sample))
    print("Tokens:", tokenize(sample))