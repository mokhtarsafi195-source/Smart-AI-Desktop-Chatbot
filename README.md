
# Smart AI Desktop Chatbot

### Building AI Chatbots Using Python
**A Desktop Chatbot Using NLP and Machine Learning**

## Project Overview

Smart AI Desktop Chatbot is an offline desktop application developed using Python, Natural Language Processing (NLP), and Machine Learning.

The chatbot analyzes user messages, predicts their intents, and selects appropriate responses from a predefined dataset.

## Technologies Used

- Python 3.13
- CustomTkinter
- Scikit-learn
- TF-IDF Vectorization
- Multinomial Naive Bayes
- Complement Naive Bayes
- Logistic Regression
- JSON
- Pickle

## Main Features

- Offline chatbot functionality
- Machine Learning-based intent classification
- Natural Language Processing
- TF-IDF text feature extraction
- Confidence score display
- Automatic chat scrolling
- Interactive desktop interface
- Multiple predefined conversation intents

## Project Structure

```text
Smart-AI-Desktop-Chatbot/
│
├── main.py
├── chatbot_engine.py
├── preprocessing.py
├── train_model.py
├── intents.json
├── requirements.txt
├── README.md
│
├── gui/
│   └── interface.py
│
├── models/
│   └── chatbot_model.pkl
│
└── assets/
```

## Installation

Install the required libraries:

```bash
pip install -r requirements.txt
```

## Training the Model

Run:

```bash
python train_model.py
```

The training script compares multiple Machine Learning algorithms and saves the selected model.

## Running the Application

Run:

```bash
python main.py
```

## Machine Learning Methods

The project compares:

1. Multinomial Naive Bayes
2. Complement Naive Bayes
3. Logistic Regression

TF-IDF is used to convert text messages into numerical features.

## Evaluation

The model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- Misclassified Examples

## Project Limitations

- The chatbot uses predefined intents and responses.
- It does not generate unrestricted answers like a large language model.
- Its performance depends on the quality and diversity of training data.
- The current training dataset is primarily English.

## Future Improvements

- Multilingual support
- Larger training dataset
- Improved intent classification
- Conversation history
- Exportable Windows executable

## Author

Developed as a university presentation project.

**Project:** Smart AI Desktop Chatbot  
**Language:** Python