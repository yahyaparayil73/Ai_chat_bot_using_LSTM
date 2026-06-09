import json
import pickle
import numpy as np
import nltk
import os

from nltk.stem import WordNetLemmatizer

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# DOWNLOAD NLTK DATA


nltk.download('punkt')
nltk.download('punkt_tab')
nltk.download('wordnet')

lemmatizer = WordNetLemmatizer()

#loading the dataset

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

json_path = os.path.join(BASE_DIR, "casual_chatbot_intents.json")

with open(json_path, "r", encoding="utf-8") as file:
    intents = json.load(file)

# EXTRACT PATTERNS AND TAGS

patterns = []
tags = []
classes = []

for intent in intents["intents"]:

    tag = intent["tag"]

    if tag not in classes:
        classes.append(tag)

    for pattern in intent["patterns"]:

        patterns.append(pattern)
        tags.append(tag)

print(f"\nTotal Patterns : {len(patterns)}")
print(f"Total Intents  : {len(classes)}")

# TEXT PREPROCESSING

processed_patterns = []

for pattern in patterns:

    words = nltk.word_tokenize(pattern)

    words = [
        lemmatizer.lemmatize(word.lower())
        for word in words
    ]

    processed_patterns.append(" ".join(words))

# TOKENIZATION

VOCAB_SIZE = 5000
MAX_LENGTH = 20
EMBEDDING_DIM = 64

tokenizer = Tokenizer(
    num_words=VOCAB_SIZE,
    oov_token="<OOV>"
)

tokenizer.fit_on_texts(processed_patterns)

sequences = tokenizer.texts_to_sequences(
    processed_patterns
)

padded_sequences = pad_sequences(
    sequences,
    maxlen=MAX_LENGTH,
    padding="post",
    truncating="post"
)

# LABEL ENCODING

label_map = {}

for index, label in enumerate(classes):
    label_map[label] = index

encoded_labels = []

for tag in tags:
    encoded_labels.append(label_map[tag])

encoded_labels = np.array(encoded_labels)

categorical_labels = to_categorical(
    encoded_labels,
    num_classes=len(classes)
)

# SAVE TOKENIZER + CLASSES

pickle.dump(
    tokenizer,
    open(
        os.path.join(BASE_DIR, "words.pkl"),
        "wb"
    )
)

pickle.dump(
    classes,
    open(
        os.path.join(BASE_DIR, "classes.pkl"),
        "wb"
    )
)

# BUILD LSTM MODEL

model = Sequential()

model.add(
    Embedding(
        input_dim=VOCAB_SIZE,
        output_dim=64,
        input_length=MAX_LENGTH
    )
)

model.add(
    LSTM(64)
)

model.add(
    Dense(
        64,
        activation="relu"
    )
)

model.add(
    Dense(
        len(classes),
        activation="softmax"
    )
)

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

model.summary()

# TRAIN MODEL

print("\nTraining Started...\n")

history = model.fit(
    padded_sequences,
    categorical_labels,
    epochs=200,
    batch_size=5,
    verbose=1
)

# SAVE MODEL

model.save(
    os.path.join(
        BASE_DIR,
        "chatbot_model.h5"
    )
)

print("\nModel Saved Successfully!")
print("chatbot_model.h5")
print("words.pkl")
print("classes.pkl")