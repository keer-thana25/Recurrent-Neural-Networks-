# SMS Spam Detection using Simple RNN (Many-to-One)

import os
import re
import pickle
import pandas as pd
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense, Dropout
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping

# ---------------- CONFIGURATION ---------------- #

MODEL = "spam_model.keras"
TOKENIZER = "tokenizer.pkl"

MAX_WORDS = 10000
MAX_LEN = 100

# ---------------- CLEAN TEXT ---------------- #

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()

# ---------------- TRAIN MODEL ---------------- #

def train_model():

    print("Training model...")

    df = pd.read_csv("spam.csv", encoding="latin-1")

    df = df[["v1", "v2"]]
    df.columns = ["label", "text"]

    # Convert labels
    df["label"] = df["label"].map({"ham": 0, "spam": 1})

    # Clean text
    df["text"] = df["text"].apply(clean_text)

    # Tokenizer
    tokenizer = Tokenizer(
        num_words=MAX_WORDS,
        oov_token="<OOV>"
    )

    tokenizer.fit_on_texts(df["text"])

    sequences = tokenizer.texts_to_sequences(df["text"])

    X = pad_sequences(
        sequences,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    y = df["label"].values

    print("Dataset Shape:", X.shape)

    # Save tokenizer
    with open(TOKENIZER, "wb") as f:
        pickle.dump(tokenizer, f)

    # Split dataset
    x_train, x_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    # Build Model
    model = Sequential()

    model.add(
        Embedding(
            input_dim=MAX_WORDS,
            output_dim=128,
            input_length=MAX_LEN
        )
    )

    model.add(SimpleRNN(256))

    model.add(Dropout(0.3))

    model.add(Dense(64, activation="relu"))

    model.add(Dropout(0.2))

    model.add(Dense(1, activation="sigmoid"))

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    model.summary()

    # Early stopping
    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    # Train
    model.fit(
        x_train,
        y_train,
        epochs=20,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
        verbose=1
    )

    # Save model
    model.save(MODEL)

    # Evaluate
    loss, accuracy = model.evaluate(x_test, y_test, verbose=0)

    print("\nTest Accuracy:", round(accuracy * 100, 2), "%")

    predictions = (model.predict(x_test) > 0.5).astype(int)

    print(classification_report(y_test, predictions))

# ---------------- PREDICT ---------------- #

def predict_sms(message):

    model = load_model(MODEL)

    with open(TOKENIZER, "rb") as f:
        tokenizer = pickle.load(f)

    message = clean_text(message)

    sequence = tokenizer.texts_to_sequences([message])

    sequence = pad_sequences(
        sequence,
        maxlen=MAX_LEN,
        padding="post",
        truncating="post"
    )

    probability = model.predict(sequence, verbose=0)[0][0]

    if probability >= 0.5:
        return "Spam", probability
    else:
        return "Ham", 1 - probability

# ---------------- TRAIN ---------------- #

if not os.path.exists(MODEL):
    train_model()

# ---------------- STREAMLIT ---------------- #

st.title("SMS Spam Detection using Simple RNN")

st.write("Many-to-One RNN Example")

message = st.text_area("Enter SMS Message")

if st.button("Predict"):

    if message.strip() == "":
        st.warning("Please enter a message.")
    else:

        prediction, confidence = predict_sms(message)

        if prediction == "Spam":
            st.error(" Spam Message")
        else:
            st.success(" Ham Message")

        st.write(f"Prediction : **{prediction}**")
        st.write(f"Confidence : **{confidence*100:.2f}%**")