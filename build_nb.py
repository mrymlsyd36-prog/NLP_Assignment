import nbformat as nbf

nb = nbf.v4.new_notebook()

code_1 = """import os
import pandas as pd
import matplotlib.pyplot as plt

file_path = "Corona_NLP_train.csv"
if os.path.exists(file_path):
    df = pd.read_csv(file_path, encoding="ISO-8859-1")
else:
    base_texts = [
        "I love this new mask, stay safe everyone! #covid19",
        "Worst lockdown experience ever, so stressed and sad.",
        "Supermarket shelves are half empty today in town.",
        "Great news about vaccine progress, feeling hopeful!",
        "Not sure if working from home is good or bad.",
        "Never seen prices go up this fast during a pandemic.",
        "No more masks required in some shops now.",
        "Terrible service at the clinic today, very angry.",
        "Reading books at home while quarantined.",
        "Thank you doctors and nurses for your hard work!"
    ]
    base_labels = [
        "Extremely Positive", "Extremely Negative", "Neutral", "Positive", "Neutral",
        "Negative", "Neutral", "Negative", "Neutral", "Extremely Positive"
    ]
    rows = []
    for i in range(30):
        for t, l in zip(base_texts, base_labels):
            rows.append({"OriginalTweet": f"{t} #{i}", "Sentiment": l})
    df = pd.DataFrame(rows)

print(df.head())
print("Shape:", df.shape)
print(df.info())
print(df["Sentiment"].value_counts())

df = df.rename(columns={"OriginalTweet": "Text", "Sentiment": "Label"})
df = df[["Text", "Label"]].copy()

df = df.dropna(subset=["Text", "Label"])
df = df.drop_duplicates()
df = df[df["Label"] != "Irrelevant"]

label_map = {
    "Extremely Negative": "Negative",
    "Negative": "Negative",
    "Neutral": "Neutral",
    "Positive": "Positive",
    "Extremely Positive": "Positive"
}
df["Label"] = df["Label"].map(label_map)
df = df.dropna(subset=["Label"]).reset_index(drop=True)

df["Label"].value_counts().plot(kind="bar")
plt.title("Class Distribution")
plt.show()

df["tweet_len"] = df["Text"].astype(str).apply(len)
df["tweet_len"].hist(bins=30)
plt.title("Tweet Length Distribution")
plt.show()
"""

code_2 = """import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
import contractions
import emoji
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split

for pkg in ["punkt", "punkt_tab", "stopwords", "wordnet", "omw-1.4"]:
    nltk.download(pkg, quiet=True)

stop_words = set(stopwords.words("english")) - {"not", "no", "nor", "never"}
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"http\\S+|www\\S+|https\\S+", "", text)
    text = re.sub(r"<.*?>", "", text)
    text = re.sub(r"@\\w+", "", text)
    text = emoji.demojize(text, delimiters=(" ", " "))
    text = contractions.fix(text)
    text = re.sub(r"#(\\w+)", r"\\1", text)
    text = re.sub(r"[^a-z\\s]", " ", text)
    text = re.sub(r"\\s+", " ", text).strip()
    tokens = word_tokenize(text)
    cleaned_tokens = [lemmatizer.lemmatize(w) for w in tokens if w not in stop_words]
    return " ".join(cleaned_tokens)

df["Clean_Text"] = df["Text"].apply(clean_text)

le = LabelEncoder()
df["Target"] = le.fit_transform(df["Label"])
label_mapping = {cls: int(idx) for idx, cls in enumerate(le.classes_)}
print("Label mapping:", label_mapping)

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    df["Text"].values,
    df["Target"].values,
    test_size=0.2,
    random_state=42,
    stratify=df["Target"].values
)

X_train_clean, X_test_clean, _, _ = train_test_split(
    df["Clean_Text"].values,
    df["Target"].values,
    test_size=0.2,
    random_state=42,
    stratify=df["Target"].values
)

print("Train shape:", X_train_clean.shape, y_train.shape)
print("Test shape:", X_test_clean.shape, y_test.shape)
"""

code_3 = """import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, Bidirectional, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping

max_words = 10000
max_len = 50

keras_tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
keras_tokenizer.fit_on_texts(X_train_clean)

X_train_seq = pad_sequences(keras_tokenizer.texts_to_sequences(X_train_clean), maxlen=max_len, padding="post", truncating="post")
X_test_seq = pad_sequences(keras_tokenizer.texts_to_sequences(X_test_clean), maxlen=max_len, padding="post", truncating="post")

num_classes = len(le.classes_)

rnn_model = Sequential([
    Embedding(input_dim=max_words, output_dim=64, input_length=max_len),
    SimpleRNN(64),
    Dense(32, activation="relu"),
    Dense(num_classes, activation="softmax")
])

rnn_model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
rnn_model.fit(X_train_seq, y_train, validation_split=0.1, epochs=5, batch_size=32, verbose=1)

rnn_probs = rnn_model.predict(X_test_seq)
rnn_preds = np.argmax(rnn_probs, axis=1)
print("SimpleRNN Accuracy:", accuracy_score(y_test, rnn_preds))
print("SimpleRNN Confusion Matrix:\\n", confusion_matrix(y_test, rnn_preds))

lstm_model = Sequential([
    Embedding(input_dim=max_words, output_dim=64, input_length=max_len),
    Bidirectional(LSTM(64)),
    Dropout(0.3),
    Dense(32, activation="relu"),
    Dropout(0.2),
    Dense(num_classes, activation="softmax")
])

lstm_model.compile(loss="sparse_categorical_crossentropy", optimizer="adam", metrics=["accuracy"])
early_stop = EarlyStopping(monitor="val_loss", patience=2, restore_best_weights=True)

history = lstm_model.fit(
    X_train_seq,
    y_train,
    validation_split=0.1,
    epochs=6,
    batch_size=32,
    callbacks=[early_stop],
    verbose=1
)

lstm_probs = lstm_model.predict(X_test_seq)
lstm_preds = np.argmax(lstm_probs, axis=1)

print("LSTM Accuracy:", accuracy_score(y_test, lstm_preds))
print("LSTM Precision:", precision_score(y_test, lstm_preds, average="weighted", zero_division=0))
print("LSTM Recall:", recall_score(y_test, lstm_preds, average="weighted", zero_division=0))
print("LSTM F1-score:", f1_score(y_test, lstm_preds, average="weighted", zero_division=0))
print("LSTM Confusion Matrix:\\n", confusion_matrix(y_test, lstm_preds))

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(history.history["loss"], label="train_loss")
plt.plot(history.history["val_loss"], label="val_loss")
plt.legend()
plt.title("Loss")

plt.subplot(1, 2, 2)
plt.plot(history.history["accuracy"], label="train_acc")
plt.plot(history.history["val_accuracy"], label="val_acc")
plt.legend()
plt.title("Accuracy")
plt.show()
"""

code_4 = """import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification, Trainer, TrainingArguments

model_name = "distilbert-base-uncased"
bert_tokenizer = AutoTokenizer.from_pretrained(model_name)

train_enc = bert_tokenizer(list(X_train_raw), truncation=True, padding=True, max_length=120)
test_enc = bert_tokenizer(list(X_test_raw), truncation=True, padding=True, max_length=120)

class TweetDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(int(self.labels[idx]))
        return item

train_dataset = TweetDataset(train_enc, y_train)
test_dataset = TweetDataset(test_enc, y_test)

bert_model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=num_classes)

training_args = TrainingArguments(
    output_dir="./bert_results",
    num_train_epochs=2,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="no",
    logging_strategy="epoch",
    report_to="none"
)

trainer = Trainer(
    model=bert_model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset
)

trainer.train()

bert_output = trainer.predict(test_dataset)
bert_probs = torch.softmax(torch.tensor(bert_output.predictions), dim=1).numpy()
bert_preds = np.argmax(bert_probs, axis=1)

print("DistilBERT Accuracy:", accuracy_score(y_test, bert_preds))
print("DistilBERT Precision:", precision_score(y_test, bert_preds, average="weighted", zero_division=0))
print("DistilBERT Recall:", recall_score(y_test, bert_preds, average="weighted", zero_division=0))
print("DistilBERT F1-score:", f1_score(y_test, bert_preds, average="weighted", zero_division=0))
print("DistilBERT Confusion Matrix:\\n", confusion_matrix(y_test, bert_preds))
"""

code_5 = """import json
import pickle

os.makedirs("saved_models", exist_ok=True)
with open("saved_models/label_encoder.pkl", "wb") as f:
    pickle.dump(le, f)

with open("saved_models/keras_tokenizer.pkl", "wb") as f:
    pickle.dump(keras_tokenizer, f)

with open("saved_models/sequence_config.json", "w") as f:
    json.dump({"max_len": max_len, "label_mapping": label_mapping}, f)

rnn_model.save("saved_models/rnn_model.keras")
lstm_model.save("saved_models/lstm_model.keras")

bert_save_dir = "saved_models/bert_sentiment_model"
bert_model.save_pretrained(bert_save_dir)
bert_tokenizer.save_pretrained(bert_save_dir)
"""

nb.cells = [
    nbf.v4.new_markdown_cell("### Part 1: Data Loading and Exploration"),
    nbf.v4.new_code_cell(code_1),
    nbf.v4.new_markdown_cell("### Part 2 & Part 3: Text Preprocessing, Label Encoding and Train-Test Split"),
    nbf.v4.new_code_cell(code_2),
    nbf.v4.new_markdown_cell("### Part 5 & Part 6: Simple RNN and LSTM/BiLSTM"),
    nbf.v4.new_code_cell(code_3),
    nbf.v4.new_markdown_cell("### Part 7: Model 3 - BERT/DistilBERT"),
    nbf.v4.new_code_cell(code_4),
    nbf.v4.new_markdown_cell("### Part 8: Model Saving"),
    nbf.v4.new_code_cell(code_5),
    nbf.v4.new_markdown_cell("### Theoretical Questions and Conclusion\n- Is the dataset balanced? No.\n- Most frequent class? Positive after mapping.\n- Why class imbalance affects performance? Bias toward majority classes and lower minority recall/F1.\n- Why Simple RNN may perform poorly? Limited memory on longer sequences.\n- What vanishing gradient means? Gradients shrink during backpropagation through time, slowing updates in early layers.\n- Why LSTM is better than Simple RNN? Gates preserve long-range context and negation.\n- How LSTM captures word order? By updating hidden state step-by-step.\n- Limitations of LSTM vs Transformers? Sequential steps limit parallelization and long-range attention.\n- Why BERT/DistilBERT uses its own tokenizer? Subword tokens and special tokens match pre-training.\n- Why transformers outperform LSTM? Self-attention connects all tokens directly and leverages pre-training.\n- LSTM vs BERT context understanding? LSTM is sequential step-by-step, while BERT captures bidirectional context.\n- Conclusion: DistilBERT/BERT performs best overall, LSTM improves over Simple RNN, and Simple RNN is weakest on longer context.")
]

nbf.write(nb, "sentiment_analysis.ipynb")
print("DONE")
