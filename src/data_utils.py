import re
import csv
import requests
import pandas as pd
from sklearn.model_selection import train_test_split

import torch
from tqdm import tqdm

# 1. Скачайте датасет, положите его в папку data.
def load_data(url="https://code.s3.yandex.net/deep-learning/tweets.txt"):
    response = requests.get(url, verify=False)
    response.raise_for_status()
    data = response.text.splitlines()

    # Сохраняем сырой датасет
    pd.DataFrame({"tweet": data}).to_csv(".\\data\\raw_dataset.csv", index=False, quoting=csv.QUOTE_ALL)
    print("✅ Готово: загружен и сохранен raw_dataset.csv")

# 2. «Почистите» тексты в датасете, а затем токенизируйте их. Для удобства можете сохранить почищенный и токенизированный датасет.
def clean_data(data_file='.\\data\\raw_dataset.csv'):
    def clean_tweet(text):
        text = text.lower()                          # нижний регистр
        text = re.sub(r"http\S+|www\S+", "", text)   # ссылки
        text = re.sub(r"@\w+", "", text)             # упоминания
        text = re.sub(r"#", "", text)                # хэштеги (символ #)
        text = re.sub(r"[^a-z\s]", " ", text)        # всё, кроме латиницы и пробелов
        text = re.sub(r"\s+", " ", text).strip()     # пробелы
        return text

    with open(data_file, 'r', encoding='utf8') as f:
        data = f.readlines()

    df = pd.DataFrame({'cleaned': data})
    df['cleaned'] = df['cleaned'].apply(lambda x: clean_tweet(x))

    # Сохранение результата
    df.to_csv(".\\data\\dataset_processed.csv", index=False, quoting=csv.QUOTE_ALL)
    print("✅ Готово: сохранен dataset_processed.csv")

# 3. Разбейте датасет на трейн, валидацию и тест.
def split_data(data_file=".\\data\\dataset_processed.csv"):
    
    df = pd.read_csv(data_file)
    train_df, temp_df = train_test_split(df, test_size=0.2, random_state=42)
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=42)

    # Сохранение результата
    train_df.to_csv(".\\data\\train.csv", index=False, quoting=csv.QUOTE_ALL)
    val_df.to_csv(".\\data\\val.csv", index=False, quoting=csv.QUOTE_ALL)
    test_df.to_csv(".\\data\\test.csv", index=False, quoting=csv.QUOTE_ALL)

    print("✅ Готово: сохранены train.csv, val.csv, test.csv")

# 4. Создайте torch.Dataset и torch.DataLoader для обучения модели.
def data_to_tensor(data_file=".\\data\\train.csv", input_len=8, output_len=1, PAD_TOKEN='<PAD>'):

    # Собираем все предложения
    train_df = pd.read_csv(data_file)
    sentences = [str(s) for s in train_df["cleaned"] if isinstance(s, str)]

    # Создаём словарь
    word_set = set()
    for s in sentences:
        word_set.update(s.split())
    word_set.add(PAD_TOKEN)

    word2idx = {w: i for i, w in enumerate(sorted(word_set))}
    idx2word = {i: w for w, i in word2idx.items()}

    pad_idx = word2idx[PAD_TOKEN]

    X_pairs, Y_pairs, orig_sents = [], [], []
    # Генерация обучающих пар
    for sent in tqdm(sentences, desc="Создание пар"):
        tokens = sent.split()
        n = len(tokens)
        for i in range(n - 1):
            end_in = i + 1
            x = tokens[max(0, end_in - input_len):end_in]
            x = [PAD_TOKEN] * (input_len - len(x)) + x

            y = tokens[end_in:end_in + output_len]
            y += [PAD_TOKEN] * (output_len - len(y))

            X_pairs.append([word2idx[w] for w in x])
            Y_pairs.append([word2idx[w] for w in y])
            orig_sents.append(sent)

    # Преобразуем в тензоры
    X_tensor = torch.tensor(X_pairs, dtype=torch.long)
    Y_tensor = torch.tensor(Y_pairs, dtype=torch.long)

    print("X_tensor.shape:", X_tensor.shape)
    print("Y_tensor.shape:", Y_tensor.shape)
    return X_tensor, Y_tensor, word2idx, idx2word, pad_idx