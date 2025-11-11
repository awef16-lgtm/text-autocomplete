import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm

def model_create(device, 
                 vocab_size, 
                 pad_idx, 
                 embedding_dim = 128, 
                 hidden_dim = 256, 
                 output_len = 1):

    #Модель
    class TextPredictor(nn.Module):
        def __init__(self, vocab_size, embedding_dim, hidden_dim, output_len, pad_idx):
            super(TextPredictor, self).__init__()
            self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_idx)
            self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
            self.fc = nn.Linear(hidden_dim, output_len * vocab_size)
            self.output_len = output_len
            self.vocab_size = vocab_size

        def forward(self, x):
            emb = self.embedding(x)  # [batch, 7, emb]
            out, (h, c) = self.lstm(emb)
            last_hidden = out[:, -1, :]  # [batch, hidden_dim]
            logits = self.fc(last_hidden)  # [batch, output_len*vocab]
            logits = logits.view(-1, self.output_len, self.vocab_size)
            return logits
        
        def predict(self, input_seq, max_len=4, temperature=0.1):
            """
            Предсказывает следующие токены на основе входной последовательности.
            :param input_seq: входная последовательность токенов (Tensor)
            :param max_len: максимальное количество токенов для предсказания
            :param temperature: параметр температуры для выборки (влияет на случайность предсказаний)
            :return: список предсказанных токенов
            """
            self.eval()  # Переключаем модель в режим предсказания
            device = next(self.parameters()).device  # Определяем устройство (CPU/GPU)
            input_seq = input_seq.to(device)
            predicted_tokens = []

            # Инициализация скрытого состояния и состояния ячейки
            h, c = None, None

            for _ in range(max_len):
                with torch.no_grad():
                    emb = self.embedding(input_seq)
                    out, (h, c) = self.lstm(emb, (h, c))
                    last_hidden = out[:, -1, :]
                    logits = self.fc(last_hidden)
                    logits = logits.view(-1, self.output_len, self.vocab_size)[:, -1, :]  # Берём последний токен

                    # Применяем температуру к логам и выбираем токен
                    probs = F.softmax(logits / temperature, dim=-1)
                    predicted_token = torch.multinomial(probs, 1).item()
                    predicted_tokens.append(predicted_token)

                    # Обновляем входную последовательность
                    input_seq = torch.cat((input_seq[1:], torch.tensor([[predicted_token]], device=device)), dim=0)

            return predicted_tokens

    #Инициализация
    model = TextPredictor(vocab_size, embedding_dim, hidden_dim, output_len, pad_idx).to(device)
    return model

# Цикл обучения
def model_train(model, device, dataloader, num_epochs, pad_idx):
    criterion = nn.CrossEntropyLoss(ignore_index=pad_idx)
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0
        total_rouge = 0.0

        progress_bar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Эпоха {epoch+1}/{num_epochs}")
        for batch_idx, (X_batch, Y_batch) in progress_bar:
            #print('batch_idx', batch_idx, len(X_batch))
            X_batch = X_batch.to(device)
            Y_batch = Y_batch.to(device)

            optimizer.zero_grad()
            outputs = model(X_batch)  # [batch, 3, vocab_size]

            loss = criterion(outputs.view(-1, model.vocab_size), Y_batch.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            avg_loss = total_loss / (batch_idx + 1)

            #total_rouge += rouge.compute(predictions=outputs, references=Y_batch)# Вычисляем метрику
            
            progress_bar.set_postfix({"loss": f"{avg_loss:.4f}"}) # прогресс-бар обновляем

        #print(f"Epoch {epoch+1}/{num_epochs} | Средний loss: {avg_loss:.4f} | Средний rouge: {total_rouge/len(Y_batch):.4f}")

    print("Обучение завершено!")

def model_eval(model, word2idx, idx2word, text, input_len=7, pad_token="<PAD>", device='cpu'):
    """
    Предсказывает продолжение текста с помощью обученной модели.
    
    Параметры:
    - model: обученная PyTorch модель
    - word2idx: словарь {слово: индекс}
    - idx2word: словарь {индекс: слово}
    - text: строка для продолжения
    - input_len: количество слов на входе
    - output_len: количество слов на выходе
    - pad_token: токен паддинга / OOV
    - device: 'cpu' или 'cuda'
    """
    
    model.eval()
    
    # --- 1. Токенизация и паддинг ---
    tokens = text.split()
    tokens = tokens[-input_len:]  # берём последние input_len слов
    tokens = [pad_token] * (input_len - len(tokens)) + tokens  # паддинг слева
    
    # --- 2. Преобразуем в индексы ---
    x_seq = [word2idx.get(tok, word2idx[pad_token]) for tok in tokens]
    x_tensor = torch.tensor([x_seq], dtype=torch.long).to(device)  # [1, input_len]
    
    # --- 3. Предсказание ---
    with torch.no_grad():
        logits = model(x_tensor)  # [1, output_len, vocab_size]
        pred_indices = logits.argmax(dim=-1).squeeze(0)  # [output_len]
    
    # --- 4. Декодируем индексы обратно в слова ---
    pred_words = [idx2word.get(idx.item(), pad_token) for idx in pred_indices]
    
    return pred_words