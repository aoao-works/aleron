# Written by `kata from-python` from solution.py: the statements before the model,
# which use Python values Kata does not have (strings, lists, dicts), run here once; Kata calls
# the functions below with the data files each value comes from.
import collections
import torch
import torch.nn as nn
import torch.nn.functional as F
SEQ_LEN = 16
PAD_ID = 0
UNK_ID = 1
def read_file(path):
    labels = []
    texts = []
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.rstrip('\r\n')
            if line == '':
                continue
            label, text = line.split('\t', 1)
            labels.append(int(label))
            texts.append(text)
    return (labels, texts)
def tokenize(text):
    text = text.lower()
    if text.endswith('!'):
        text = text[:-1]
    return text.split()
def build_vocab(token_lists):
    counts = collections.Counter()
    for tokens in token_lists:
        counts.update(tokens)
    vocab = {}
    next_id = 2
    for word in sorted(counts):
        if counts[word] >= 2:
            vocab[word] = next_id
            next_id += 1
    return vocab
def encode(tokens, vocab):
    ids = [vocab.get(word, UNK_ID) for word in tokens[:SEQ_LEN]]
    while len(ids) < SEQ_LEN:
        ids.append(PAD_ID)
    return ids
class ReviewModel(nn.Module):

    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, 32)
        self.linear = nn.Linear(32, 2)

    def forward(self, x):
        e = self.embedding(x)
        pooled = e.mean(dim=1)
        return self.linear(pooled)
def main():
    train_labels, train_texts = read_file('train.tsv')
    test_labels, test_texts = read_file('test.tsv')
    train_tokens = [tokenize(t) for t in train_texts]
    test_tokens = [tokenize(t) for t in test_texts]
    vocab = build_vocab(train_tokens)
    vocab_size = len(vocab) + 2
    train_x = torch.tensor([encode(t, vocab) for t in train_tokens], dtype=torch.long)
    train_y = torch.tensor(train_labels, dtype=torch.long)
    test_x = torch.tensor([encode(t, vocab) for t in test_tokens], dtype=torch.long)
    test_y = torch.tensor(test_labels, dtype=torch.long)
    torch.manual_seed(0)
    model = ReviewModel(vocab_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    n_train = train_x.shape[0]
    batch_size = 32
    for epoch in range(20):
        model.train()
        order = torch.randperm(n_train)
        for start in range(0, n_train, batch_size):
            idx = order[start:start + batch_size]
            optimizer.zero_grad()
            logits = model(train_x[idx])
            loss = F.cross_entropy(logits, train_y[idx])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        trained_logits = model(test_x)
    torch.save(model.state_dict(), 'model.pt')
    loaded = ReviewModel(vocab_size)
    loaded.load_state_dict(torch.load('model.pt'))
    loaded.eval()
    with torch.no_grad():
        loaded_logits = loaded(test_x)
    reload_diff = (trained_logits - loaded_logits).abs().max().item()
    print('reload_diff=' + str(reload_diff))
    predictions = loaded_logits.argmax(dim=1)
    accuracy = (predictions == test_y).float().mean().item()
    print('test_acc=' + str(accuracy))

_done = None


def _prep():
    global _done
    if _done is None:
        train_labels, train_texts = read_file('train.tsv')
        test_labels, test_texts = read_file('test.tsv')
        train_tokens = [tokenize(t) for t in train_texts]
        test_tokens = [tokenize(t) for t in test_texts]
        vocab = build_vocab(train_tokens)
        vocab_size = len(vocab) + 2
        train_x = torch.tensor([encode(t, vocab) for t in train_tokens], dtype=torch.long)
        train_y = torch.tensor(train_labels, dtype=torch.long)
        test_x = torch.tensor([encode(t, vocab) for t in test_tokens], dtype=torch.long)
        test_y = torch.tensor(test_labels, dtype=torch.long)
        _done = (train_x, train_y, test_x, test_y)
    return _done


def prep(f0):
    v = _prep()
    return (v[0], v[1])


def prep_2(f0):
    v = _prep()
    return (v[2], v[3])
