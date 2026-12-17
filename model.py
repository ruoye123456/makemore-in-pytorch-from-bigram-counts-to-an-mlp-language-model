"""
makemore in PyTorch: From Bigram Counts to an MLP Language Model

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - load_names
import os
import tempfile
import urllib.request

def load_names():
    """Cached download of makemore's names.txt; returns the list of names."""
    url = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
    path = os.path.join(tempfile.gettempdir(), "makemore_names.txt")

    if not os.path.exists(path):
        urllib.request.urlretrieve(url, path)

    with open(path, encoding="utf-8") as f:
        return [line.strip().lower() for line in f if line.strip()]

# Step 2 - build_vocab
def build_vocab(words):
    """Return (stoi, itos): '.' -> 0, the sorted characters -> 1, 2, ..."""
    chars = sorted({ch for w in words for ch in w})
    stoi, itos = {}, {}
    for i, ch in enumerate(chars):
        stoi[ch] = i + 1
        itos[i + 1] = ch
    stoi['.'] = 0
    itos[0] = '.'
    return stoi, itos

# Step 3 - bigram_counts
import torch

def bigram_counts(words, stoi):
    """(V, V) int32 tensor of bigram counts, with '.' around every word."""
    V = len(stoi)
    N = torch.zeros((V, V),dtype=torch.int32)
    for w in words:
        t = '.' + w + '.'
        for ch1, ch2 in zip(t, t[1:]):
            i, j = stoi[ch1], stoi[ch2]
            N[i, j] += 1
    return N

# Step 4 - bigram_probs
def bigram_probs(N, smoothing=1):
    """Row-normalized float probabilities after adding `smoothing` to every count."""
    P = N.float() + smoothing
    P = P / P.sum(dim=1, keepdim=True)
    return P

# Step 5 - sample_bigram
import torch

def sample_bigram(P, itos, n, seed):
    """Sample n names, one generator seeded with `seed` for every draw."""
    g = torch.Generator().manual_seed(seed)
    res = []
    for _ in range(n):
        cur = 0
        name = ""
        while True:
            ## 需要加item()以防取出来是个张量
            nxt = torch.multinomial(P[cur], num_samples=1, replacement=True, generator=g).item()
            if nxt == 0 :
                break
            else:
                name += itos[nxt]
                cur = nxt
        res.append(name)
    return res

# Step 6 - bigram_nll
import torch

def bigram_nll(P, words, stoi):
    """Average negative log-likelihood per bigram, as a float."""
    xs, ys = [], []
    for w in words:
        t = '.' + w + '.'
        for ch1, ch2 in zip(t, t[1:]):
            xs.append(stoi[ch1])
            ys.append(stoi[ch2])
    return -P[xs, ys].log().mean().item()

# Step 7 - bigram_dataset
import torch

def bigram_dataset(words, stoi):
    """Return (xs, ys): input and next-token ids for every bigram, as long tensors."""
    xs, ys = [], []
    for w in words:
        t = '.' + w + '.'
        for ch1, ch2 in zip(t, t[1:]):
            xs.append(stoi[ch1])
            ys.append(stoi[ch2])
    return torch.tensor(xs,dtype=torch.int64), torch.tensor(ys,dtype=torch.int64)

# Step 8 - train_neural_bigram
import torch
import torch.nn.functional as F

def train_neural_bigram(xs, ys, vocab_size, steps, lr, reg, seed):
    """Full-batch gradient descent on one linear layer; returns (W, losses)."""
    xs = torch.as_tensor(xs, dtype=torch.long)
    ys = torch.as_tensor(ys, dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    W = torch.randn((vocab_size, vocab_size), generator=g, requires_grad=True)
    x_ = F.one_hot(xs, num_classes=vocab_size).float()
    losses = []
    for _ in range(steps):
        W.grad = None
        logits = x_ @ W
        loss = F.cross_entropy(logits, ys) + reg * (W**2).mean()
        loss.backward()
        ## 需要开启with torch.no_grad():,不能对需要求梯度的叶子结点原地操作
        with torch.no_grad():
            W -= lr * W.grad
            losses.append(loss.item())
    return W, losses

# Step 9 - build_context_dataset
import torch

def build_context_dataset(words, stoi, block_size):
    """Return (X, Y): '.'-padded rolling contexts of length block_size and the next-token ids."""
    xs = []
    ys = []
    for w in words:
        t = '.' + w + '.'
        context = [0] * block_size 
        for ch1, ch2 in zip(t, t[1:]):
            context.append(stoi[ch1])
            context = context[1:]
            xs.append(context.copy())
            ys.append(stoi[ch2])
    return torch.as_tensor(xs,dtype=torch.long),torch.as_tensor(ys,dtype=torch.long)

# Step 10 - split_words
import random

def split_words(words, seed):
    """Shuffle a copy with random.Random(seed); return the 80/10/10 (train, dev, test) split."""
    words = list(words)
    random.Random(seed).shuffle(words)
    n1 = int(0.8 * len(words))
    n2 = int(0.9 * len(words))
    return words[:n1], words[n1:n2], words[n2:]

# Step 11 - MLP
import torch

class MLP:
    def __init__(self, vocab_size, block_size, emb_dim, hidden, seed):
        """Draw C, W1, b1, W2, b2 (in that order) from one seeded generator; all require grad."""
        g = torch.Generator().manual_seed(seed)
        self.block_size = block_size
        self.C = torch.randn((vocab_size,emb_dim),generator=g,requires_grad=True)
        self.W1 = torch.randn((block_size*emb_dim,hidden),generator=g,requires_grad=True)
        self.b1 = torch.randn((hidden,),generator=g,requires_grad=True)
        self.W2 = torch.randn((hidden,vocab_size),generator=g,requires_grad=True)
        self.b2 = torch.randn((vocab_size,),generator=g,requires_grad=True)

    def parameters(self):
        """[C, W1, b1, W2, b2]"""
        return [self.C, self.W1, self.b1, self.W2, self.b2]

    def __call__(self, X):
        """(n, block_size) ids -> (n, vocab_size) logits."""
        x = torch.as_tensor(X, dtype=torch.long)
        n = x.shape[0]
        ## 应该是先查表后展平
        x = self.C[x]
        x = x.view(n, -1)
        x = torch.tanh(x @ self.W1 + self.b1)
        x = x @ self.W2 + self.b2
        return x

# Step 12 - evaluate_loss
import torch
import torch.nn.functional as F

def evaluate_loss(model, X, Y):
    """Mean cross-entropy of model(X) against Y, as a float, without gradients."""
    return float(F.cross_entropy(model(X), Y))

# Step 13 - train_mlp
import torch
import torch.nn.functional as F

def train_mlp(model, X, Y, steps, batch_size, lr, seed):
    """Minibatch gradient descent with lr, then lr / 10 for the second half; returns the losses."""
    g = torch.Generator().manual_seed(seed)
    params = model.parameters()
    losses = []

    for i in range(steps):
        ix = torch.randint(0, X.shape[0], (batch_size,), generator=g)

        logits = model(X[ix])
        loss = F.cross_entropy(logits, Y[ix])

        for p in params:
            p.grad = None
        loss.backward()

        step_lr = lr if i < steps // 2 else lr / 10
        with torch.no_grad():
            for p in params:
                p -= step_lr * p.grad
                
        losses.append(loss.item())

    return losses

# Step 14 - sample_mlp
import torch
import torch.nn.functional as F

def sample_mlp(model, itos, n, seed):
    """Sample n names from the MLP, starting each from an all-'.' context."""
    g = torch.Generator().manual_seed(seed)
    names = []
    for _ in range(n):
        context = [0] * model.block_size
        name = ""
        with torch.no_grad():
            while True:
                x = torch.tensor([context])
                logits = model(x)
                p = F.softmax(logits)
                ## 注意torch.multinomial返回的是张量
                idx = torch.multinomial(p, 1, generator=g).item()
                if idx == 0:
                    break
                else:
                    name += itos[idx]
                    context = context[1:] + [idx]
        names.append(name)
    return names

