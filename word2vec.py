import numpy as np
import re
from collections import Counter
import matplotlib.pyplot as plt

def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -10, 10)))

with open("dataset.txt", "r", encoding="utf-8") as file:
    raw_text = file.read().lower()

clean_text = re.sub(r'[^a-z\.]', ' ', raw_text)

raw_sentences = clean_text.split('.')

corpus = []
for sentence in raw_sentences:
    words_in_sentence = [w for w in sentence.split() if w]
    if len(words_in_sentence) >= 3:
        corpus.append(" ".join(words_in_sentence))

all_words = " ".join(corpus).split()
vocab = list(set(all_words))

word2id = {w: i for i, w in enumerate(vocab)}
id2word = {i: w for i, w in enumerate(vocab)}
vocab_size = len(vocab)

counts = Counter(all_words)
freqs = np.array([counts[vocab[i]] for i in range(vocab_size)])
unigram_dist = (freqs ** 0.75) / np.sum(freqs ** 0.75)
drop_probs = {word2id[w]: max(0.0, 1 - np.sqrt(1e-5 / (freqs[i] / len(all_words)))) for i, w in enumerate(vocab)}

embed_dim = 50
window_size = 3
num_neg_samples = 3
initial_lr = 0.05
epochs = 10

W_in = np.random.uniform(-0.1, 0.1, (vocab_size, embed_dim))
W_out = np.random.uniform(-0.1, 0.1, (vocab_size, embed_dim))

for epoch in range(epochs):
    lr = initial_lr * (1.0 - (epoch / epochs))
    if lr < 0.0001: lr = 0.0001 
    
    for sentence in corpus:
        tokens = [word2id[w] for w in sentence.split()]
        tokens = [w for w in tokens if np.random.rand() > drop_probs[w]]
        if len(tokens) < 2: continue
        
        for i, target_id in enumerate(tokens):
            dynamic_window = np.random.randint(1, window_size + 1)
            
            start = max(0, i - dynamic_window)
            end = min(len(tokens), i + dynamic_window + 1)
            context_ids = tokens[start:i] + tokens[i+1:end]
            
            h = W_in[target_id]

            grad_in_accum = np.zeros(embed_dim)
            
            for context_id in context_ids:
                neg_ids = np.random.choice(vocab_size, size=num_neg_samples, p=unigram_dist)
                all_ids = np.concatenate(([context_id], neg_ids))
                
                W_c = W_out[all_ids]
                p = sigmoid(np.dot(W_c, h))
                
                targets = np.zeros(1 + num_neg_samples)
                targets[0] = 1.0
                errors = p - targets

                grad_in_accum += np.dot(W_c.T, errors)
                
                update_W_out = lr * np.outer(errors, h)
                
                for idx, c_id in enumerate(all_ids):
                    W_out[c_id] -= update_W_out[idx]
            W_in[target_id] -= lr * grad_in_accum

def pca_numpy(X, n_components=2):
    X_centered = X - np.mean(X, axis=0)

    U, S, Vt = np.linalg.svd(X_centered, full_matrices=False)

    X_pca = np.dot(U[:, :n_components], np.diag(S[:n_components]))
    return X_pca

viz_words = min(vocab_size, 100)
top_word_indices = np.argsort(freqs)[::-1][:viz_words]
top_vectors = W_in[top_word_indices]
embed_2d = pca_numpy(top_vectors, n_components=2)

plt.figure(figsize=(14, 10))
plt.scatter(embed_2d[:, 0], embed_2d[:, 1], color='steelblue', edgecolors='k', s=40, alpha=0.7)

for i, idx in enumerate(top_word_indices):
    word = id2word[idx]
    plt.annotate(word, 
                 (embed_2d[i, 0], embed_2d[i, 1]), 
                 xytext=(5, 2), 
                 textcoords='offset points', 
                 ha='right', 
                 va='bottom', 
                 fontsize=9,
                 alpha=0.8)

plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

def get_similar_words(word, k=3):
    if word not in word2id:
        return []
    
    target_vec = W_in[word2id[word]]
    norms = np.linalg.norm(W_in, axis=1)
    target_norm = np.linalg.norm(target_vec)
    
    similarities = np.dot(W_in, target_vec) / (norms * target_norm + 1e-9)
    
    best_ids = np.argsort(similarities)[::-1][1:k+1]
    
    return [(id2word[i], round(similarities[i], 4)) for i in best_ids]


for w, sim in get_similar_words('alice', 10):
    print(f"- {w} ({sim})")