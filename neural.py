"""Character model and frozen-checkpoint readers."""

import numpy as np
import torch
from torch import nn

from url_text import normalize, split_url

WIDTH = 112


def encode(urls, width=WIDTH, alphabet=None):
    values = np.zeros((len(urls), width), dtype=np.int32)
    for idx, raw in enumerate(urls):
        if alphabet is not None:
            url = normalize(raw)[:width]
            tokens = [alphabet.get(c, 1) for c in url]
        else:
            url = normalize(raw)
            host, path, query = split_url(url)
            authority = url.split("/", 1)[0].split("?", 1)[0].split("#", 1)[0]
            tail = path + ("?" + query if query else "")
            prefix = (host or authority).encode("utf-8")[:48]
            suffix = tail.encode("utf-8")
            room = width - len(prefix) - 1
            if len(suffix) > room:
                end = room // 3
                suffix = suffix[:room - end - 1] + b" " + suffix[-end:]
            tokens = [b + 1 for b in prefix] + [257] + [b + 1 for b in suffix]
        values[idx, :len(tokens)] = tokens
    return torch.from_numpy(values)


class MaskedCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(258, 20, padding_idx=0)
        self.conv = nn.Sequential(
            nn.Conv1d(20, 48, 5, stride=2, padding=2),
            nn.BatchNorm1d(48), nn.GELU(),
            nn.Conv1d(48, 64, 5, padding=2),
            nn.BatchNorm1d(64), nn.GELU(),
        )
        self.head = nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 1))

    def forward(self, ids):
        x = self.conv(self.embedding(ids).transpose(1, 2))
        mask = (ids[:, ::2] != 0).unsqueeze(1)
        peak = x.masked_fill(~mask, -1e4).amax(dim=-1)
        average = (x * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)
        return self.head(torch.cat([peak, average], dim=1)).squeeze(1)


class LegacyCNN(nn.Module):
    def __init__(self, config):
        super().__init__()
        embedding, filters = config["embedding_dim"], config["filters"]
        self.embedding = nn.Embedding(config["vocab_size"], embedding, padding_idx=0)
        self.conv3 = nn.Conv1d(embedding, filters, 3, padding=1)
        self.conv5 = nn.Conv1d(embedding, filters, 5, padding=2)
        self.conv7 = nn.Conv1d(embedding, filters, 7, padding=3)
        self.fc = nn.Sequential(nn.Linear(filters * 3, 64), nn.ReLU(), nn.Dropout(0.35),
                                nn.Linear(64, 1))

    def forward(self, ids):
        x = self.embedding(ids).transpose(1, 2)
        pooled = [layer(x).relu().amax(-1) for layer in (self.conv3, self.conv5, self.conv7)]
        return self.fc(torch.cat(pooled, dim=1)).squeeze(1)


class LegacyLSTM(nn.Module):
    def __init__(self, config):
        super().__init__()
        embedding, hidden = config["embedding_dim"], config["hidden_size"]
        self.embedding = nn.Embedding(config["vocab_size"], embedding, padding_idx=0)
        self.lstm = nn.LSTM(embedding, hidden, batch_first=True, bidirectional=True)
        self.classifier = nn.Sequential(nn.Linear(hidden * 2, 64), nn.ReLU(), nn.Dropout(0.35),
                                        nn.Linear(64, 1))

    def forward(self, ids):
        _, (hidden, _) = self.lstm(self.embedding(ids))
        return self.classifier(torch.cat([hidden[-2], hidden[-1]], dim=1)).squeeze(1)


def load(path, name):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if name == "masked":
        model, width, alphabet = MaskedCNN(), WIDTH, None
    else:
        config = bundle["config"]
        model = LegacyLSTM(config) if name == "bilstm" else LegacyCNN(config)
        width, alphabet = config["max_len"], bundle["char_to_id"]
    model.load_state_dict(bundle["model_state_dict"])
    return model.eval(), width, alphabet


@torch.inference_mode()
def probabilities(model, encoded, batch=512, device="cpu"):
    return np.concatenate([
        model(group.to(device)).sigmoid().cpu().numpy()
        for group in encoded.split(batch)
    ])
