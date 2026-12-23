"""src/model.py - the multi-task network (master 9.1).

input -> shared trunk [Linear -> ReLU -> Dropout] x n_layers -> two heads:
  Head A: Linear(hidden_dim -> 3)  logits for triage_level
  Head B: Linear(hidden_dim -> 1)  standardised log-stay
"""
import torch.nn as nn


class MultiTaskNet(nn.Module):
    def __init__(self, n_features, hidden_dim=64, n_layers=2, dropout=0.2, n_classes=3):
        super().__init__()
        if n_layers < 1:
            raise ValueError("n_layers must be at least 1")
        self.n_features, self.hidden_dim = n_features, hidden_dim
        self.n_layers, self.dropout_p, self.n_classes = n_layers, dropout, n_classes
        blocks, d = [], n_features
        for _ in range(n_layers):
            blocks += [nn.Linear(d, hidden_dim), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden_dim
        self.trunk = nn.Sequential(*blocks)                   # shared by both tasks
        self.head_triage = nn.Linear(hidden_dim, n_classes)   # Head A
        self.head_stay = nn.Linear(hidden_dim, 1)             # Head B

    def forward(self, x):
        """Returns (logits [B, 3], stay_z [B])."""
        h = self.trunk(x)
        return self.head_triage(h), self.head_stay(h).squeeze(-1)

    def get_config(self):
        """Constructor arguments, saved later as model_config.json (M7) for the app."""
        return {"n_features": self.n_features, "hidden_dim": self.hidden_dim,
                "n_layers": self.n_layers, "dropout": self.dropout_p, "n_classes": self.n_classes}