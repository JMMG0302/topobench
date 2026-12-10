"""Implementation A (SV, ECC, PL): capacity-normalized MLP encoder for the
descriptor and a small CNN backbone for the image.

Originally cell 4 of notebooks Network_Simple_Vectorization / Network_ECC /
Network_PL (identical except for the descriptor). Architectures unchanged.

TDA encoder width scales with the input dimension:
    hidden = min(256, max(64, 2 * input_dim)),  dropout = 0.1 if input_dim <= 80 else 0.2
"""

import torch
import torch.nn as nn


def compute_hidden_dim(input_dim):
    return min(256, max(64, 2 * input_dim))


def compute_dropout(input_dim):
    return 0.1 if input_dim <= 80 else 0.2


class TDAEncoder_Paper(nn.Module):
    def __init__(self, input_dim, hidden_dim, emb_dim=128, dropout=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, emb_dim),
            nn.ReLU()
        )

    def forward(self, x):
        return self.net(x)


class SmallCNNBackbone(nn.Module):
    def __init__(self, embedding_dim=128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),   # 40 x 40
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 20 x 20
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),  # 10 x 10
        )
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(64 * 10 * 10, embedding_dim)

    def forward(self, x):
        return self.fc(self.flatten(self.features(x)))


class RegressionHead(nn.Module):
    def __init__(self, emb_dim=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(emb_dim, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, x):
        return self.net(x)


class TDAOnlyHD(nn.Module):
    """Descriptor only (TDA)."""
    def __init__(self, input_dim):
        super().__init__()
        self.encoder = TDAEncoder_Paper(input_dim, compute_hidden_dim(input_dim), 128,
                                        compute_dropout(input_dim))
        self.head = RegressionHead()

    def forward(self, topo):
        return self.head(self.encoder(topo))


class CNNOnlyHD(nn.Module):
    """Image only (CNN baseline)."""
    def __init__(self):
        super().__init__()
        self.cnn = SmallCNNBackbone()
        self.head = RegressionHead()

    def forward(self, img):
        return self.head(self.cnn(img))


class HybridAlpha(nn.Module):
    """HYBRID: learnable convex combination of the CNN and TDA predictions,
    alpha = sigmoid(alpha_raw)."""
    def __init__(self, input_dim):
        super().__init__()
        self.cnn_branch = CNNOnlyHD()
        self.tda_branch = TDAOnlyHD(input_dim)
        self.alpha_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, img, topo):
        alpha = torch.sigmoid(self.alpha_raw)
        return alpha * self.cnn_branch(img) + (1 - alpha) * self.tda_branch(topo)


class PCNNStyle(nn.Module):
    """PCNN: concatenation of the image and descriptor embeddings."""
    def __init__(self, input_dim):
        super().__init__()
        self.cnn = SmallCNNBackbone()
        self.tda = TDAEncoder_Paper(input_dim, compute_hidden_dim(input_dim), 128,
                                    compute_dropout(input_dim))
        self.head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, img, topo):
        return self.head(torch.cat([self.cnn(img), self.tda(topo)], dim=1))


class PINetStyle(nn.Module):
    """PINET: late fusion, a linear layer combines the two predictions."""
    def __init__(self, input_dim):
        super().__init__()
        self.cnn = CNNOnlyHD()
        self.tda = TDAOnlyHD(input_dim)
        self.fusion = nn.Linear(2, 1)

    def forward(self, img, topo):
        return self.fusion(torch.cat([self.cnn(img), self.tda(topo)], dim=1))


class TopoCNNStyle(nn.Module):
    """TOPO: FiLM modulation of the image embedding by the descriptor embedding."""
    def __init__(self, input_dim):
        super().__init__()
        self.cnn = SmallCNNBackbone()
        self.tda = TDAEncoder_Paper(input_dim, compute_hidden_dim(input_dim), 128,
                                    compute_dropout(input_dim))
        self.gamma = nn.Linear(128, 128)
        self.beta = nn.Linear(128, 128)
        self.head = RegressionHead()

    def forward(self, img, topo):
        img_feat = self.cnn(img)
        topo_feat = self.tda(topo)
        return self.head(self.gamma(topo_feat) * img_feat + self.beta(topo_feat))


def build(name, tda_dim):
    return {"cnn": lambda: CNNOnlyHD(),
            "tda": lambda: TDAOnlyHD(tda_dim),
            "hybrid": lambda: HybridAlpha(tda_dim),
            "pcnn": lambda: PCNNStyle(tda_dim),
            "pinet": lambda: PINetStyle(tda_dim),
            "topocnn": lambda: TopoCNNStyle(tda_dim)}[name]()


INPUTS = {"cnn": "img", "tda": "tda", "hybrid": "both", "pcnn": "both",
          "pinet": "both", "topocnn": "both"}
