"""Implementation B (PI_VEC, ECB): batch normalization, deeper MLP for the
descriptor, HYBRID with a learnable feature weight alpha.

Originally cell 4 of notebooks Network_PI_vec / Network_ECB (identical except
for the descriptor). Architectures unchanged; comments translated.
Note: ``Hybrid_CNN_TDA_Alpha_HD.forward`` returns ``(prediction, alpha)``.
"""

import torch
import torch.nn as nn

IMG_SIZE = (80, 80)

# =========================================================
# MODEL 1 - CNN-only (direct prediction of HD)
# =========================================================
class CNN_Only_HD(nn.Module):
    def __init__(self):
        super().__init__()

        self.cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 80 -> 40

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 40 -> 20

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 20 -> 10
        )

        # flatten size computed from a dummy input
        with torch.no_grad():
            dummy = torch.zeros(1, 1, IMG_SIZE[0], IMG_SIZE[1])
            out = self.cnn(dummy)
            self.flat_dim = out.numel()  # 64*10*10 = 6400

        self.img_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        self.trunk = nn.Sequential(
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(128, 64),
            nn.ReLU(),
        )

        self.head_hd = nn.Linear(64, 1)

    def forward(self, img_x):
        x = self.cnn(img_x)
        x = self.img_fc(x)
        x = self.trunk(x)
        hd_pred = self.head_hd(x)
        return hd_pred


# =========================================================
# MODEL 2 - TDA-only (descriptor only)
# =========================================================
class TDA_Only_HD(nn.Module):
    """
    Purely topological model; input: the descriptor vector.
    """
    def __init__(self, tda_dim):
        super().__init__()

        self.mlp = nn.Sequential(
            nn.Linear(tda_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(128, 64),
            nn.ReLU(),
        )

        self.head_hd = nn.Linear(64, 1)

    def forward(self, tda_x):
        z = self.mlp(tda_x)
        hd_pred = self.head_hd(z)
        return hd_pred


# =========================================================
# MODEL 3 - HYBRID: CNN + TDA features weighted by a learnable alpha
# fused = [(1 - alpha) * CNN features, alpha * TDA features]
# =========================================================
class Hybrid_CNN_TDA_Alpha_HD(nn.Module):
    def __init__(self, tda_dim):
        super().__init__()

        # ---------------- CNN branch ----------------
        self.img_cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, IMG_SIZE[0], IMG_SIZE[1])
            out = self.img_cnn(dummy)
            self.flat_dim = out.numel()

        self.img_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        # ---------------- TDA branch ----------------
        self.tda_mlp = nn.Sequential(
            nn.Linear(tda_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        # ---------------- learnable alpha ----------------
        self.alpha_raw = nn.Parameter(torch.tensor([0.0]))  # initial alpha = 0.5

        # ---------------- Trunk + head ----------------
        self.trunk = nn.Sequential(
            nn.Linear(256 + 256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )

        self.head_hd = nn.Linear(64, 1)

    def forward(self, img_x, tda_x):
        cnn_feat = self.img_fc(self.img_cnn(img_x))     # (B,256)
        tda_feat = self.tda_mlp(tda_x)                  # (B,256)

        alpha = torch.sigmoid(self.alpha_raw)           # (1,) in (0, 1)

        fused = torch.cat([(1 - alpha) * cnn_feat, alpha * tda_feat], dim=1)  # (B,512)
        z = self.trunk(fused)
        hd_pred = self.head_hd(z)
        return hd_pred, alpha


# =========================================================
# MODEL 4 - PCNN-style: the topological vector is broadcast over the CNN
# feature map and concatenated channel-wise
# =========================================================
class PCNN_Style_HD(nn.Module):
    def __init__(self, tda_dim):
        super().__init__()

        # Early conv (shared)
        self.early_conv = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 80 -> 40

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 40 -> 20
        )
        U = 64

        # Middle conv path (CNN path)
        self.middle_conv = nn.Sequential(
            nn.Conv2d(U, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 20 -> 10
        )
        C_mid = 64

        # Topological path: descriptor -> topological vector
        self.tda_mlp = nn.Sequential(
            nn.Linear(tda_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Dropout(0.20),
        )
        C_topo = 64

        # Late conv layers (1x1 convs)
        self.late_conv = nn.Sequential(
            nn.Conv2d(C_mid + C_topo, 128, kernel_size=1),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Conv2d(128, 64, kernel_size=1),
            nn.ReLU(),
        )

        self.global_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head_hd = nn.Linear(64, 1)

    def forward(self, img_x, tda_x):
        shared = self.early_conv(img_x)          # (B,64,H',W')
        mid = self.middle_conv(shared)           # (B,64,Hm,Wm)

        topo_vec = self.tda_mlp(tda_x)           # (B,64)
        B, C, Hm, Wm = mid.shape
        topo_map = topo_vec.view(B, 64, 1, 1).expand(-1, -1, Hm, Wm)  # (B,64,Hm,Wm)

        fused = torch.cat([mid, topo_map], dim=1)  # (B,128,Hm,Wm)
        z = self.late_conv(fused)                  # (B,64,Hm,Wm)
        z = self.global_pool(z).flatten(1)         # (B,64)

        hd_pred = self.head_hd(z)                  # (B,1)
        return hd_pred


# =========================================================
# MODEL 5 - PI-Net-style (late fusion of features)
# =========================================================
class PINet_Style_HD(nn.Module):
    def __init__(self, tda_dim):
        super().__init__()

        # CNN branch
        self.img_cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, IMG_SIZE[0], IMG_SIZE[1])
            out = self.img_cnn(dummy)
            self.flat_dim = out.numel()

        self.img_fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        # small TDA branch
        self.tda_mlp = nn.Sequential(
            nn.Linear(tda_dim, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(512, 64),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        # Fusion trunk
        self.trunk = nn.Sequential(
            nn.Linear(256 + 64, 128),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(128, 64),
            nn.ReLU(),
        )

        self.head_hd = nn.Linear(64, 1)

    def forward(self, img_x, tda_x):
        cnn_feat = self.img_fc(self.img_cnn(img_x))  # (B,256)
        tda_feat = self.tda_mlp(tda_x)               # (B,64)

        fused = torch.cat([cnn_feat, tda_feat], dim=1)  # (B,320)
        z = self.trunk(fused)
        hd_pred = self.head_hd(z)
        return hd_pred


# =========================================================
# MODEL 6 - Topo-CNN-style (joint trunk)
# =========================================================
class TopoCNN_Style_HD(nn.Module):
    def __init__(self, tda_dim):
        super().__init__()

        # Image branch
        self.img_cnn = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, IMG_SIZE[0], IMG_SIZE[1])
            out = self.img_cnn(dummy)
            self.flat_dim = out.numel()

        self.img_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.flat_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(256, 64),
            nn.ReLU(),
        )

        # TDA branch
        self.tda_mlp = nn.Sequential(
            nn.Linear(tda_dim, 256),
            nn.ReLU(),
            nn.Dropout(0.30),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.30),
        )

        # Joint trunk
        self.joint_trunk = nn.Sequential(
            nn.Linear(64 + 128, 256),
            nn.ReLU(),

            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.20),

            nn.Linear(128, 64),
            nn.ReLU(),
        )

        self.head_hd = nn.Linear(64, 1)

    def forward(self, img_x, tda_x):
        img_feat = self.img_head(self.img_cnn(img_x))   # (B,64)
        tda_feat = self.tda_mlp(tda_x)                  # (B,128)

        fused = torch.cat([img_feat, tda_feat], dim=1)  # (B,192)
        z = self.joint_trunk(fused)
        hd_pred = self.head_hd(z)
        return hd_pred


def build(name, tda_dim):
    return {"cnn": lambda: CNN_Only_HD(),
            "tda": lambda: TDA_Only_HD(tda_dim),
            "hybrid": lambda: Hybrid_CNN_TDA_Alpha_HD(tda_dim),
            "pcnn": lambda: PCNN_Style_HD(tda_dim),
            "pinet": lambda: PINet_Style_HD(tda_dim),
            "topocnn": lambda: TopoCNN_Style_HD(tda_dim)}[name]()


INPUTS = {"cnn": "img", "tda": "tda", "hybrid": "both", "pcnn": "both",
          "pinet": "both", "topocnn": "both"}
