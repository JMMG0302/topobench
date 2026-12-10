"""Implementation C (PI_IMG): the persistence image (2 x 32 x 32) is read by its
own 2-channel CNN.

Originally cells 4 and 4.5 of notebook Network_PI_IMG. Architectures
unchanged; comments translated.
"""

import torch
import torch.nn as nn


# =========================================================
# 1. CNN for the geometry image
# =========================================================

class ImageCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64*10*10, 128),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


# =========================================================
# 2. CNN for the persistence image
# =========================================================

class PICNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.conv = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),   # 2 channels (H0, H1)
            nn.ReLU(),
            nn.MaxPool2d(2),  # 16x16

            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),  # 8x8
        )

        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32*8*8, 128),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.fc(x)
        return x


# =========================================================
# 3. CNN only (image)
# =========================================================

class CNNOnlyHD(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = ImageCNN()
        self.regressor = nn.Linear(128, 1)

    def forward(self, img):
        feat = self.backbone(img)
        return self.regressor(feat)


# =========================================================
# 4. PI only (descriptor only; key "tda")
# =========================================================

class PIOnlyHD(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi_net = PICNN()
        self.regressor = nn.Linear(128, 1)

    def forward(self, pi):
        feat = self.pi_net(pi)
        return self.regressor(feat)


# =========================================================
# 5. HYBRID: concatenated embeddings + MLP
# =========================================================

class HybridCNN_PI(nn.Module):
    def __init__(self):
        super().__init__()

        self.img_net = ImageCNN()
        self.pi_net  = PICNN()

        self.regressor = nn.Sequential(
            nn.Linear(128 + 128, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, img, pi):
        img_feat = self.img_net(img)
        pi_feat  = self.pi_net(pi)

        x = torch.cat([img_feat, pi_feat], dim=1)
        return self.regressor(x)





# =========================================================
# DIMENSIONS
# =========================================================

IMG_EMB_DIM = 128
PI_EMB_DIM  = 128


# =========================================================
# PCNN-style (concatenation of embeddings)
# =========================================================

class PCNNStyleHD(nn.Module):
    def __init__(self):
        super().__init__()

        self.img_net = ImageCNN()
        self.pi_net  = PICNN()

        self.fc = nn.Sequential(
            nn.Linear(IMG_EMB_DIM + PI_EMB_DIM, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, img, pi):
        img_feat = self.img_net(img)
        pi_feat  = self.pi_net(pi)

        x = torch.cat([img_feat, pi_feat], dim=1)
        return self.fc(x)


# =========================================================
# PI-Net-style (late fusion: each branch predicts, outputs averaged)
# =========================================================

class PINetStyleHD(nn.Module):
    def __init__(self):
        super().__init__()

        self.img_net = ImageCNN()
        self.pi_net  = PICNN()

        self.img_head = nn.Linear(IMG_EMB_DIM, 1)
        self.pi_head  = nn.Linear(PI_EMB_DIM, 1)

    def forward(self, img, pi):
        img_feat = self.img_net(img)
        pi_feat  = self.pi_net(pi)

        out_img = self.img_head(img_feat)
        out_pi  = self.pi_head(pi_feat)

        return 0.5 * (out_img + out_pi)


# =========================================================
# TopoCNN-style (FiLM: the PI embedding modulates the image embedding)
# =========================================================

class TopoCNNStyleHD(nn.Module):
    def __init__(self):
        super().__init__()

        self.img_net = ImageCNN()
        self.pi_net  = PICNN()

        # modulation parameters
        self.gamma = nn.Linear(PI_EMB_DIM, IMG_EMB_DIM)
        self.beta  = nn.Linear(PI_EMB_DIM, IMG_EMB_DIM)

        self.regressor = nn.Sequential(
            nn.Linear(IMG_EMB_DIM, 64),
            nn.ReLU(),
            nn.Linear(64, 1)
        )

    def forward(self, img, pi):
        img_feat = self.img_net(img)   # (B,128)
        pi_feat  = self.pi_net(pi)     # (B,128)

        gamma = self.gamma(pi_feat)
        beta  = self.beta(pi_feat)

        # FiLM modulation
        modulated = gamma * img_feat + beta

        return self.regressor(modulated)


def build(name, tda_dim=None):
    return {"cnn": lambda: CNNOnlyHD(),
            "tda": lambda: PIOnlyHD(),
            "hybrid": lambda: HybridCNN_PI(),
            "pcnn": lambda: PCNNStyleHD(),
            "pinet": lambda: PINetStyleHD(),
            "topocnn": lambda: TopoCNNStyleHD()}[name]()


INPUTS = {"cnn": "img", "tda": "tda", "hybrid": "both", "pcnn": "both",
          "pinet": "both", "topocnn": "both"}
