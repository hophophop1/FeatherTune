import torch.nn as nn
import torchvision.models as models
import torch
import torch.nn.functional as F


class SmallCNN(nn.Module):
    def __init__(self, in_channels=1, n_classes=100):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64,128,3,padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool = nn.MaxPool2d(2)
        self.gap = nn.AdaptiveAvgPool2d((1,1))
        self.fc = nn.Linear(128, n_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1(x))))
        x = self.pool(F.relu(self.bn2(self.conv2(x))))
        x = F.relu(self.bn3(self.conv3(x)))
        x = self.gap(x).view(x.shape[0], -1)
        return self.fc(x)


class Seq2SeqBirdNet(nn.Module):
    def __init__(self, in_channels=1, n_mels=128, hidden_size=256,
                 rnn_layers=2, n_classes=100, bidir=True):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2)

        self.rnn = nn.GRU(
            input_size=(64 * (n_mels//4)),
            hidden_size=hidden_size,
            num_layers=rnn_layers,
            bidirectional=bidir,
            batch_first=True
        )

        self.classifier = nn.Linear(hidden_size * (2 if bidir else 1), n_classes)

    def forward(self, x):
        x = self.pool1(F.relu(self.bn1(self.conv1(x))))
        x = self.pool2(F.relu(self.bn2(self.conv2(x))))

        B, C, Freq, Time = x.shape
        x = x.permute(0, 3, 1, 2).contiguous()  # (B, T, C, F)
        x = x.view(B, Time, C * Freq)

        rnn_out, _ = self.rnn(x)
        last = rnn_out[:, -1, :]

        return self.classifier(last)


def get_resnet18(n_classes, pretrained=False):
    model = models.resnet18(pretrained=pretrained)
    model.conv1 = nn.Conv2d(
        3, 64, kernel_size=7, stride=2, padding=3, bias=False
    )
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model


# Dynamic model loader
def build_model_from_checkpoint(checkpoint, n_classes):
    args = checkpoint["args"]
    model_name = args["model"]
    n_mels = args.get("n_mels", 128)

    if model_name == "small_cnn":
        model = SmallCNN(in_channels=1, n_classes=n_classes)

    elif model_name == "resnet18":
        model = get_resnet18(n_classes=n_classes, pretrained=False)

    elif model_name == "seq2seq_rnn":
        model = Seq2SeqBirdNet(
            in_channels=1,
            n_mels=n_mels,
            hidden_size=256,
            rnn_layers=2,
            n_classes=n_classes
        )

    else:
        raise ValueError(f"Unknown model type: {model_name}")

    model.load_state_dict(checkpoint["model_state"])
    return model
