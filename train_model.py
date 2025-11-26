"""
Example usage:
python train_model.py --data_dir Data/dataset --csv Data/xeno-canto_europe.csv --out_dir models_dl --model resnet18 --epochs 30 --batch_size 32 --pretrained --cache_spectrograms
"""

import os
import argparse
import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import joblib

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.models as models

import librosa
from tqdm import tqdm
import csv
from datetime import datetime
from sklearn.metrics import f1_score

import warnings 
warnings.filterwarnings("ignore")

# Import models
from models import SmallCNN, Seq2SeqBirdNet, get_resnet18

# Utility functions
def find_audio_files(data_dir, csv_path):
    df = pd.read_csv(csv_path)
    code_to_name = dict(zip(df['file_code'].astype(str), df['english_name']))

    samples = []
    for p in Path(data_dir).glob('*.mp3'):
        m = re.search(r'XC(\d{6})', p.name)
        if m:
            code = m.group(1)
            if code in code_to_name:
                samples.append((str(p), code_to_name[code]))
    return samples


def audio_to_mel(path, sr=22050, n_mels=128, n_fft=2048, hop_length=512):
    y, sr = librosa.load(path, sr=sr, mono=True)
    if len(y) < sr:
        y = np.pad(y, (0, sr - len(y)))
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels,
                                         n_fft=n_fft, hop_length=hop_length)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.astype(np.float32)


def ensure_cached_spectrograms(samples, cache_dir, sr=22050, n_mels=128, n_fft=2048, hop_length=512):
    os.makedirs(cache_dir, exist_ok=True)
    cached = []
    for path, label in tqdm(samples, desc='Caching spectrograms'):
        fname = Path(path).stem + '.npy'
        outpath = os.path.join(cache_dir, fname)
        if not os.path.exists(outpath):
            try:
                mel = audio_to_mel(path, sr=sr, n_mels=n_mels,
                                   n_fft=n_fft, hop_length=hop_length)
                np.save(outpath, mel)
            except Exception as e:
                print("Failed:", path, e)
                continue
        cached.append((outpath, label))
    return cached


# Dataset
class MelDataset(Dataset):
    def __init__(self, samples, le, target_size=(128,256), to_3ch=False):
        self.samples = samples
        self.le = le
        self.target_size = target_size
        self.to_3ch = to_3ch

    def __len__(self):
        return len(self.samples)

    def _fit_time(self, mel, target):
        n_mels, t = mel.shape
        if t == target:
            return mel
        if t > target:
            s = (t - target) // 2
            return mel[:, s:s+target]
        else:
            pad = target - t
            return np.pad(mel, ((0,0),(0,pad)),
                          mode='constant',
                          constant_values=mel.min())

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        if path.endswith(".npy"):
            mel = np.load(path)
        else:
            mel = audio_to_mel(path)

        mel = self._fit_time(mel, self.target_size[1])
        mel = (mel - mel.mean()) / (mel.std() + 1e-9)

        if self.to_3ch:
            x = np.stack([mel, mel, mel], axis=0)
        else:
            x = np.expand_dims(mel, axis=0)

        y = self.le.transform([label])[0]
        return torch.tensor(x), torch.tensor(y, dtype=torch.long)


# Training loop
def train_epoch(model, loader, opt, crit, device):
    model.train()
    correct = 0
    tot = 0
    loss_acc = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        opt.zero_grad()
        out = model(x)
        loss = crit(out, y)
        loss.backward()
        opt.step()

        loss_acc += loss.item() * len(x)
        pred = out.argmax(1)
        correct += (pred == y).sum().item()
        tot += len(x)

    return loss_acc / tot, correct / tot


def eval_epoch(model, loader, crit, device):
    model.eval()
    all_preds = []
    all_labels = []
    loss_acc = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = crit(out, y)

            loss_acc += loss.item() * len(x)

            preds = out.argmax(1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(y.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = (all_preds == all_labels).mean()
    f1 = f1_score(all_labels, all_preds, average="macro")
    avg_loss = loss_acc / len(all_labels)

    return avg_loss, acc, f1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--csv", required=True)
    parser.add_argument("--out_dir", default="models_dl")
    parser.add_argument("--model", choices=["small_cnn","resnet18","seq2seq_rnn"], default="small_cnn")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--cache_spectrograms", action="store_true")
    parser.add_argument("--n_mels", type=int, default=128)
    parser.add_argument("--target_time", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    samples = find_audio_files(args.data_dir, args.csv)
    print("Samples:", len(samples))

    if args.cache_spectrograms:
        cache_dir = os.path.join(args.out_dir, "spec_cache")
        samples = ensure_cached_spectrograms(
            samples, cache_dir, n_mels=args.n_mels
        )

    labels = sorted({lab for _, lab in samples})
    le = LabelEncoder()
    le.fit(labels)
    joblib.dump(le, os.path.join(args.out_dir, "label_encoder.joblib"))

    n_classes = len(labels)

    np.random.shuffle(samples)
    split = int(0.8 * len(samples))
    train_samples = samples[:split]
    val_samples = samples[split:]

    to_3ch = args.model == "resnet18"
    train_ds = MelDataset(train_samples, le,
                          target_size=(args.n_mels, args.target_time),
                          to_3ch=to_3ch)
    val_ds = MelDataset(val_samples, le,
                        target_size=(args.n_mels, args.target_time),
                        to_3ch=to_3ch)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size,
                              shuffle=True, num_workers=4)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size,
                            shuffle=False, num_workers=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.model == "small_cnn":
        model = SmallCNN(in_channels=3 if to_3ch else 1,
                         n_classes=n_classes)
    elif args.model == "resnet18":
        model = get_resnet18(n_classes, pretrained=args.pretrained)
    elif args.model == "seq2seq_rnn":
        model = Seq2SeqBirdNet(in_channels=3 if to_3ch else 1,
                            n_mels=args.n_mels,
                            hidden_size=256,
                            rnn_layers=2,
                            n_classes=n_classes)

    model = model.to(device)

    crit = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    best_acc = 0.0

    metrics_path = os.path.join(args.out_dir, "training_metrics.csv")
    write_header = not os.path.exists(metrics_path)

    with open(metrics_path, "a", newline="") as f:
        w = csv.writer(f)
        if write_header:
            w.writerow([
                "timestamp",
                "model_name",
                "epoch",
                "train_loss",
                "train_acc",
                "val_loss",
                "val_acc",
                "val_f1",
                "best_model"
            ])

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, opt, crit, device)
        va_loss, va_acc, va_f1 = eval_epoch(model, val_loader, crit, device)

        print(f"Epoch {epoch}/{args.epochs}  "
            f"train_acc={tr_acc:.3f} train_loss={tr_loss:.3f}, "
            f"val_acc={va_acc:.3f} val_loss={va_loss:.3f} val_f1={va_f1:.3f}")

        best_model_flag = va_acc > best_acc

        # CSV logging
        with open(metrics_path, "a", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                datetime.now().isoformat(),
                args.model,
                epoch,
                tr_loss,
                tr_acc,
                va_loss,
                va_acc,
                va_f1,
                "YES" if best_model_flag else "NO"
            ])

        # Save best model
        if best_model_flag:
            best_acc = va_acc
            path = os.path.join(args.out_dir, f"best_{args.model}.pth")
            torch.save({
                "model_state": model.state_dict(),
                "args": vars(args)
            }, path)
            print("Saved best model to", path)


if __name__ == "__main__":
    main()
