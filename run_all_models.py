"""
Example usage:
python run_all_models.py --data_dir Data/dataset --csv Data/xeno-canto_europe.csv --out_dir models_dl --epochs 30 --batch_size 32
"""

import os
import subprocess
import argparse

# Config
MODELS = [
    "small_cnn",
    "resnet18",
    "seq2seq_rnn"
]

# Parse args
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", required=True)
parser.add_argument("--csv", required=True)
parser.add_argument("--epochs", type=int, default=25)
parser.add_argument("--batch_size", type=int, default=32)
parser.add_argument("--out_dir", type=str, default="benchmarks")
args = parser.parse_args()

# Ensure output folders exist
os.makedirs(args.out_dir, exist_ok=True)

# Run training for each model
for model_name in MODELS:
    print(f" Running model: {model_name}")

    cmd = [
        "python", "train_model.py", "--pretrained", "--cache_spectrograms",
        "--model", model_name,
        "--data_dir", args.data_dir,
        "--csv", args.csv,
        "--epochs", str(args.epochs),
        "--batch_size", str(args.batch_size),
        "--out_dir", args.out_dir,
    ]

    print("Executing:\n", " ".join(cmd), "\n")

    subprocess.run(cmd, check=True)

print("\nAll models completed.")
