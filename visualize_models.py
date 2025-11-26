"""
Example usage:
python visualize_models.py --data_dir models_dl --save benchmark_plots
"""

import pandas as pd
import matplotlib.pyplot as plt
import argparse
import os

# Argument parsing
parser = argparse.ArgumentParser()
parser.add_argument("--data_dir", type=str, default="benchmarks",
                    help="Directory containing models")
parser.add_argument("--save", type=str, default="benchmark_plots",
                    help="Folder to save plots")
args = parser.parse_args()

# Ensure save directory exists
os.makedirs(args.save, exist_ok=True)

# Load all metrics
metrics_path = os.path.join(args.data_dir, "training_metrics.csv")
if os.path.exists(metrics_path):
    df = pd.read_csv(metrics_path)
else:
    print("No CSV metric files found.")
    exit()

print("Generating plots:")

# Validation accuracy vs epoch
plt.figure(figsize=(10, 6))
for model, sub in df.groupby("model_name"):
    plt.plot(sub["epoch"], sub["val_acc"], label=model)
plt.xlabel("Epoch")
plt.ylabel("Validation Accuracy")
plt.title("Validation Accuracy Over Time")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(args.save, "val_accuracy.png"))
plt.close()

# Validation F1 vs epoch
plt.figure(figsize=(10, 6))
for model, sub in df.groupby("model_name"):
    plt.plot(sub["epoch"], sub["val_f1"], label=model)
plt.xlabel("Epoch")
plt.ylabel("Validation F1-Score")
plt.title("Validation F1-Score Over Time")
plt.legend()
plt.grid(True)
plt.savefig(os.path.join(args.save, "val_f1.png"))
plt.close()

# Best accuracy per model (bar chart)
best_acc = df.groupby("model_name")["val_acc"].max()
plt.figure(figsize=(8, 6))
best_acc.plot(kind="bar")
plt.ylabel("Best Validation Accuracy")
plt.title("Best Accuracy by Model")
plt.grid(axis="y")
plt.savefig(os.path.join(args.save, "best_accuracy.png"))
plt.close()

# Best F1 per model
best_f1 = df.groupby("model_name")["val_f1"].max()
plt.figure(figsize=(8, 6))
best_f1.plot(kind="bar")
plt.ylabel("Best Validation F1")
plt.title("Best F1-score by Model")
plt.grid(axis="y")
plt.savefig(os.path.join(args.save, "best_f1.png"))
plt.close()

# Train vs Validation Accuracy (for each model)
for model, sub in df.groupby("model_name"):
    plt.figure(figsize=(10, 6))
    plt.plot(sub["epoch"], sub["train_acc"], label="Train Acc")
    plt.plot(sub["epoch"], sub["val_acc"], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Train vs Validation Accuracy ({model})")
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(args.save, f"{model}_train_val_accuracy.png"))
    plt.close()

print("Plots saved to", args.save)
