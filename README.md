# Birdsong Classification & Guessing Game, API Final project
This project is a small research repo for classifying European male bird songs and for playing an image-based guessing game. 
It includes PyTorch training scripts, multiple model architectures, and two Pygame-based guessing games (single-player and player vs CPU).

## Dataset
Download the dataset from [Kaggle](https://www.kaggle.com/datasets/sete39/european-male-bird-song-dataset) 

The repo expects:
- `Data/xeno-canto_europe.csv` -> metadata CSV
- `Data/dataset/` -> folder with MP3 audio files

Notes: some MP3s may contain malformed frames. The birds in the dataset are:
- BlythsReedWarbler
- BorealOwl
- CommonBlackbird
- CommonChaffinch
- CommonCuckoo
- CommonGrasshopperWarbler
- CommonNightingale
- CommonRedstart
- CommonWhitethroat
- CornBunting
- CornCrake
- EurasianBlackcap
- EurasianBlueTit
- EurasianEagleOwl
- EurasianWren
- EuropeanGoldfinch
- EuropeanGreenfinch
- EuropeanNightjar
- EuropeanRobin
- GardenWarbler
- GreatReedWarbler
- GreatTit
- LesserWhitethroat
- RedBreastedFlycatcher
- SedgeWarbler
- SongThrush
- TawnyOwl
- ThrushNightingale
- Whinchat
- WillowWarbler
- WoodWarbler

## What’s included
- **Models**: `SmallCNN`, `Seq2SeqBirdNet`, and a `ResNet18`-based classifier (in `models.py`).
- **Training**: `train_model.py` (single model) and `run_all_models.py` (batch runs). Supports caching spectrograms.
- **Guessing games**: `guessing_game_individual.py` (player only) and `guessing_game_cpu.py`
	(player vs model CPU).
- **Utilities**: metric logging to CSV, and `visualize_models.py` for plotting training metrics.

## Quick start
1. Prepare the dataset (download the Kaggle dataset and place MP3s in `Data/dataset`).
2. Train a model (example):

```bash
python train_model.py --data_dir Data/dataset --csv Data/xeno-canto_europe.csv --out_dir models_dl --model resnet18 --epochs 30 --batch_size 32 --pretrained --cache_spectrograms
```

3. Run the guessing games:

```bash
python guessing_game_individual.py
python guessing_game_cpu.py
```

## Requirements / Notes
- All code was tested and made in conda using python 3.11.11.
- Python packages: `torch`, `librosa`, `numpy`, `pandas`, `scikit-learn`, `joblib`, `pygame`, `tqdm`, `torchvision`.
- Training logs and metrics are saved to `models_dl` (or specified `--out_dir`) and can be visualized with `visualize_models.py`.
