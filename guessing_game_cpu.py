import pygame
import csv
import os
import random
import re
import sys
import torch
import numpy as np
import joblib
import librosa

from models import build_model_from_checkpoint

# Constants
CSV_PATH = "Data/xeno-canto_europe.csv"
AUDIO_FOLDER = "Data/dataset"
IMAGE_FOLDER = "bird_images"
WINDOW_W, WINDOW_H = 1000, 860
LABEL_ENCODER_PATH = "models_dl/label_encoder.joblib"
N_MELS = 128
TARGET_TIME = 256

# model checkpoint files you want to load
MODEL_PATHS = [
    "models_dl/best_resnet18.pth",
    "models_dl/best_seq2seq_rnn.pth",
    "models_dl/best_small_cnn.pth"
]
# Colors assigned to the three CPU models (RGB)
MODEL_COLORS = [
    (220, 80, 80),   # model 1 - red-ish
    (80, 140, 230),  # model 2 - blue-ish
    (255, 180, 60)   # model 3 - orange-ish
]
# Player color
PLAYER_COLOR = (30, 30, 30)


# Loading data functions
def load_bird_metadata(csv_path):
    code_to_name = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = row["file_code"]
            name = row["english_name"]
            code_to_name[code] = name
    return code_to_name

def load_audio_files(audio_folder, code_to_name):
    audio_files = []
    for filename in os.listdir(audio_folder):
        if filename.lower().endswith(".mp3"):
            match = re.search(r"XC(\d{6})", filename)
            if match:
                code = match.group(1)
                if code in code_to_name:
                    audio_files.append({
                        "path": os.path.join(audio_folder, filename),
                        "code": code,
                        "name": code_to_name[code]
                    })
    return audio_files

def name_to_key(name):
    return re.sub(r'[^A-Za-z0-9]', '', name).lower() # remove non-alphanumeric and lowercase

def load_images(image_folder):
    images = {}
    key_to_fullname = {}
    for filename in os.listdir(image_folder):
        if filename.lower().endswith(".jpg") or filename.lower().endswith(".jpeg") or filename.lower().endswith(".png"):
            key_raw = filename[:-4] if filename.lower().endswith(".jpg") or filename.lower().endswith(".png") else filename[:-5]
            key = name_to_key(key_raw)
            images[key] = os.path.join(image_folder, filename)
            key_to_fullname[key] = key_raw
    return images, key_to_fullname

# audio processing
def audio_to_mel(path, sr=22050, n_mels=N_MELS, n_fft=2048, hop_length=512):
    y, sr = librosa.load(path, sr=sr, mono=True)
    mel = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels,
                                         n_fft=n_fft, hop_length=hop_length)
    mel_db = librosa.power_to_db(mel, ref=np.max)
    return mel_db.astype(np.float32)

def fit_time(mel, target):
    n_mels, t = mel.shape
    if t == target:
        return mel
    if t > target:
        start = (t - target)//2
        return mel[:, start:start+target]
    pad = target - t
    return np.pad(mel, ((0,0),(0,pad)), mode="constant", constant_values=mel.min())

# Prediction
def predict_bird_for_model(audio_path, options_fullnames, model_struct, le):
    # preprocess
    mel = audio_to_mel(audio_path)
    mel = fit_time(mel, TARGET_TIME)
    mel = (mel - mel.mean())/(mel.std()+1e-9)

    if model_struct["model_name"] == "resnet18":
        x = np.stack([mel, mel, mel], axis=0)  # 3 channels
    else:
        x = mel[np.newaxis, :, :]  # 1 channel

    x = torch.tensor(x, dtype=torch.float32).unsqueeze(0)
    x = x.to(model_struct["device"])

    model = model_struct["model"].to(model_struct["device"])
    model.eval()
    with torch.no_grad():
        logits = model(x)
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    # normalized classes mapping
    normalized_classes = [name_to_key(c) for c in le.classes_]

    # Score each option by finding its index in le.classes_
    option_scores = {}
    for opt_full in options_fullnames:
        opt_norm = name_to_key(opt_full)
        if opt_norm in normalized_classes:
            idx = normalized_classes.index(opt_norm)
            option_scores[opt_full] = float(probs[idx])
        else:
            option_scores[opt_full] = 0.0

    cpu_pick_full = max(option_scores.items(), key=lambda x: x[1])[0]  # full english name
    return name_to_key(cpu_pick_full)

# Pick options
def pick_images_for_round(correct_name, image_map):
    correct_key = name_to_key(correct_name)
    all_keys = list(image_map.keys())
    if correct_key not in all_keys:
        return None
    distractors = [k for k in all_keys if k != correct_key]
    if len(distractors) < 3:
        return None
    wrong = random.sample(distractors, 3)
    options = [correct_key] + wrong
    random.shuffle(options)
    return options

# Load CSV / audio / images
code_to_name = load_bird_metadata(CSV_PATH)
audio_files = load_audio_files(AUDIO_FOLDER, code_to_name)
image_map, key_to_fullname = load_images(IMAGE_FOLDER)

if len(audio_files) == 0:
    print("No audio files found!")
    sys.exit()

if len(image_map) < 4:
    print("Need at least 4 images!")
    sys.exit()

# Load label encoder
le = joblib.load(LABEL_ENCODER_PATH)

# Load models
model_structs = []
for i, mp in enumerate(MODEL_PATHS):
    if not os.path.exists(mp):
        print(f"Model checkpoint not found: {mp}")
        sys.exit()
    chk = torch.load(mp, map_location="cpu")
    args = chk.get("args", {})
    model_name = args.get("model", chk.get("model_name", "unknown"))
    try:
        model_obj = build_model_from_checkpoint(chk, len(le.classes_))
    except Exception as e:
        print(f"Error building model from {mp}: {e}")
        sys.exit()
    model_obj.eval()
    device = torch.device("cpu")
    model_structs.append({
        "path": mp,
        "model": model_obj,
        "model_name": model_name,
        "display_name": os.path.basename(mp).replace(".pth", ""),
        "color": MODEL_COLORS[i] if i < len(MODEL_COLORS) else (100,100,100),
        "score": 0,
        "device": device
    })

# Pygame init
pygame.init()
pygame.mixer.init()
screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
pygame.display.set_caption("Feathertune")

font = pygame.font.SysFont(None, 36)
bigfont = pygame.font.SysFont(None, 44)
smallfont = pygame.font.SysFont(None, 26)

player_score = 0

# Game state
selected = None
show_results = False
correct_key = None
options = []
option_images = []
audio_path = None

def start_round():
    global correct_key, options, option_images, audio_path, selected, show_results
    selected = None
    show_results = False

    attempts = 0
    while attempts < 50:
        audio = random.choice(audio_files)
        correct_name = audio["name"]
        correct_key = name_to_key(correct_name)
        audio_path = audio["path"]
        options = pick_images_for_round(correct_name, image_map)
        if options:
            break
        attempts += 1

    # Load scaled images
    option_images.clear()
    for key in options:
        img_path = image_map[key]
        img = pygame.image.load(img_path).convert()
        img = pygame.transform.smoothscale(img, (340, 260))
        option_images.append(img)

    # Each model makes its pick for this round 
    options_full = [key_to_fullname[k] for k in options]
    for m in model_structs:
        try:
            pick_key = predict_bird_for_model(audio_path, options_full, m, le)
        except Exception as e:
            print(f"Prediction error for model {m['display_name']}: {e}")
            pick_key = random.choice(options)  # fallback random
        m['choice'] = pick_key  # normalized key
        m['last_prob'] = None  # could store probability if desired

start_round()

# UI helpers
def draw_button(surface, rect, text, bg, fg):
    pygame.draw.rect(surface, bg, rect, border_radius=8)
    t = font.render(text, True, fg)
    surface.blit(t, (rect.x + rect.width//2 - t.get_width()//2,
                     rect.y + rect.height//2 - t.get_height()//2))

def draw_scoreboard(surface):
    # Left side: Player
    x = 20
    y = 10
    label = smallfont.render(f"You", True, PLAYER_COLOR)
    surface.blit(label, (x, y))
    score_text = bigfont.render(str(player_score), True, PLAYER_COLOR)
    surface.blit(score_text, (x + 0, y + 28))

    # Right side: Models - show name, colored circle and score
    sx = WINDOW_W - 320
    sy = 10
    for i, m in enumerate(model_structs):
        # Color swatch
        sw_rect = pygame.Rect(sx, sy, 20, 20)
        pygame.draw.rect(surface, m['color'], sw_rect, border_radius=4)
        # name
        name_text = smallfont.render(m['display_name'], True, (0,0,0))
        surface.blit(name_text, (sx + 30, sy))
        # score large
        score_t = bigfont.render(str(m.get('score', 0)), True, m['color'])
        surface.blit(score_t, (sx + 180, sy))
        sy += 42

# Main loop
running = True
message = ""

while running:
    screen.fill((245, 245, 245))

    # Title
    title = bigfont.render("Guess the Birdsong", True, (10,10,10))
    screen.blit(title, (WINDOW_W//2 - title.get_width()//2, 8))

    # Scoreboard
    draw_scoreboard(screen)

    # Play sound button
    play_rect = pygame.Rect(WINDOW_W//2 - 100, 70, 200, 52)
    draw_button(screen, play_rect, "Play Sound", (50, 120, 200), (255,255,255))

    # Draw message text
    if message:
        msg_t = font.render(message, True, (0,60,0))
        screen.blit(msg_t, (WINDOW_W//2 - msg_t.get_width()//2, 132))

    # Draw options in 2x2 grid (centered)
    positions = [
        (80, 180),
        (580, 180),
        (80, 460),
        (580, 460)
    ]
    option_rects = []
    for i, img in enumerate(option_images):
        x, y = positions[i]
        rect = pygame.Rect(x, y, 340, 260)
        option_rects.append(rect)
        screen.blit(img, (x, y))
        # border
        pygame.draw.rect(screen, (40,40,40), rect, 2)

    # Decorate each option with badges for each guesser (player + all models), and draw outline for correct option
    if show_results:
        guesses_map = {k: [] for k in options}
        # player's guess
        if selected is not None:
            guesses_map[selected].append(("You", PLAYER_COLOR))
        # models
        for m in model_structs:
            ck = m.get('choice', None)
            if ck:
                # append with model's display name and color
                guesses_map.setdefault(ck, []).append((m['display_name'], m['color']))

        # draw outlines and badges
        for i, key in enumerate(options):
            rect = option_rects[i]
            # correct outline
            if key == correct_key:
                pygame.draw.rect(screen, (0, 180, 0), rect, 6, border_radius=6)

            # draw small badges for each guesser stacked horizontally at top-left of the image
            badges = guesses_map.get(key, [])
            bx = rect.x + 8
            by = rect.y + 8
            for bi, (label, color) in enumerate(badges):
                # draw circle background
                radius = 12
                cx = bx + bi*(radius*2 + 6) + radius
                cy = by + radius
                pygame.draw.circle(screen, color, (cx, cy), radius)
                # draw initial or number inside
                init = label[0].upper() if len(label)>0 else "?"
                # use small font inside badge
                it = smallfont.render(init, True, (255,255,255))
                screen.blit(it, (cx - it.get_width()//2, cy - it.get_height()//2))

            # if player selected this option and it's wrong, show red X
            if selected == key and key != correct_key:
                # draw X
                pygame.draw.line(screen, (200,0,0), (rect.x+10, rect.y+10), (rect.x+rect.w-10, rect.y+rect.h-10), 6)
                pygame.draw.line(screen, (200,0,0), (rect.x+rect.w-10, rect.y+10), (rect.x+10, rect.y+rect.h-10), 6)

    # Next button appears after round shown
    if show_results:
        next_rect = pygame.Rect(WINDOW_W//2 - 120, WINDOW_H - 70, 240, 50)
        draw_button(screen, next_rect, "Next Round", (0,150,70), (255,255,255))

    # Event handling
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:
            mx, my = event.pos
            if play_rect.collidepoint(mx, my):
                try:
                    pygame.mixer.music.load(audio_path)
                    pygame.mixer.music.play()
                except Exception as e:
                    print("Audio play error:", e)

            if not show_results:
                # clicking options
                for i, rect in enumerate(option_rects):
                    if rect.collidepoint(mx, my):
                        selected = options[i]
                        show_results = True
                        # update player score
                        if selected == correct_key:
                            player_score += 1
                        # update model scores
                        for m in model_structs:
                            if m.get('choice') == correct_key:
                                m['score'] = m.get('score', 0) + 1

                        # message summary
                        winners = []
                        if selected == correct_key:
                            winners.append("You")
                        for m in model_structs:
                            if m.get('choice') == correct_key:
                                winners.append(m['display_name'])
                        message = "Round over, correct: " + ", ".join(winners) if winners else "Round over, nobody got it."

            else:
                # next round
                if next_rect.collidepoint(mx, my):
                    # Clear message and prepare next round
                    message = ""
                    start_round()

    pygame.display.flip()

pygame.quit()
