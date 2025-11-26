import pygame
import csv
import os
import random
import re
import sys

# Constants
CSV_PATH = "Data/xeno-canto_europe.csv"
AUDIO_FOLDER = "Data/dataset"
IMAGE_FOLDER = "bird_images"
WINDOW_W, WINDOW_H = 900, 800

# Load CSV: map file_code to english_name
def load_bird_metadata(csv_path):
    code_to_name = {}
    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            code = row["file_code"]
            name = row["english_name"]
            code_to_name[code] = name
    return code_to_name

# Load audio files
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

# Load images
def load_images(image_folder):
    images = {}
    for filename in os.listdir(image_folder):
        if filename.lower().endswith(".jpg"):
            key_raw = filename[:-4]  # remove .jpg
            key = name_to_key(key_raw)
            images[key] = os.path.join(image_folder, filename)
    return images

def name_to_key(name):
    return re.sub(r'[^A-Za-z0-9]', '', name).lower() # remove non-alphanumeric and lowercase

# Pick 1 correct + 3 wrong
def pick_images_for_round(correct_name, image_map):
    correct_key = name_to_key(correct_name)

    all_keys = list(image_map.keys())
    if correct_key not in all_keys:
        print(f"ERROR: No image found for {correct_key} (from '{correct_name}')")
        return None

    # Remove correct key and ensure there are enough distractors
    distractor_keys = [k for k in all_keys if k != correct_key]
    if len(distractor_keys) < 3:
        print("ERROR: Not enough distractor images available")
        return None

    wrong_keys = random.sample(distractor_keys, 3)

    options = [correct_key] + wrong_keys
    random.shuffle(options)
    return options

# Load everything
code_to_name = load_bird_metadata(CSV_PATH)
audio_files = load_audio_files(AUDIO_FOLDER, code_to_name)
image_map = load_images(IMAGE_FOLDER)

if len(audio_files) == 0:
    print("No audio files found!")
    sys.exit()

if len(image_map) < 4:
    print("Need at least 4 bird images!")
    sys.exit()


# Pygame init
pygame.init()
pygame.mixer.init()
screen = pygame.display.set_mode((WINDOW_W, WINDOW_H))
pygame.display.set_caption("Birdsong Guessing Game")

font = pygame.font.SysFont(None, 40)
smallfont = pygame.font.SysFont(None, 30)

# Start new round
def start_round():
    global correct_name, correct_key, options, option_images, audio_path
    # Try to pick an audio file that has a matching image
    attempts = 0
    max_attempts = max(10, len(audio_files))
    options = None
    while attempts < max_attempts:
        audio = random.choice(audio_files)
        correct_name = audio["name"]
        correct_key = name_to_key(correct_name)
        audio_path = audio["path"]

        options = pick_images_for_round(correct_name, image_map)
        if options:
            break
        attempts += 1

    if not options:
        print("Failed to find a valid bird with matching images after several attempts.")
        sys.exit(1)

    option_images = []
    for key in options:
        img = pygame.image.load(image_map[key]).convert()
        img = pygame.transform.scale(img, (300, 250))
        option_images.append(img)

start_round()

# Draw button
def draw_button(surface, rect, text, color_bg, color_text):
    pygame.draw.rect(surface, color_bg, rect, border_radius=10)
    txt = font.render(text, True, color_text)
    surface.blit(txt, (rect.x + rect.width//2 - txt.get_width()//2,
                       rect.y + rect.height//2 - txt.get_height()//2))

# Main loop
running = True
message = ""

while running:
    screen.fill((230, 230, 230))

    # Draw title
    title = font.render("Guess the Birdsong!", True, (0, 0, 0))
    screen.blit(title, (WINDOW_W//2 - title.get_width()//2, 20))

    # Draw play button
    play_rect = pygame.Rect(WINDOW_W//2 - 100, 80, 200, 60)
    draw_button(screen, play_rect, "Play Sound", (50, 120, 200), (255, 255, 255))

    # Draw message
    msg_txt = font.render(message, True, (0, 60, 0))
    screen.blit(msg_txt, (WINDOW_W//2 - msg_txt.get_width()//2, 150))

    # Positions for the 4 images (2×2 grid)
    positions = [
        (100, 220),
        (500, 220),
        (100, 450),
        (500, 450)
    ]

    option_rects = []
    for i, img in enumerate(option_images):
        x, y = positions[i]
        screen.blit(img, (x, y))
        r = pygame.Rect(x, y, 300, 250)
        option_rects.append(r)
        # draw border
        pygame.draw.rect(screen, (0, 0, 0), r, 2)

    # Event loop
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        elif event.type == pygame.MOUSEBUTTONDOWN:
            mx, my = event.pos

            # Play sound button
            if play_rect.collidepoint(mx, my):
                pygame.mixer.music.load(audio_path)
                pygame.mixer.music.play()

            # Image clicks
            for i, rect in enumerate(option_rects):
                if rect.collidepoint(mx, my):
                    chosen_key = options[i]

                    if chosen_key == correct_key:
                        message = "Correct!"
                        start_round()
                    else:
                        message = "Wrong! Try again."

    pygame.display.flip()

pygame.quit()
