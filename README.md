[![English](https://img.shields.io/badge/lang-English-blue)](README.md)
[![Français](https://img.shields.io/badge/lang-Fran%C3%A7ais-lightgrey)](README.fr.md)

# Clash-Royale-AI

A bot that plays Clash Royale by itself, only from what's on the screen. It reads the game from screenshots (cards in hand, elixir, tower health, troops on the field), then picks a card and places it.

It was my first big computer vision project (started in 2023). It only knows arena 1: it can start a training camp battle and play it to the end, and on a new account it cleared arena 1 by itself, pretty easily since nearly all opponents there are bots.

## How it reads the game

- **Troops on the field:** a YOLO model trained on screenshots I annotated myself, mixed with public Roboflow datasets that I adapted and combined. 144 classes, with separate classes for my troops and the enemy's.
- **Cards in hand:** template matching against the card icons in `images/cards`.
- **Elixir:** counted from the pixels of the elixir bar.
- **Tower health:** OCR with EasyOCR, then cleaned up, since OCR mixes up characters and a tower's health can only go down.
- **Menus and buttons:** template matching too.

The first version made a decision every 2.5 seconds. Faster screen capture, OCR running in parallel and preloaded card images got it to about 6 per second.

## How it decides

No machine learning here: the strategy is a list of rules I first wrote down in `strategie.txt` (in French), then coded.

- If an enemy troop crosses the bridge, defend: goblin cage against a giant, mini P.E.K.K.A or archers against a prince, and so on.
- Otherwise, wait for 9 elixir and push the weakest tower with a win condition (giant, prince or mini P.E.K.K.A) and a support troop at the bridge.
- Arrows when 3 or more small enemy troops are grouped.

Deck: Archers, Giant, Goblin Cage, Arrows, Prince, Mini P.E.K.K.A, Knight, Minions.

## Run it

Windows only.

1. Install the LDPlayer 9 emulator and Clash Royale, and hide LDPlayer's side bar.
2. Install the libraries:
   ```sh
   pip install ultralytics easyocr opencv-python numpy keyboard pyautogui pywin32 pygetwindow dxcam mss
   ```
3. Open Clash Royale on the main menu, keep the LDPlayer window open and run `python screen_saver.py`.
4. When the console says `Ready`, use the number keys with the LDPlayer window in front (top row of an AZERTY keyboard):

| Key | What it does |
|---|---|
| 3 | Start a training camp battle and play it to the end |
| 4 | Play a battle you started yourself (ladder, friendly battle) |
| 5 | Start or stop saving screenshots, to grow the dataset |
| 6 | Show the troop detections live |
| 1 | Quit |

`yolo_training/` has the scripts I used to train and test the troop model.

An unfinished rewrite that talks to the emulator through ADB and scrcpy instead of capturing the window is on the [`scrcpy-refactor`](https://github.com/AngelFireLA/Clash-Royale-AI/tree/scrcpy-refactor) branch.
