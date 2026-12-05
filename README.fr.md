[![English](https://img.shields.io/badge/lang-English-lightgrey)](README.md)
[![Français](https://img.shields.io/badge/lang-Fran%C3%A7ais-blue)](README.fr.md)

# Clash-Royale-AI

Un bot qui joue à Clash Royale tout seul, uniquement à partir de ce qu'il voit à l'écran. Il lit la partie sur des captures d'écran (cartes en main, élixir, PV des tours, troupes sur le terrain), puis choisit une carte et la pose.

C'est mon premier gros projet de vision par ordinateur (commencé en 2023). Il ne connaît que l'arène 1 : il sait lancer un combat d'entraînement et le jouer jusqu'au bout, et sur un nouveau compte il a passé toute l'arène 1 tout seul, assez facilement puisque presque tous les adversaires y sont des bots.

## Comment il lit la partie

- **Les troupes sur le terrain :** un modèle YOLO entraîné sur des captures que j'ai annotées moi-même, mélangées à des datasets publics Roboflow que j'ai adaptés et combinés. 144 classes, avec des classes séparées pour mes troupes et celles de l'adversaire.
- **Les cartes en main :** du template matching avec les icônes des cartes dans `images/cards`.
- **L'élixir :** compté à partir des pixels de la barre d'élixir.
- **Les PV des tours :** de l'OCR avec EasyOCR, puis un nettoyage, parce que l'OCR confond des caractères et que les PV d'une tour ne peuvent que baisser.
- **Les menus et les boutons :** du template matching aussi.

La première version prenait une décision toutes les 2,5 secondes. Une capture d'écran plus rapide, l'OCR en parallèle et les images des cartes préchargées l'ont amenée à environ 6 par seconde.

## Comment il décide

Pas de machine learning ici : la stratégie est une liste de règles que j'ai d'abord écrites dans `strategie.txt`, puis codées.

- Si une troupe ennemie passe le pont, il défend : cage gobeline contre un géant, mini P.E.K.K.A ou archères contre un prince, etc.
- Sinon, il attend 9 d'élixir et attaque la tour la plus faible avec une win condition (géant, prince ou mini P.E.K.K.A) et une troupe de soutien au pont.
- Les flèches quand au moins 3 petites troupes ennemies sont groupées.

Deck : Archères, Géant, Cage gobeline, Flèches, Prince, Mini P.E.K.K.A, Chevalier, Gargouilles.

## Le lancer

Windows uniquement.

1. Installer l'émulateur LDPlayer 9 et Clash Royale, et masquer la barre latérale de LDPlayer.
2. Installer les bibliothèques :
   ```sh
   pip install ultralytics easyocr opencv-python numpy keyboard pyautogui pywin32 pygetwindow dxcam mss
   ```
3. Ouvrir Clash Royale sur le menu principal, garder la fenêtre de LDPlayer ouverte et lancer `python screen_saver.py`.
4. Quand la console affiche `Ready`, utiliser les touches de la rangée des chiffres (clavier AZERTY), avec la fenêtre de LDPlayer au premier plan :

| Touche | Ce qu'elle fait |
|---|---|
| 3 | Lance un combat d'entraînement et le joue jusqu'au bout |
| 4 | Joue un combat que tu as lancé toi-même (classé, combat amical) |
| 5 | Démarre ou arrête l'enregistrement de captures, pour agrandir le dataset |
| 6 | Affiche les détections de troupes en direct |
| 1 | Quitte |

`yolo_training/` contient les scripts que j'ai utilisés pour entraîner et tester le modèle de troupes.

Une refonte pas terminée, qui passe par ADB et scrcpy pour parler à l'émulateur au lieu de capturer la fenêtre, est sur la branche [`scrcpy-refactor`](https://github.com/AngelFireLA/Clash-Royale-AI/tree/scrcpy-refactor).
