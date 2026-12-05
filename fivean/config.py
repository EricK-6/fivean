import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS = os.path.join(ROOT, "models")
# ".nosync" keeps iCloud Drive from syncing large datasets when the project lives on Desktop
DATA = os.path.join(ROOT, "data.nosync")

HAND_MODEL = os.path.join(MODELS, "hand_landmarker.task")
ASL_MODEL = os.path.join(MODELS, "asl_mlp.pt")
SKETCH_MODEL = os.path.join(MODELS, "sketch_cnn.pt")
ASL_PUBLIC_DATA = os.path.join(DATA, "asl_aslnow.npz")  # built by tools/prepare_aslnow.py (MIT-licensed data)
ASL_USER_DATA = os.path.join(DATA, "asl_user.npz")

LETTERS = [chr(65 + i) for i in range(26)]  # A-Z (J and Z use their end pose)

SKETCH_CLASSES = [
    "airplane", "apple", "bicycle", "car", "cat", "clock", "cloud", "cup",
    "eye", "fish", "flower", "house", "light bulb", "moon", "mountain",
    "pizza", "rainbow", "smiley face", "snowman", "star", "sun", "tree",
    "umbrella", "triangle", "circle", "square",
]

CAM_W, CAM_H = 1280, 720
