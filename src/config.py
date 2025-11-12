from pathlib import Path

# Base directories
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODEL_DIR = PROJECT_ROOT / "models"

# Default dataset paths
FER2013_CSV = DATA_DIR / "fer2013.csv"

# Emotion labels as per FER2013 dataset order
EMOTION_LABELS = {
    0: "Angry",
    1: "Disgust",
    2: "Fear",
    3: "Happy",
    4: "Sad",
    5: "Surprise",
    6: "Neutral",
}

# Haar cascade configuration for face detection
CASCADE_LOCAL_PATH = DATA_DIR / "haarcascade_frontalface_default.xml"
CASCADE_URL = (
    "https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/"
    "haarcascade_frontalface_default.xml"
)

# Default image processing parameters
FACE_IMAGE_SIZE = (48, 48)
LBP_RADIUS = 2
LBP_POINTS = 8 * LBP_RADIUS
LBP_GRID_X = 8
LBP_GRID_Y = 8

# Model file naming templates
MODEL_FILENAME_TEMPLATE = "{model_name}_emotion.joblib"
SCALER_FILENAME_TEMPLATE = "{model_name}_scaler.joblib"
REPORT_FILENAME_TEMPLATE = "{model_name}_report.txt"

