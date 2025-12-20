import os
import torch
from dotenv import load_dotenv

load_dotenv()

# --- PATHS (Tetap dinamis berdasarkan lokasi file) ---
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
CHECKPOINT_DIR = os.path.join(BASE_DIR, 'checkpoints')

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# --- HELPER: TYPE CASTING ---
def get_env(key, default, cast_type=str):
    val = os.getenv(key)
    if val is None or val == '':
        return default
    try:
        return cast_type(val)
    except ValueError:
        return default

# --- HYPERPARAMETERS ---
env_device = os.getenv("DEVICE")
if env_device:
    DEVICE = torch.device(env_device)
else:
    DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

BATCH_SIZE = get_env("BATCH_SIZE", 32, int)
LEARNING_RATE = get_env("LEARNING_RATE", 0.001, float)
PRETRAIN_EPOCHS = get_env("PRETRAIN_EPOCHS", 50, int)
HIDDEN_DIM = get_env("HIDDEN_DIM", 256, int)
OUTPUT_DIM = get_env("OUTPUT_DIM", 20, int)

# --- DATASET CONFIG ---
TOTAL_PDB_DOWNLOAD = get_env("TOTAL_PDB_DOWNLOAD", 20000, int)
BATCH_DOWNLOAD_SIZE = get_env("BATCH_DOWNLOAD_SIZE", 5000, int)

# --- EXTERNAL APIS ---
API_ESMFOLD = get_env("API_ESMFOLD", "https://api.esmatlas.com/foldSequence/v1/pdb/")
API_DYNAMUT = get_env("API_DYNAMUT", "https://biosig.lab.uq.edu.au/dynamut2/api/prediction_single")

print(f"⚙️  Config Loaded: Device={DEVICE}, Batch={BATCH_SIZE}, PDB_Target={TOTAL_PDB_DOWNLOAD}")