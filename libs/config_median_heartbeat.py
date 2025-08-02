# config.py
import os

# Root directory setup
ROOT_DIR = r"C:\Users\Mariana Saavedra\Desktop\Tese_copy"

# Data paths
DATASET_PATH = os.path.join(ROOT_DIR, 'data', 'uslge_data', 'annotated_signals.pkl')
OUTPUT_DIR = os.path.join(ROOT_DIR, 'Uslge_Project','Median_Heartbeat', 'results')

# Signal processing parameters
ECG_COLUMN = 'ECG Signal'
PCG_COLUMN = 'PCG Signal'
ECG_FS = 500
PCG_FS = 1000