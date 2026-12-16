import os
from pathlib import Path

# Ścieżki katalogów projektu
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

# Tworzenie katalogów, jeśli nie istnieją
for directory in (DATA_DIR, MODELS_DIR, ASSETS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Ścieżki do zbioru Kaggle "Exoplanet Hunting in Deep Space"
TRAIN_CSV_PATH = DATA_DIR / "exoTrain.csv"
TEST_CSV_PATH = DATA_DIR / "exoTest.csv"
MODEL_SAVE_PATH = MODELS_DIR / "cnn_exoplanet_detector.keras"
CV_RESULTS_PATH = ASSETS_DIR / "cv_results_summary.json"

# Parametry sygnału (Kepler Long Cadence: 3197 próbek, krok ~29.4 min = 0.0204 dnia)
SEQUENCE_LENGTH = 3197
KEPLER_CADENCE_DAYS = 0.02043365

# Hiperparametry treningu sieci CNN i walidacji krzyżowej
RANDOM_SEED = 42
N_SPLITS = 5  # Stratyfikowana walidacja krzyżowa na całym połączonym zbiorze (5657 gwiazd, 42 planety)
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
VALIDATION_SPLIT = 0.20  # Udział części treningowej foldu wydzielany na walidację (EarlyStopping + dobór progu)

# Augmentacja rzadkiej klasy pozytywnej (37 gwiazd z planetą w zbiorze treningowym)
AUGMENT_POSITIVE_CLASS = True
AUGMENTATION_FACTOR = 15  # Ile dodatkowych wariantów wygenerować dla każdej planety

# Parametry klasycznej metody Box Least Squares (BLS z astropy)
BLS_MIN_PERIOD_DAYS = 0.5
BLS_DURATIONS_DAYS = (0.04, 0.08, 0.12, 0.16, 0.20, 0.25)
# Współczynnik gęstości siatki częstotliwości (5.0 = ~6-7x szybciej przy niemal identycznym SDE)
BLS_FREQUENCY_FACTOR = 5.0
BLS_CACHE_PATH = DATA_DIR / f"bls_sde_cache_ff{BLS_FREQUENCY_FACTOR:g}.npy"
# Liczba procesów roboczych dla równoległego BLS (zostawia 2 wątki wolne dla systemu)
BLS_N_JOBS = max(1, (os.cpu_count() or 2) - 2)
# Ile próbek ocenić metodą BLS (None = cały zbiór)
BLS_MAX_EVAL_SAMPLES = None