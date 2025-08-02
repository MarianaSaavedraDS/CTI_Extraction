from pathlib import Path

# Get the project root dynamically
project_root = Path(__file__).resolve().parent.parent

# Define key folder paths


libs_folder = project_root / "libs"
models_folder = project_root / "models"  # New models folder

models_folder.mkdir(parents=True, exist_ok=True)  # Ensure models folder exists
