from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from co2store.data import download_zenodo
print(download_zenodo(Path(__file__).resolve().parents[1] / "data" / "raw"))
