from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from co2store.evidence import run_evidence
run_evidence()
