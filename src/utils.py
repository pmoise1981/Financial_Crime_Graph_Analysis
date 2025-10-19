from pathlib import Path
import pandas as pd

DATA_DIR = Path(__file__).resolve().parents[1] / "data"

def load_csv(name: str) -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "raw" / name)

def save_processed(df: pd.DataFrame, name: str) -> None:
    out = DATA_DIR / "processed"
    out.mkdir(exist_ok=True, parents=True)
    df.to_csv(out / name, index=False)
