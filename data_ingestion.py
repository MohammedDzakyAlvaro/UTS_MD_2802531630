from pathlib import Path
import pandas as pd

# =========================
# PATH CONFIG
# =========================
BASE_DIR = Path(__file__).parent

INGESTED_DIR = BASE_DIR / "ingested"

INPUT_FILE = BASE_DIR / "B.csv"
OUTPUT_FILE = INGESTED_DIR / "B.csv"



def ingest_data():

    # create folder jika belum ada
    INGESTED_DIR.mkdir(parents=True, exist_ok=True)

    # load data
    df = pd.read_csv(INPUT_FILE)

    # save ke ingested
    df.to_csv(OUTPUT_FILE, index=False)

    print("DATA INGESTION SUCCESS")

    return OUTPUT_FILE


if __name__ == "__main__":
    ingest_data()