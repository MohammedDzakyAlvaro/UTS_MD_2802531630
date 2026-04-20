from data_ingestion import ingest_data
from preprocess import preprocess
from train import train


def run_pipeline():
    print("\nSTEP 1: DATA INGESTION ")
    ingest_data()

    print("\nSTEP 2: PREPROCESSING ")
    preprocess()

    print("\nSTEP 3: TRAINING ")
    train()

    print("\n PIPELINE DONE ")


if __name__ == "__main__":
    run_pipeline()