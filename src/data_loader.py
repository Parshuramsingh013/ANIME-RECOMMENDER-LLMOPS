import pandas as pd


class AnimeDataLoader:
    def __init__(self, original_csv: str, processed_csv: str):
        self.original_csv = original_csv
        self.processed_csv = processed_csv

    def load_and_process(self):
        df = pd.read_csv(self.original_csv, encoding="utf-8", on_bad_lines="skip")

        required_cols = {"Name", "Genres", "sypnopsis"}

        missing = required_cols - set(df.columns)
        if missing:
            raise ValueError(f"Missing column(s) in CSV File: {missing}")

        # Drop rows that have missing required fields only after we verify columns exist
        df = df.dropna(subset=list(required_cols))

        # Build a combined text field safely using row-wise formatting
        df["combined_info"] = df.apply(
            lambda r: f"Title: {r['Name']} Overview: {r['sypnopsis']} Genres: {r['Genres']}",
            axis=1,
        )

        df[["combined_info"]].to_csv(self.processed_csv, index=False, encoding="utf-8")

        return self.processed_csv
