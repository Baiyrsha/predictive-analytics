"""Реконструкция типизированной таблицы UCI Adult из сырых файлов."""

from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_PATH = PROJECT_ROOT / "data" / "processed.csv"

UCI_BASE_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/adult"
RAW_FILES = ("adult.data", "adult.test", "adult.names")
NUMERIC_COLUMNS = {
    "age",
    "fnlwgt",
    "education-num",
    "capital-gain",
    "capital-loss",
    "hours-per-week",
}
TARGET_COLUMN = "income"
PROTECTED_COLUMNS = ["sex", "race"]
EXPECTED_TRAIN_ROWS = 32_561
EXPECTED_TEST_ROWS = 16_281


def ensure_raw_files(raw_dir: Path = RAW_DIR, download: bool = False) -> None:
    """Проверяет наличие исходных файлов и при запросе загружает их с UCI."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    missing = [name for name in RAW_FILES if not (raw_dir / name).exists()]
    if missing and download:
        for name in missing:
            urllib.request.urlretrieve(f"{UCI_BASE_URL}/{name}", raw_dir / name)
        missing = [name for name in RAW_FILES if not (raw_dir / name).exists()]
    if missing:
        joined = ", ".join(missing)
        raise FileNotFoundError(
            f"Не найдены исходные файлы: {joined}. Запустите `python data/load.py --download`."
        )


def parse_column_names(names_path: Path) -> List[str]:
    """Извлекает имена признаков из adult.names вместо неявной схемы."""
    columns: List[str] = []
    with names_path.open(encoding="utf-8") as source:
        for raw_line in source:
            line = raw_line.strip()
            if not line or line.startswith("|") or ":" not in line:
                continue
            name = line.split(":", maxsplit=1)[0].strip()
            if name:
                columns.append(name)
    if len(columns) != 14:
        raise ValueError(f"Ожидалось 14 признаков в adult.names, получено {len(columns)}")
    return columns + [TARGET_COLUMN]


def _iter_clean_rows(path: Path, expected_width: int, is_test: bool) -> Iterable[List[object]]:
    """Читает CSV-строки, удаляя служебную строку, пробелы и маркеры пропусков."""
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.reader(source, skipinitialspace=True)
        for line_number, row in enumerate(reader, start=1):
            if not row or not any(value.strip() for value in row):
                continue
            if is_test and line_number == 1 and row[0].lstrip().startswith("|"):
                continue
            if len(row) != expected_width:
                raise ValueError(
                    f"{path.name}:{line_number}: ожидалось {expected_width} полей, получено {len(row)}"
                )
            cleaned: List[object] = []
            for value in row:
                normalized = value.strip()
                cleaned.append(np.nan if normalized == "?" else normalized)
            label = cleaned[-1]
            if isinstance(label, str):
                cleaned[-1] = label.removesuffix(".")
            yield cleaned


def read_adult_file(path: Path, columns: List[str], source_split: str) -> pd.DataFrame:
    """Создаёт типизированный DataFrame из одного сырого файла Adult."""
    rows = list(_iter_clean_rows(path, len(columns), is_test=source_split == "test"))
    frame = pd.DataFrame(rows, columns=columns)
    for column in NUMERIC_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="raise").astype("int64")
    for column in set(columns) - NUMERIC_COLUMNS - {TARGET_COLUMN}:
        frame[column] = frame[column].astype("object")

    labels = frame[TARGET_COLUMN].astype("string")
    unknown = sorted(set(labels.dropna()) - {"<=50K", ">50K"})
    if unknown:
        raise ValueError(f"Неизвестные значения целевой переменной: {unknown}")
    frame[TARGET_COLUMN] = labels.map({"<=50K": 0, ">50K": 1}).astype("int8")
    frame["source_split"] = source_split
    return frame


def load_dataset(raw_dir: Path = RAW_DIR, download: bool = False) -> pd.DataFrame:
    """Загружает train/test, проверяет строки и возвращает единую чистую таблицу."""
    ensure_raw_files(raw_dir, download=download)
    columns = parse_column_names(raw_dir / "adult.names")
    train = read_adult_file(raw_dir / "adult.data", columns, "train")
    test = read_adult_file(raw_dir / "adult.test", columns, "test")
    if len(train) != EXPECTED_TRAIN_ROWS or len(test) != EXPECTED_TEST_ROWS:
        raise ValueError(
            "Неверное число строк: "
            f"train={len(train)} (ожидалось {EXPECTED_TRAIN_ROWS}), "
            f"test={len(test)} (ожидалось {EXPECTED_TEST_ROWS})"
        )
    return pd.concat([train, test], ignore_index=True)


def split_official(frame: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Возвращает официальный train и неизменённый официальный test."""
    train = frame.loc[frame["source_split"] == "train"].drop(columns="source_split").reset_index(drop=True)
    test = frame.loc[frame["source_split"] == "test"].drop(columns="source_split").reset_index(drop=True)
    return train, test


def model_feature_columns(frame: pd.DataFrame) -> List[str]:
    """Исключает target, sampling weight и защищённые признаки из модели."""
    excluded = {TARGET_COLUMN, "fnlwgt", "source_split", *PROTECTED_COLUMNS}
    return [column for column in frame.columns if column not in excluded]


def dataset_summary(frame: pd.DataFrame) -> Dict[str, object]:
    """Формирует краткую проверяемую сводку реконструкции."""
    return {
        "rows": int(len(frame)),
        "train_rows": int((frame["source_split"] == "train").sum()),
        "test_rows": int((frame["source_split"] == "test").sum()),
        "positive_rate": round(float(frame[TARGET_COLUMN].mean()), 6),
        "missing_by_column": {
            key: int(value) for key, value in frame.isna().sum().items() if int(value) > 0
        },
        "model_features": model_feature_columns(frame),
        "protected_columns": PROTECTED_COLUMNS,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true", help="Скачать отсутствующие файлы с UCI")
    parser.add_argument("--output", type=Path, default=PROCESSED_PATH)
    args = parser.parse_args()

    frame = load_dataset(download=args.download)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(args.output, index=False)
    print(json.dumps(dataset_summary(frame), ensure_ascii=False, indent=2))
    print(f"Чистая таблица сохранена: {args.output}")


if __name__ == "__main__":
    main()
