"""Dataset loading, validation, grouped splitting, and TensorFlow input pipelines."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import img_to_array, load_img


class MultiInputGenerator(tf.keras.utils.Sequence):
    """Generate aligned batches of tabular features, images, and labels."""

    def __init__(
        self,
        image_paths,
        tabular_data,
        labels,
        batch_size: int = 32,
        img_size: tuple[int, int] = (224, 224),
    ) -> None:
        super().__init__()
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        if len(img_size) != 2 or any(size < 1 for size in img_size):
            raise ValueError("img_size must contain two positive dimensions.")

        self.image_paths = np.asarray(image_paths)
        self.tabular_data = np.asarray(tabular_data)
        self.labels = np.asarray(labels)
        self.batch_size = batch_size
        self.img_size = tuple(img_size)

        if not (
            len(self.image_paths) == len(self.tabular_data) == len(self.labels)
        ):
            raise ValueError(
                "image_paths, tabular_data, and labels must have the same length."
            )
        if len(self.image_paths) == 0:
            raise ValueError("Generator data must contain at least one sample.")

    def __len__(self) -> int:
        return int(np.ceil(len(self.image_paths) / self.batch_size))

    def __getitem__(self, index: int):
        if index < 0 or index >= len(self):
            raise IndexError(f"Batch index {index} is out of range.")

        start = index * self.batch_size
        end = min(start + self.batch_size, len(self.image_paths))
        batch_img = np.zeros(
            (end - start, *self.img_size, 3),
            dtype=np.float32,
        )

        for batch_index, image_path in enumerate(self.image_paths[start:end]):
            try:
                image = load_img(
                    str(image_path),
                    target_size=self.img_size,
                    color_mode="rgb",
                )
                batch_img[batch_index] = (
                    img_to_array(image).astype(np.float32) / 255.0
                )
            except FileNotFoundError as exc:
                warnings.warn(
                    f"Image file not found: {image_path}. "
                    "Using a zero-filled image for this sample.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        batch_tab = self.tabular_data[start:end]
        batch_labels = self.labels[start:end]
        return [batch_tab, batch_img], batch_labels


@dataclass(frozen=True)
class DatasetConfig:
    """Column names and labels for the somatotype dataset."""

    data_dir: Path
    image_column: str = "Gambar"
    target_column: str = "Somatotype"
    group_column: str = "Nama"
    categorical_column: str = "Jenis Kelamin"
    numeric_columns: tuple[str, ...] = (
        "Tinggi Badan",
        "Berat Badan",
        "Bahu",
        "Lingkar Dada",
        "Lingkar Pinggang",
        "Pangkal Paha",
    )
    class_names: tuple[str, ...] = ("Endomorph", "Mesomorph", "Ectomorph")
    image_size: tuple[int, int] = (224, 224)


class TabularPreprocessor:
    """Fit numeric scaling and categorical encoding on training data only."""

    def __init__(
        self,
        numeric_columns: Sequence[str],
        categorical_column: str,
    ) -> None:
        self.numeric_columns = tuple(numeric_columns)
        self.categorical_column = categorical_column
        self.scaler = StandardScaler()
        self.categories: tuple[str, ...] = ()
        self._is_fitted = False

    def fit(self, frame: pd.DataFrame) -> TabularPreprocessor:
        self.scaler.fit(frame.loc[:, list(self.numeric_columns)].to_numpy(dtype=np.float32))
        categories = frame[self.categorical_column].astype(str).str.strip()
        self.categories = tuple(sorted(categories.unique().tolist()))
        if not self.categories:
            raise ValueError(
                f"No values found for categorical column {self.categorical_column!r}."
            )
        self._is_fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Call fit() on the training data before transform().")

        numeric = self.scaler.transform(
            frame.loc[:, list(self.numeric_columns)].to_numpy(dtype=np.float32)
        ).astype(np.float32)
        values = frame[self.categorical_column].astype(str).str.strip().to_numpy()
        unknown = sorted(set(values) - set(self.categories))
        if unknown:
            warnings.warn(
                f"Unseen values in {self.categorical_column!r}: {unknown}. "
                "Their one-hot features will be all zero.",
                UserWarning,
                stacklevel=2,
            )
        categorical = np.column_stack(
            [values == category for category in self.categories]
        ).astype(np.float32)
        return np.concatenate((numeric, categorical), axis=1)

    @property
    def output_size(self) -> int:
        if not self._is_fitted:
            raise RuntimeError("Call fit() before requesting output_size.")
        return len(self.numeric_columns) + len(self.categories)


def _read_table(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(file_path)
    elif suffix in {".xlsx", ".xlsm"}:
        frame = pd.read_excel(file_path)
    else:
        raise ValueError(
            f"Unsupported dataset file type {suffix!r}; use a .csv, .xlsx, or .xlsm file."
        )

    frame.columns = [" ".join(str(column).split()) for column in frame.columns]
    return frame


def _normalize_dataset_columns(
    frame: pd.DataFrame,
    config: DatasetConfig,
) -> pd.DataFrame:
    aliases = {
        config.image_column: {"gambar", "image"},
        config.target_column: {"somatotype"},
        config.group_column: {"nama", "name"},
        config.categorical_column: {"jenis kelamin", "gender"},
        config.numeric_columns[0]: {"tinggi badan", "height"},
        config.numeric_columns[1]: {"berat badan", "weight"},
        config.numeric_columns[2]: {"bahu", "shoulder"},
        config.numeric_columns[3]: {"lingkar dada", "chest size"},
        config.numeric_columns[4]: {"lingkar pinggang", "waist size"},
        config.numeric_columns[5]: {"pangkal paha", "hip"},
    }
    rename_columns: dict[str, str] = {}
    existing = {str(column).strip().casefold(): column for column in frame.columns}
    for expected_name, accepted_names in aliases.items():
        if expected_name in frame.columns:
            continue
        matching = [
            existing[alias]
            for alias in accepted_names
            if alias in existing
        ]
        if len(matching) == 1:
            rename_columns[matching[0]] = expected_name
    normalized = frame.rename(columns=rename_columns)
    if normalized.columns.duplicated().any():
        duplicates = normalized.columns[normalized.columns.duplicated()].tolist()
        raise ValueError(
            f"Duplicate columns found after normalizing dataset headers: {duplicates}"
        )
    return normalized


def _resolve_image_path(
    raw_path: object,
    label: str,
    data_dir: Path,
) -> Path:
    source_path = Path(str(raw_path).replace("\\", "/")).expanduser()
    filename = source_path.name
    candidates = [data_dir / label / filename, data_dir / filename]
    if source_path.is_absolute():
        candidates.append(source_path)
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return (data_dir / label / filename).resolve()


def load_dataset(
    file_path: str | Path,
    config: DatasetConfig,
) -> pd.DataFrame:
    """Read the CSV/XLSX, validate schema, and resolve each image path.

    Relative image paths in the source spreadsheet are intentionally resolved
    against the class subfolders in ``config.data_dir``.
    """

    source = Path(file_path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"Dataset file not found: {source}")

    frame = _normalize_dataset_columns(_read_table(source), config)
    required = (
        config.image_column,
        config.target_column,
        config.group_column,
        config.categorical_column,
        *config.numeric_columns,
    )
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        raise ValueError(f"Required columns are missing from the dataset: {missing_columns}")

    original_rows = len(frame)
    frame = frame.dropna(subset=list(required)).copy()
    for column in config.numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame.dropna(subset=list(config.numeric_columns)).copy()
    dropped_rows = original_rows - len(frame)
    if dropped_rows:
        warnings.warn(
            f"Dropped {dropped_rows} row(s) with missing or non-numeric required values.",
            UserWarning,
            stacklevel=2,
        )
    if frame.empty:
        raise ValueError("No valid dataset rows remain after checking required values.")

    frame[config.target_column] = (
        frame[config.target_column].astype(str).str.strip().str.title()
    )
    frame[config.categorical_column] = (
        frame[config.categorical_column].astype(str).str.strip()
    )
    frame[config.group_column] = frame[config.group_column].astype(str).str.strip()
    if frame[config.categorical_column].eq("").any():
        raise ValueError(
            f"Categorical column {config.categorical_column!r} contains blank values."
        )
    if frame[config.group_column].eq("").any():
        raise ValueError(f"Group column {config.group_column!r} contains blank values.")
    unexpected_labels = sorted(
        set(frame[config.target_column]) - set(config.class_names)
    )
    if unexpected_labels:
        raise ValueError(
            f"Unexpected target labels in {config.target_column!r}: {unexpected_labels}"
        )
    if not np.isfinite(
        frame.loc[:, list(config.numeric_columns)].to_numpy(dtype=np.float64)
    ).all():
        raise ValueError("Numeric features contain infinite values.")

    data_dir = Path(config.data_dir).expanduser()
    frame["_image_path"] = [
        str(_resolve_image_path(row[config.image_column], row[config.target_column], data_dir))
        for _, row in frame.iterrows()
    ]
    missing_images = frame.loc[
        ~frame["_image_path"].map(lambda value: Path(value).is_file()),
        "_image_path",
    ]
    if not missing_images.empty:
        examples = missing_images.head(5).tolist()
        raise FileNotFoundError(
            f"{len(missing_images)} image file(s) were not found. Examples: {examples}. "
            "Check the data directory and class subfolders."
        )
    return frame.reset_index(drop=True)


def split_by_group(
    frame: pd.DataFrame,
    group_column: str = "Nama",
    validation_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split rows into train, validation, and test with no group overlap."""

    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between 0 and 1.")
    if not 0 < test_fraction < 1 or validation_fraction + test_fraction >= 1:
        raise ValueError("test_fraction must be positive and sum with validation below 1.")
    if group_column not in frame.columns:
        raise ValueError(f"Group column {group_column!r} is missing.")
    if frame[group_column].isna().any():
        raise ValueError(f"Group column {group_column!r} contains missing values.")

    groups = frame[group_column].astype(str).to_numpy()
    if np.unique(groups).size < 3:
        raise ValueError("At least three unique groups are required for grouped splitting.")
    indices = np.arange(len(frame))
    test_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_fraction,
        random_state=seed,
    )
    train_validation_indices, test_indices = next(
        test_splitter.split(indices, groups=groups)
    )
    validation_size_of_remainder = validation_fraction / (1.0 - test_fraction)
    validation_splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=validation_size_of_remainder,
        random_state=seed,
    )
    train_local, validation_local = next(
        validation_splitter.split(
            train_validation_indices,
            groups=groups[train_validation_indices],
        )
    )
    train_indices = train_validation_indices[train_local]
    validation_indices = train_validation_indices[validation_local]

    train = frame.iloc[train_indices].reset_index(drop=True)
    validation = frame.iloc[validation_indices].reset_index(drop=True)
    test = frame.iloc[test_indices].reset_index(drop=True)
    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("Grouped split produced an empty data partition.")

    group_sets = [
        set(part[group_column].astype(str))
        for part in (train, validation, test)
    ]
    if (
        group_sets[0] & group_sets[1]
        or group_sets[0] & group_sets[2]
        or group_sets[1] & group_sets[2]
    ):
        raise RuntimeError("Grouped split unexpectedly placed a group in multiple partitions.")
    return train, validation, test


def make_tf_dataset(
    frame: pd.DataFrame,
    preprocessor: TabularPreprocessor,
    config: DatasetConfig,
    batch_size: int = 16,
    training: bool = False,
    seed: int = 42,
) -> tf.data.Dataset:
    """Build batches with model-ready image/tabular inputs and integer labels."""

    if batch_size < 1:
        raise ValueError("batch_size must be positive.")
    class_to_index = {
        class_name: index for index, class_name in enumerate(config.class_names)
    }
    labels = frame[config.target_column].map(class_to_index)
    if labels.isna().any():
        raise ValueError("Dataset contains target labels not present in class_names.")

    paths = frame["_image_path"].astype(str).to_numpy()
    tabular = preprocessor.transform(frame)
    targets = labels.to_numpy(dtype=np.int32)
    dataset = tf.data.Dataset.from_tensor_slices((paths, tabular, targets))
    if training:
        dataset = dataset.shuffle(
            buffer_size=len(frame),
            seed=seed,
            reshuffle_each_iteration=True,
        )

    def load_example(
        image_path: tf.Tensor,
        tabular_features: tf.Tensor,
        target: tf.Tensor,
    ) -> tuple[dict[str, tf.Tensor], tf.Tensor]:
        image_bytes = tf.io.read_file(image_path)
        image = tf.io.decode_image(
            image_bytes,
            channels=3,
            expand_animations=False,
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(tf.cast(image, tf.float32), config.image_size) / 255.0
        inputs = {"image": image, "tabular": tabular_features}
        one_hot_target = tf.one_hot(target, depth=len(config.class_names))
        return inputs, one_hot_target

    return (
        dataset.map(load_example, num_parallel_calls=tf.data.AUTOTUNE)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
