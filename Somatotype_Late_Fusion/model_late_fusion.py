"""Probability-level late fusion for independent somatotype classifiers."""

from __future__ import annotations

import numpy as np
import tensorflow as tf


def average_class_probabilities(
    tabular_probabilities: np.ndarray,
    image_probabilities: np.ndarray,
    weights: tuple[float, float] = (0.5, 0.5),
) -> np.ndarray:
    """Combine aligned class-probability matrices with a fixed weighted mean."""

    tabular = np.asarray(tabular_probabilities, dtype=np.float64)
    image = np.asarray(image_probabilities, dtype=np.float64)
    if tabular.ndim != 2 or image.ndim != 2:
        raise ValueError("Both inputs must be 2D arrays shaped (samples, classes).")
    if tabular.shape != image.shape:
        raise ValueError(
            "Tabular and image probabilities must have the same shape and class order."
        )
    if tabular.shape[0] == 0 or tabular.shape[1] < 2:
        raise ValueError("Probability arrays must contain samples and at least two classes.")
    if not np.isfinite(tabular).all() or not np.isfinite(image).all():
        raise ValueError("Probabilities must contain only finite values.")
    if (tabular < 0).any() or (image < 0).any():
        raise ValueError("Probabilities cannot be negative.")
    if not np.allclose(tabular.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Each tabular probability row must sum to 1.")
    if not np.allclose(image.sum(axis=1), 1.0, atol=1e-5):
        raise ValueError("Each image probability row must sum to 1.")

    if len(weights) != 2:
        raise ValueError("Exactly two fusion weights are required.")
    tabular_weight, image_weight = weights
    if (
        not np.isfinite(tabular_weight)
        or not np.isfinite(image_weight)
        or tabular_weight < 0
        or image_weight < 0
        or not np.isclose(tabular_weight + image_weight, 1.0)
    ):
        raise ValueError("Fusion weights must be finite, non-negative, and sum to 1.")

    return tabular_weight * tabular + image_weight * image


def build_late_fusion_ensemble(
    tabular_model: tf.keras.Model,
    image_model: tf.keras.Model,
    tabular_size: int,
    image_size: tuple[int, int] = (224, 224),
) -> tf.keras.Model:
    """Wrap two independently trained models in an equal-probability ensemble."""

    if tabular_size < 1:
        raise ValueError("tabular_size must be positive.")
    if len(image_size) != 2 or any(dimension < 1 for dimension in image_size):
        raise ValueError("image_size must contain two positive dimensions.")
    if tabular_model.output_shape[-1] != image_model.output_shape[-1]:
        raise ValueError("Unimodal models must predict the same number of classes.")

    tabular_input = tf.keras.Input(shape=(tabular_size,), name="tabular")
    image_input = tf.keras.Input(shape=(*image_size, 3), name="image")
    tabular_model.trainable = False
    image_model.trainable = False
    tabular_probabilities = tabular_model(tabular_input, training=False)
    image_probabilities = image_model(image_input, training=False)
    output = tf.keras.layers.Average(name="equal_probability_average")(
        [tabular_probabilities, image_probabilities]
    )
    return tf.keras.Model(
        inputs={"tabular": tabular_input, "image": image_input},
        outputs=output,
        name="somatotype_late_fusion",
    )
