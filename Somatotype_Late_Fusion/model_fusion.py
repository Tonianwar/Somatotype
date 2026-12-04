"""Keras image/tabular joint-fusion model for somatotype classification."""

from __future__ import annotations

import tensorflow as tf


def build_joint_fusion_model(
    tabular_size: int,
    num_classes: int = 3,
    image_size: tuple[int, int] = (224, 224),
    backbone_weights: str | None = "imagenet",
) -> tf.keras.Model:
    """Create and compile a MobileNetV2 image/tabular fusion classifier."""

    if tabular_size < 1:
        raise ValueError("tabular_size must be positive.")
    if num_classes < 2:
        raise ValueError("num_classes must be at least 2.")
    if image_size != (224, 224):
        raise ValueError("MobileNetV2 fusion model expects image_size=(224, 224).")
    tabular_input = tf.keras.Input(shape=(tabular_size,), name="tabular")
    tabular_features = tf.keras.layers.Dense(32, activation="relu")(tabular_input)
    tabular_features = tf.keras.layers.Dense(16, activation="relu")(tabular_features)

    image_input = tf.keras.Input(shape=(224, 224, 3), name="image")
    mobilenet_input = tf.keras.layers.Rescaling(
        scale=2.0,
        offset=-1.0,
        name="mobilenet_input_scaling",
    )(image_input)
    backbone = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights=backbone_weights,
        input_shape=(224, 224, 3),
    )
    backbone.trainable = False
    image_features = backbone(mobilenet_input, training=False)
    image_features = tf.keras.layers.GlobalAveragePooling2D()(image_features)
    image_features = tf.keras.layers.Dense(64, activation="relu")(image_features)

    fused_features = tf.keras.layers.Concatenate(name="concatenate")(
        [image_features, tabular_features]
    )
    fused_features = tf.keras.layers.Dense(64, activation="relu")(fused_features)
    fused_features = tf.keras.layers.Dropout(0.4)(fused_features)
    output = tf.keras.layers.Dense(
        num_classes,
        activation="softmax",
        name="class_probabilities",
    )(fused_features)

    model = tf.keras.Model(
        inputs=[tabular_input, image_input],
        outputs=output,
        name="somatotype_joint_fusion",
    )
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model
