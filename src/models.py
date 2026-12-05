"""
Model architectures for Bird-vs-Drone classification.

* ``build_custom_cnn``      – a from-scratch CNN (Conv2D + BatchNorm + MaxPool
                              + Dropout) with a sigmoid output.
* ``build_transfer_model``  – an ImageNet backbone (MobileNetV2,
                              EfficientNetB0 or ResNet50) with a new head.

All models take images already scaled to [0, 1]. Backbone-specific input
scaling is built into the model graph so inference never needs to know which
backbone was used.
"""

from __future__ import annotations

from typing import Tuple

import keras
from keras import layers

from src import config


# --------------------------------------------------------------------------
# Custom (serialisable) layer used by the ResNet50 preprocessing branch
# --------------------------------------------------------------------------
@keras.saving.register_keras_serializable(package="aerial")
class RGBToBGR(layers.Layer):
    """Reverse the channel axis (RGB -> BGR) for caffe-style backbones."""

    def call(self, inputs):
        return inputs[..., ::-1]


def get_metrics() -> list:
    """Metrics tracked during training: Accuracy, Precision, Recall, F1."""
    return [
        keras.metrics.BinaryAccuracy(name="accuracy"),
        keras.metrics.Precision(name="precision"),
        keras.metrics.Recall(name="recall"),
        keras.metrics.F1Score(average="micro", threshold=0.5, name="f1"),
    ]


def compile_model(model: keras.Model, lr: float) -> keras.Model:
    """Compile with Adam + binary cross-entropy and the standard metrics."""
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="binary_crossentropy",
                  metrics=get_metrics())
    return model


# --------------------------------------------------------------------------
# Custom CNN
# --------------------------------------------------------------------------
def _conv_block(x, filters: int, dropout: float, name: str):
    """Two 3x3 convolutions with BatchNorm + ReLU, then MaxPool + Dropout."""
    for i in range(2):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False,
                          kernel_regularizer=keras.regularizers.l2(1e-4),
                          name=f"{name}_conv{i + 1}")(x)
        x = layers.BatchNormalization(name=f"{name}_bn{i + 1}")(x)
        x = layers.Activation("relu", name=f"{name}_relu{i + 1}")(x)
    x = layers.MaxPooling2D(2, name=f"{name}_pool")(x)
    return layers.Dropout(dropout, name=f"{name}_drop")(x)


def build_custom_cnn(input_shape: Tuple[int, int, int] = (*config.IMG_SIZE, 3)
                     ) -> keras.Model:
    """Build the from-scratch CNN.

    Architecture: 4 conv blocks (32-64-128-256 filters) ->
    GlobalAveragePooling -> Dense(256) -> Dropout -> Dense(1, sigmoid).
    """
    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs
    for i, (f, d) in enumerate([(32, 0.10), (64, 0.15),
                                (128, 0.20), (256, 0.25)]):
        x = _conv_block(x, f, d, name=f"block{i + 1}")
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dense(256, activation="relu", name="fc1")(x)
    x = layers.BatchNormalization(name="fc1_bn")(x)
    x = layers.Dropout(0.5, name="fc1_drop")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="drone_prob")(x)
    return keras.Model(inputs, outputs, name="custom_cnn")


# --------------------------------------------------------------------------
# Transfer learning
# --------------------------------------------------------------------------
def _backbone(name: str, input_shape):
    """Return (backbone, preprocessing layers) for a backbone name."""
    name = name.lower()
    if name == "mobilenetv2":
        base = keras.applications.MobileNetV2(
            include_top=False, weights="imagenet", input_shape=input_shape)
        prep = [layers.Rescaling(2.0, offset=-1.0, name="to_minus1_1")]
    elif name == "efficientnetb0":
        # EfficientNet normalises internally and expects pixels in [0, 255]
        base = keras.applications.EfficientNetB0(
            include_top=False, weights="imagenet", input_shape=input_shape)
        prep = [layers.Rescaling(255.0, name="to_0_255")]
    elif name == "resnet50":
        # caffe preprocessing: [0,255], RGB->BGR, subtract ImageNet mean
        base = keras.applications.ResNet50(
            include_top=False, weights="imagenet", input_shape=input_shape)
        prep = [layers.Rescaling(255.0, name="to_0_255"),
                RGBToBGR(name="rgb_to_bgr"),
                layers.Normalization(mean=[103.939, 116.779, 123.68],
                                     variance=[1.0, 1.0, 1.0],
                                     name="imagenet_mean")]
    else:
        raise ValueError(f"Unknown backbone '{name}'. "
                         f"Choose from {config.TL_BACKBONES}.")
    return base, prep


def build_transfer_model(backbone: str = config.DEFAULT_TL_BACKBONE,
                         input_shape: Tuple[int, int, int] = (*config.IMG_SIZE, 3)
                         ) -> Tuple[keras.Model, keras.Model]:
    """Build a transfer-learning classifier with a frozen backbone.

    Returns:
        (model, base) — ``base`` is returned so the caller can unfreeze its
        top layers for the fine-tuning phase.
    """
    base, prep = _backbone(backbone, input_shape)
    base.trainable = False

    inputs = keras.Input(shape=input_shape, name="image")
    x = inputs
    for layer in prep:
        x = layer(x)
    # training=False keeps BatchNorm statistics frozen, even when fine-tuning
    x = base(x, training=False)
    x = layers.GlobalAveragePooling2D(name="gap")(x)
    x = layers.Dropout(0.3, name="head_drop1")(x)
    x = layers.Dense(128, activation="relu", name="head_fc")(x)
    x = layers.Dropout(0.3, name="head_drop2")(x)
    outputs = layers.Dense(1, activation="sigmoid", name="drone_prob")(x)
    model = keras.Model(inputs, outputs, name=f"tl_{backbone.lower()}")
    return model, base


def unfreeze_top_layers(base: keras.Model,
                        n_layers: int = config.FINETUNE_LAYERS) -> int:
    """Unfreeze the last ``n_layers`` of ``base`` (BatchNorm stays frozen).

    Returns:
        Number of layers actually made trainable.
    """
    base.trainable = True
    cutoff = max(len(base.layers) - n_layers, 0)
    count = 0
    for i, layer in enumerate(base.layers):
        trainable = i >= cutoff and not isinstance(layer, layers.BatchNormalization)
        layer.trainable = trainable
        count += int(trainable)
    return count


def load_classifier(path) -> keras.Model:
    """Load a saved classifier for inference (no optimizer state needed)."""
    return keras.models.load_model(path, compile=False)
