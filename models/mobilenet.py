import tensorflow as tf
from tensorflow.keras import layers, models


# =========================================================
# 1. CÁC KHỐI CƠ BẢN CHO MOBILENETV1
# =========================================================
def conv_bn_relu(x, filters, kernel_size, stride):
    """
    Khối tích chập chuẩn:
        Conv -> BatchNorm -> ReLU
    """
    x = layers.Conv2D(
        filters=filters,
        kernel_size=kernel_size,
        strides=stride,
        padding="same",
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    return x


def depthwise_separable_conv_block(x, pointwise_filters, stride):
    """
    Khối tích chập depthwise separable dùng trong MobileNetV1:
        DepthwiseConv -> BN -> ReLU
        PointwiseConv -> BN -> ReLU
    """
    x = layers.DepthwiseConv2D(
        kernel_size=(3, 3),
        strides=stride,
        padding="same",
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    x = layers.Conv2D(
        filters=pointwise_filters,
        kernel_size=(1, 1),
        strides=1,
        padding="same",
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)

    return x


# =========================================================
# 2. MOBILENETV1 TỰ XÂY
# =========================================================
def build_mobilenetv1_native(input_shape, num_classes, alpha=1.0):
    def c(channels):
        return max(1, int(channels * alpha))

    inputs = layers.Input(shape=input_shape)

    x = conv_bn_relu(inputs, filters=c(32), kernel_size=(3, 3), stride=2)

    x = depthwise_separable_conv_block(x, pointwise_filters=c(64),  stride=1)
    x = depthwise_separable_conv_block(x, pointwise_filters=c(128), stride=2)
    x = depthwise_separable_conv_block(x, pointwise_filters=c(128), stride=1)
    x = depthwise_separable_conv_block(x, pointwise_filters=c(256), stride=2)
    x = depthwise_separable_conv_block(x, pointwise_filters=c(256), stride=1)
    x = depthwise_separable_conv_block(x, pointwise_filters=c(512), stride=2)

    for _ in range(5):
        x = depthwise_separable_conv_block(x, pointwise_filters=c(512), stride=1)

    x = depthwise_separable_conv_block(x, pointwise_filters=c(1024), stride=2)
    x = depthwise_separable_conv_block(x, pointwise_filters=c(1024), stride=1)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)                              # ← thêm Dropout
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs)


# =========================================================
# 3. MOBILENETV1 KERAS API
# =========================================================
def build_mobilenetv1_app(input_shape, num_classes, pretrained=False, trainable_base=False, alpha=1.0):
    weights = "imagenet" if pretrained else None

    base_model = tf.keras.applications.MobileNet(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
        alpha=alpha
    )
    base_model.trainable = trainable_base

    inputs = layers.Input(shape=input_shape)
    x = tf.keras.applications.mobilenet.preprocess_input(inputs)

    if pretrained:
        x = base_model(x, training=False)
    else:
        x = base_model(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)             # ← thêm Dense layer
    x = layers.Dropout(0.5)(x)                              # ← tăng dropout lên 0.5
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs)


# =========================================================
# 4. CÁC KHỐI CƠ BẢN CHO MOBILENETV2
# =========================================================
def inverted_residual_block(x, out_channels, stride, expansion_factor):
    """
    Inverted Residual Block của MobileNetV2:
        1) Expand bằng Conv 1x1
        2) Depthwise Conv 3x3
        3) Project bằng Conv 1x1 tuyến tính
        4) Shortcut nếu phù hợp
    """
    input_channels = x.shape[-1]
    shortcut = x
    expanded_channels = int(input_channels * expansion_factor)

    # Bước 1: Expansion
    if expansion_factor != 1:
        x = layers.Conv2D(
            filters=expanded_channels,
            kernel_size=(1, 1),
            padding="same",
            use_bias=False
        )(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU(max_value=6.0)(x)

    # Bước 2: Depthwise
    x = layers.DepthwiseConv2D(
        kernel_size=(3, 3),
        strides=stride,
        padding="same",
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(max_value=6.0)(x)

    # Bước 3: Projection (linear bottleneck, không ReLU)
    x = layers.Conv2D(
        filters=out_channels,
        kernel_size=(1, 1),
        padding="same",
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)

    # Bước 4: Shortcut
    if stride == 1 and input_channels == out_channels:
        x = layers.Add()([shortcut, x])

    return x


# =========================================================
# 5. MOBILENETV2 TỰ XÂY
# =========================================================
def build_mobilenetv2_native(input_shape, num_classes, alpha=1.0):
    def c(channels):
        return max(1, int(channels * alpha))

    inputs = layers.Input(shape=input_shape)

    # Stem
    x = layers.Conv2D(c(32), (3, 3), strides=2, padding="same", use_bias=False)(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(max_value=6.0)(x)

    # (expansion, out_channels, num_blocks, stride đầu tiên)
    block_settings = [
        (1,  16, 1, 1),
        (6,  24, 2, 2),
        (6,  32, 3, 2),
        (6,  64, 4, 2),
        (6,  96, 3, 1),
        (6, 160, 3, 2),
        (6, 320, 1, 1),
    ]

    for expansion_factor, out_channels, num_blocks, first_stride in block_settings:
        for block_idx in range(num_blocks):
            stride = first_stride if block_idx == 0 else 1
            x = inverted_residual_block(
                x,
                out_channels=c(out_channels),
                stride=stride,
                expansion_factor=expansion_factor
            )

    # Conv cuối
    x = layers.Conv2D(
        filters=c(1280) if alpha > 1.0 else 1280,
        kernel_size=(1, 1),
        padding="same",
        use_bias=False
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU(max_value=6.0)(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)                              # ← tăng dropout từ 0.2 lên 0.3
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs)


# =========================================================
# 6. MOBILENETV2 KERAS API
# =========================================================
def build_mobilenetv2_app(input_shape, num_classes, pretrained=False, trainable_base=False, alpha=1.0):
    weights = "imagenet" if pretrained else None

    base_model = tf.keras.applications.MobileNetV2(
        include_top=False,
        weights=weights,
        input_shape=input_shape,
        alpha=alpha
    )
    base_model.trainable = trainable_base

    inputs = layers.Input(shape=input_shape)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(inputs)

    if pretrained:
        x = base_model(x, training=False)
    else:
        x = base_model(x)

    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)             # ← thêm Dense layer
    x = layers.Dropout(0.3)(x)                              # ← tăng dropout từ 0.2 lên 0.3
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    return models.Model(inputs=inputs, outputs=outputs)