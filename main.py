import os
import time
from collections import defaultdict
from types import SimpleNamespace

# Tắt bớt cảnh báo từ TensorFlow
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import tensorflow as tf
import matplotlib.pyplot as plt

from config import CONFIG
from builder import (
    build_model,
    get_current_model_config,
    get_input_shape,
    get_image_size,
    get_batch_size
)
from utils import (
    create_result_dir,
    compute_metrics,
    save_full_report,
    plot_confusion_matrix,
    plot_training_history,
    save_plots,
    predict_on_dataset
)


# =========================================================
# 1. PATHS
# =========================================================
def get_paths(base_dir):
    dataset_root = os.path.join(base_dir, CONFIG["dataset"]["root_dir"])
    train_dir = os.path.join(dataset_root, CONFIG["dataset"]["train_dir"])
    test_dir = os.path.join(dataset_root, CONFIG["dataset"]["test_dir"])
    return train_dir, test_dir


def check_data_directories(train_dir, test_dir):
    if not os.path.exists(train_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục train: {train_dir}")
    if not os.path.exists(test_dir):
        raise FileNotFoundError(f"Không tìm thấy thư mục test: {test_dir}")


# =========================================================
# 2. LOAD DATASETS
# =========================================================
def load_datasets(train_dir, test_dir):
    img_height, img_width = get_image_size()
    batch_size = get_batch_size()

    val_split = CONFIG["dataset"]["val_split"]
    seed = CONFIG["dataset"]["seed"]

    train_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        batch_size=batch_size,
        image_size=(img_height, img_width),
        shuffle=True,
        seed=seed,
        validation_split=val_split,
        subset="training"
    )

    val_ds = tf.keras.utils.image_dataset_from_directory(
        train_dir,
        labels="inferred",
        label_mode="int",
        batch_size=batch_size,
        image_size=(img_height, img_width),
        shuffle=True,
        seed=seed,
        validation_split=val_split,
        subset="validation"
    )

    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        labels="inferred",
        label_mode="int",
        batch_size=batch_size,
        image_size=(img_height, img_width),
        shuffle=False
    )

    class_names = train_ds.class_names
    num_classes = len(class_names)

    return train_ds, val_ds, test_ds, class_names, num_classes


# =========================================================
# 3. PREPROCESS + AUGMENTATION
# =========================================================
def preprocess_datasets(train_ds, val_ds, test_ds, model_type):
    """
    Tiền xử lý + augmentation:

    - native : Rescaling về [0, 1]
    - app    : chỉ cast float32, preprocess_input() xử lý trong model

    Augmentation chỉ áp dụng cho tập TRAIN.
    """
    AUTOTUNE = tf.data.AUTOTUNE

    # Augmentation layer (chỉ dùng cho train)
    augmentation = tf.keras.Sequential([
        tf.keras.layers.RandomFlip("horizontal"),
        tf.keras.layers.RandomRotation(0.15),
        tf.keras.layers.RandomZoom(0.15),
        tf.keras.layers.RandomBrightness(0.2),
        tf.keras.layers.RandomContrast(0.2),
    ], name="augmentation")

    if model_type == "native":
        norm = tf.keras.layers.Rescaling(1.0 / 255)

        def preprocess_train(X, y):
            X = tf.cast(X, tf.float32)
            X = augmentation(X, training=True)
            return norm(X), y

        def preprocess_eval(X, y):
            X = tf.cast(X, tf.float32)
            return norm(X), y

    elif model_type == "app":
        def preprocess_train(X, y):
            X = tf.cast(X, tf.float32)
            X = augmentation(X, training=True)
            return X, y

        def preprocess_eval(X, y):
            return tf.cast(X, tf.float32), y

    else:
        raise ValueError(f"model_type không hợp lệ: {model_type}")

    train_ds = train_ds.map(preprocess_train, num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    val_ds   = val_ds.map(preprocess_eval,   num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)
    test_ds  = test_ds.map(preprocess_eval,  num_parallel_calls=AUTOTUNE).prefetch(AUTOTUNE)

    return train_ds, val_ds, test_ds


# =========================================================
# 4. OPTIMIZER / COMPILE
# =========================================================
def build_optimizer(optimizer_name, learning_rate):
    optimizer_name = optimizer_name.lower()
    if optimizer_name == "adam":
        return tf.keras.optimizers.Adam(learning_rate=learning_rate)
    if optimizer_name == "rmsprop":
        return tf.keras.optimizers.RMSprop(learning_rate=learning_rate)
    if optimizer_name == "sgd":
        return tf.keras.optimizers.SGD(learning_rate=learning_rate, momentum=0.9)
    raise ValueError(f"Optimizer chưa hỗ trợ: {optimizer_name}")


def compile_model(model, optimizer_name, learning_rate):
    optimizer = build_optimizer(optimizer_name, learning_rate)
    model.compile(
        optimizer=optimizer,
        loss=CONFIG["loss"],
        metrics=["accuracy"]
    )


# =========================================================
# 5. CALLBACKS
# =========================================================
def build_callbacks():
    """
    EarlyStopping  : dừng sớm nếu val_loss không cải thiện sau patience epoch
    ReduceLROnPlateau : giảm learning rate khi val_loss chững lại
    """
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.3,
            patience=3,
            min_lr=1e-7,
            verbose=1
        )
    ]


# =========================================================
# 6. TRAINING HELPERS
# =========================================================
def freeze_backbone_if_possible(model, trainable, fine_tune_from=100):
    """
    trainable=False : freeze toàn bộ backbone (stage 1)
    trainable=True  : chỉ unfreeze các layer cuối tính từ fine_tune_from
                      → tránh overfit khi data ít
    """
    for layer in model.layers:
        if isinstance(layer, tf.keras.Model):
            for i, l in enumerate(layer.layers):
                l.trainable = trainable and (i >= fine_tune_from)


def merge_histories(history_list):
    merged = defaultdict(list)
    for history in history_list:
        for key, values in history.history.items():
            merged[key].extend(values)
    return SimpleNamespace(history=dict(merged))


def decide_training_mode(model_type, pretrained, model_cfg):
    if model_type == "native":
        return model_cfg["training_mode"]
    if model_type == "app":
        return "two_stage" if pretrained else "single_stage"
    raise ValueError(f"model_type không hợp lệ: {model_type}")


def train_single_stage(model, train_ds, val_ds, model_cfg):
    optimizer_name = model_cfg.get("optimizer", "adam")
    learning_rate  = model_cfg.get("learning_rate", 0.001)
    epochs         = model_cfg.get("epochs", 20)

    compile_model(model, optimizer_name, learning_rate)

    print("\n===== HUẤN LUYỆN 1 GIAI ĐOẠN =====")
    print(f"Optimizer     : {optimizer_name}")
    print(f"Learning rate : {learning_rate}")
    print(f"Epochs        : {epochs}")

    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=build_callbacks(),
        verbose=1
    )
    return history


def train_two_stage(model, train_ds, val_ds, model_type, model_cfg):
    """
    Stage 1: freeze backbone, train head với LR cao hơn
    Stage 2: unfreeze layer cuối backbone, fine-tune với LR nhỏ
    """
    # -------------------------------------------------
    # Stage 1: train head
    # -------------------------------------------------
    epoch1            = model_cfg["epoch1"]
    optimizer_stage1  = model_cfg["optimizer_stage1"]
    lr_stage1         = model_cfg["learning_rate_stage1"]

    print("\n===== HUẤN LUYỆN GIAI ĐOẠN 1 (train head) =====")
    print(f"Optimizer      : {optimizer_stage1}")
    print(f"Learning rate  : {lr_stage1}")
    print(f"Epochs         : {epoch1}")

    if model_type == "app":
        freeze_backbone_if_possible(model, trainable=False)

    compile_model(model, optimizer_stage1, lr_stage1)

    history1 = model.fit(
        train_ds,
        epochs=epoch1,
        validation_data=val_ds,
        callbacks=build_callbacks(),
        verbose=1
    )

    # -------------------------------------------------
    # Stage 2: fine-tune layer cuối backbone
    # -------------------------------------------------
    epoch2            = model_cfg["epoch2"]
    optimizer_stage2  = model_cfg["optimizer_stage2"]
    lr_stage2         = model_cfg["learning_rate_stage2"]

    print("\n===== HUẤN LUYỆN GIAI ĐOẠN 2 (fine-tune) =====")
    print(f"Optimizer      : {optimizer_stage2}")
    print(f"Learning rate  : {lr_stage2}")
    print(f"Epochs         : {epoch2}")

    if model_type == "app":
        # Chỉ unfreeze ~30 layer cuối, tránh overfit
        freeze_backbone_if_possible(model, trainable=True, fine_tune_from=100)

    compile_model(model, optimizer_stage2, lr_stage2)

    history2 = model.fit(
        train_ds,
        epochs=epoch2,
        validation_data=val_ds,
        callbacks=build_callbacks(),
        verbose=1
    )

    return merge_histories([history1, history2])


def train_model(model, train_ds, val_ds):
    _, _, model_type, pretrained, model_cfg = get_current_model_config()
    training_mode = decide_training_mode(model_type, pretrained, model_cfg)

    print("\n===== THÔNG TIN TRAINING =====")
    print(f"Model type     : {model_type}")
    print(f"Pretrained     : {pretrained}")
    print(f"Training mode  : {training_mode}")

    if training_mode == "single_stage":
        return train_single_stage(model, train_ds, val_ds, model_cfg)
    if training_mode == "two_stage":
        return train_two_stage(model, train_ds, val_ds, model_type, model_cfg)

    raise ValueError(f"training_mode không hợp lệ: {training_mode}")


# =========================================================
# 7. EVALUATE
# =========================================================
def evaluate_model(model, test_ds):
    start_test_time = time.time()
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=1)
    end_test_time = time.time()
    testing_time = end_test_time - start_test_time
    return test_loss, test_accuracy, testing_time


# =========================================================
# 8. MAIN
# =========================================================
def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))

    model_name, model_file, model_type, pretrained, model_cfg = get_current_model_config()

    train_dir, test_dir = get_paths(base_dir)
    check_data_directories(train_dir, test_dir)

    train_ds, val_ds, test_ds, class_names, num_classes = load_datasets(train_dir, test_dir)
    train_ds, val_ds, test_ds = preprocess_datasets(train_ds, val_ds, test_ds, model_type)

    print("\n===== THÔNG TIN DỮ LIỆU =====")
    print("Class names   :", class_names)
    print("Num classes   :", num_classes)
    print("Image size    :", model_cfg["img_size"])
    print("Batch size    :", model_cfg["batch_size"])

    input_shape = get_input_shape()
    model = build_model(input_shape=input_shape, num_classes=num_classes)

    print("\n===== KIẾN TRÚC MÔ HÌNH =====")
    print(f"Model name    : {model_name}")
    print(f"Model file    : {model_file}")
    print(f"Model type    : {model_type}")
    print(f"Pretrained    : {pretrained}")
    model.summary()

    result_dir = create_result_dir(base_dir, model_name, model_type)
    print(f"\nResult dir    : {result_dir}")

    start_train_time = time.time()
    history = train_model(model, train_ds, val_ds)
    end_train_time = time.time()
    training_time = end_train_time - start_train_time

    test_loss, test_accuracy, testing_time = evaluate_model(model, test_ds)

    y_true, y_pred, inference_time = predict_on_dataset(model, test_ds)

    accuracy, precision_macro, recall_macro, f1_macro = compute_metrics(y_true, y_pred)

    if CONFIG["result"]["save_report"]:
        report_path = save_full_report(
            result_dir=result_dir,
            class_names=class_names,
            y_true=y_true,
            y_pred=y_pred,
            model_name=model_name,
            model=model,
            history=history,
            test_loss=test_loss,
            test_accuracy=test_accuracy,
            accuracy=accuracy,
            precision_macro=precision_macro,
            recall_macro=recall_macro,
            f1_macro=f1_macro,
            training_time=training_time,
            testing_time=testing_time,
            inference_time=inference_time
        )
        print(f"\nĐã lưu report tại: {report_path}")

    fig_cm = plot_confusion_matrix(y_true, y_pred, class_names)
    fig_loss, fig_acc = plot_training_history(history)

    if CONFIG["result"]["save_plots"]:
        loss_path, acc_path, cm_path = save_plots(result_dir, fig_loss, fig_acc, fig_cm)
        print(f"Đã lưu loss plot     : {loss_path}")
        print(f"Đã lưu accuracy plot : {acc_path}")
        print(f"Đã lưu confusion mat : {cm_path}")

    plt.show()


if __name__ == "__main__":
    main()