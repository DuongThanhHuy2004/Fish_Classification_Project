import os
import time
from datetime import datetime

import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)


def create_result_dir(base_dir, model_name, model_type):
    """
    Tạo thư mục lưu kết quả theo tên mô hình, kiểu mô hình và thời gian chạy.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

    result_dir = os.path.join(
        base_dir,
        "results",
        model_name,
        model_type,
        timestamp
    )

    os.makedirs(result_dir, exist_ok=True)
    return result_dir


def compute_metrics(y_true, y_pred):
    """
    Tính các độ đo đánh giá cơ bản.
    """
    accuracy = accuracy_score(y_true, y_pred)
    precision_macro = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall_macro = recall_score(y_true, y_pred, average="macro", zero_division=0)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)

    return accuracy, precision_macro, recall_macro, f1_macro


def get_model_summary_values(model, training_time, testing_time, inference_time, num_test_samples):
    """
    Tính các thông tin tổng hợp của mô hình.
    """
    total_params = model.count_params()
    params_million = total_params / 1e6
    total_time = training_time + inference_time

    avg_inference_time_per_sample = (
        inference_time / num_test_samples if num_test_samples > 0 else 0.0
    )

    return {
        "total_params": total_params,
        "params_million": params_million,
        "training_time": training_time,
        "testing_time": testing_time,
        "inference_time": inference_time,
        "total_time": total_time,
        "avg_inference_time_per_sample": avg_inference_time_per_sample
    }


def predict_on_dataset(model, test_ds):
    """
    Dự đoán trên toàn bộ tập test.
    """
    y_true = []
    y_pred = []

    start_infer_time = time.time()

    for X_batch, y_batch in test_ds:
        y_prob_batch = model.predict(X_batch, verbose=0)
        y_pred_batch = np.argmax(y_prob_batch, axis=1)

        y_true.extend(y_batch.numpy())
        y_pred.extend(y_pred_batch)

    end_infer_time = time.time()
    inference_time = end_infer_time - start_infer_time

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    return y_true, y_pred, inference_time


def save_full_report(
    result_dir,
    class_names,
    y_true,
    y_pred,
    model_name,
    model,
    history,
    test_loss,
    test_accuracy,
    accuracy,
    precision_macro,
    recall_macro,
    f1_macro,
    training_time,
    testing_time,
    inference_time
):
    """
    Lưu báo cáo đầy đủ theo phong cách file LeNet.py.
    """
    file_path = os.path.join(result_dir, "report.txt")

    summary = get_model_summary_values(
        model=model,
        training_time=training_time,
        testing_time=testing_time,
        inference_time=inference_time,
        num_test_samples=len(y_true)
    )

    best_epoch = None
    if "val_loss" in history.history and len(history.history["val_loss"]) > 0:
        best_epoch = int(np.argmin(history.history["val_loss"]) + 1)

    class_report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0
    )

    with open(file_path, "w", encoding="utf-8") as f:
        # =========================
        # 1. Thông tin lớp
        # =========================
        f.write(f"Class names: {class_names}\n")
        f.write(f"Number of classes: {len(class_names)}\n\n")

        # =========================
        # 2. Kiến trúc mô hình
        # =========================
        f.write("===== MODEL SUMMARY =====\n")
        model.summary(print_fn=lambda x: f.write(x + "\n"))

        # =========================
        # 3. Kết quả evaluate
        # =========================
        f.write("\n===== KẾT QUẢ EVALUATE =====\n")
        f.write(f"Test loss     : {test_loss:.4f}\n")
        f.write(f"Test accuracy : {test_accuracy * 100:.2f}%\n")

        if best_epoch is not None:
            f.write(f"Epoch có val_loss nhỏ nhất: {best_epoch}\n")

        # =========================
        # 4. Các chỉ số đánh giá
        # =========================
        f.write("\n===== KẾT QUẢ ĐÁNH GIÁ (MACRO) =====\n")
        f.write(f"Accuracy        : {accuracy * 100:.2f}%\n")
        f.write(f"Precision_macro : {precision_macro * 100:.2f}%\n")
        f.write(f"Recall_macro    : {recall_macro * 100:.2f}%\n")
        f.write(f"F1_macro        : {f1_macro * 100:.2f}%\n")

        # =========================
        # 5. Báo cáo từng lớp
        # =========================
        f.write("\n===== BÁO CÁO CHI TIẾT TỪNG LỚP =====\n")
        f.write(class_report + "\n")

        # =========================
        # 6. Chi phí tính toán
        # =========================
        f.write("\n===== CHI PHÍ TÍNH TOÁN =====\n")
        f.write(f"Tổng số tham số                 : {summary['total_params']:,}\n")
        f.write(f"Số tham số (triệu)             : {summary['params_million']:.4f} M\n")
        f.write(f"Thời gian huấn luyện           : {summary['training_time']:.4f} giây\n")
        f.write(f"Thời gian evaluate             : {summary['testing_time']:.4f} giây\n")
        f.write(f"Thời gian suy luận test set    : {summary['inference_time']:.4f} giây\n")
        f.write(f"Tổng thời gian (train+infer)   : {summary['total_time']:.4f} giây\n")
        f.write(f"Thời gian suy luận / mẫu       : {summary['avg_inference_time_per_sample']:.6f} giây/mẫu\n")

        # =========================
        # 7. Bảng kết quả tổng hợp
        # =========================
        f.write("\n===== BẢNG KẾT QUẢ =====\n")
        f.write(
            f"{'Mô hình':<20}"
            f"{'Accuracy (%)':<15}"
            f"{'Precision (%)':<18}"
            f"{'Recall (%)':<15}"
            f"{'F1_macro (%)':<15}"
            f"{'Params (M)':<15}"
            f"{'Time (s)':<12}\n"
        )
        f.write("-" * 110 + "\n")
        f.write(
            f"{model_name:<20}"
            f"{accuracy * 100:<15.2f}"
            f"{precision_macro * 100:<18.2f}"
            f"{recall_macro * 100:<15.2f}"
            f"{f1_macro * 100:<15.2f}"
            f"{summary['params_million']:<15.4f}"
            f"{summary['total_time']:<12.2f}\n"
        )

    return file_path


def plot_training_history(history):
    """
    Vẽ đồ thị loss và accuracy theo epoch.
    """
    fig_loss = plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], "-b^", label="Training loss")
    plt.plot(history.history["val_loss"], "-rv", label="Validation loss")
    plt.ylabel("Loss", fontsize=14)
    plt.xlabel("Epochs", fontsize=14)
    plt.legend(loc="upper right")
    plt.title("Convergence Process: Training Loss vs Validation Loss")
    plt.grid(True)
    plt.tight_layout()

    fig_acc = plt.figure(figsize=(8, 5))
    plt.plot(history.history["accuracy"], "-b>", label="Training accuracy")
    plt.plot(history.history["val_accuracy"], "-r<", label="Validation accuracy")
    plt.ylabel("Accuracy", fontsize=14)
    plt.xlabel("Epochs", fontsize=14)
    plt.legend(loc="upper left")
    plt.title("Convergence Process: Training Accuracy vs Validation Accuracy")
    plt.grid(True)
    plt.tight_layout()

    return fig_loss, fig_acc


def plot_confusion_matrix(y_true, y_pred, class_names):
    """
    Vẽ ma trận nhầm lẫn.
    """
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(10, 8))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(
        cmap="Blues",
        xticks_rotation=45,
        values_format="d",
        ax=ax,
        colorbar=False
    )

    plt.title("Confusion Matrix")
    plt.tight_layout()

    return fig


def save_plots(result_dir, fig_loss, fig_acc, fig_cm):
    """
    Lưu các hình kết quả vào thư mục kết quả.
    """
    loss_path = os.path.join(result_dir, "loss.png")
    acc_path = os.path.join(result_dir, "accuracy.png")
    cm_path = os.path.join(result_dir, "confusion_matrix.png")

    fig_loss.savefig(loss_path, dpi=300, bbox_inches="tight")
    fig_acc.savefig(acc_path, dpi=300, bbox_inches="tight")
    fig_cm.savefig(cm_path, dpi=300, bbox_inches="tight")

    return loss_path, acc_path, cm_path