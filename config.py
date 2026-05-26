CONFIG = {
    # --------------------------------------------------
    # 1. Cấu hình dữ liệu chung
    # --------------------------------------------------
    "dataset": {
        "root_dir": "dataset",
        "train_dir": "train",
        "test_dir": "test",
        "val_split": 0.2,
        "seed": 123
    },

    # -------------------------
    # 2. Chọn mô hình đang chạy
    # -------------------------
    "model": {
        "name": "resnet",
        "file": "resnet",
        "type": "app",
        "pretrained": True
    },

    # -------------------------------
    # 3. Cấu hình riêng cho 2 mô hình
    # -------------------------------
    "models": {
        "resnet": {
            "display_name": "ResNet50",
            "img_size": (224, 224),
            "batch_size": 32,
            "training_mode": "two_stage",
            "epochs": 20,
            "optimizer": "adam",
            "learning_rate": 0.001,
            "epoch1": 15,
            "epoch2": 10,
            "optimizer_stage1": "adam",
            "optimizer_stage2": "adam",
            "learning_rate_stage1": 0.001,
            "learning_rate_stage2": 0.0001,
            "trainable_base": False,
            "alpha": 1.0
        },

        "mobilenetv2": {
            "display_name": "MobileNetV2",
            "img_size": (224, 224),
            "batch_size": 32,
            "training_mode": "two_stage",
            "epochs": 20,
            "optimizer": "adam",
            "learning_rate": 0.001,
            "epoch1": 15,
            "epoch2": 10,
            "optimizer_stage1": "adam",
            "optimizer_stage2": "adam",
            "learning_rate_stage1": 0.001,
            "learning_rate_stage2": 0.0001,
            "trainable_base": False,
            "alpha": 1.0
        }
    },

    # --------------------------------------------------
    # 4. Loss chung
    # --------------------------------------------------
    "loss": "sparse_categorical_crossentropy",

    # --------------------------------------------------
    # 5. Lưu kết quả
    # --------------------------------------------------
    "result": {
        "root_dir": "results",
        "save_plots": True,
        "save_report": True
    }
}