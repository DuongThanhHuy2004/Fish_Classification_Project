from config import CONFIG

from models.resnet import build_resnet50_native, build_resnet50_app
from models.mobilenet import build_mobilenetv2_native, build_mobilenetv2_app

def get_current_model_config():
    """
    Lấy cấu hình của mô hình hiện tại từ CONFIG.
    """
    model_name = CONFIG["model"]["name"]
    model_file = CONFIG["model"]["file"].lower()
    model_type = CONFIG["model"]["type"].lower()
    pretrained = CONFIG["model"]["pretrained"]

    if model_file not in CONFIG["models"]:
        raise ValueError(f"Không tìm thấy cấu hình cho mô hình: {model_file}")

    model_cfg = CONFIG["models"][model_file]
    return model_name, model_file, model_type, pretrained, model_cfg

def get_image_size():
    """Lấy kích thước ảnh đầu vào theo mô hình hiện tại."""
    _, _, _, _, model_cfg = get_current_model_config()
    return model_cfg["img_size"]

def get_input_shape():
    """Trả về input_shape đầy đủ cho Keras."""
    img_height, img_width = get_image_size()
    return (img_height, img_width, 3)

def get_batch_size():
    """Lấy batch size theo mô hình hiện tại."""
    _, _, _, _, model_cfg = get_current_model_config()
    return model_cfg["batch_size"]

def build_model(input_shape, num_classes):
    """
    Xây dựng mô hình theo cấu hình hiện tại trong config.py.
    """
    model_name, model_file, model_type, pretrained, model_cfg = get_current_model_config()

    trainable_base = model_cfg.get("trainable_base", False)
    alpha = model_cfg.get("alpha", 1.0)

    # ==================================================
    # 1. ResNet50
    # ==================================================
    if model_file == "resnet":
        if model_type == "native":
            return build_resnet50_native(input_shape, num_classes)
        elif model_type == "app":
            return build_resnet50_app(
                input_shape=input_shape,
                num_classes=num_classes,
                pretrained=pretrained,
                trainable_base=trainable_base
            )
        else:
            raise ValueError(f"Kiểu mô hình không hợp lệ cho {model_name}: {model_type}")

    # ==================================================
    # 2. MobileNetV2
    # ==================================================
    if model_file == "mobilenetv2":
        if model_type == "native":
            return build_mobilenetv2_native(
                input_shape=input_shape,
                num_classes=num_classes,
                alpha=alpha
            )
        elif model_type == "app":
            return build_mobilenetv2_app(
                input_shape=input_shape,
                num_classes=num_classes,
                pretrained=pretrained,
                trainable_base=trainable_base,
                alpha=alpha
            )
        else:
            raise ValueError(f"Kiểu mô hình không hợp lệ cho {model_name}: {model_type}")

    raise ValueError(f"Chưa hỗ trợ mô hình: {model_file}")