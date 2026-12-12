import timm


def build_student():
    """Construct the shared timm ViT-Tiny with a fresh 100-class head."""
    return timm.create_model("vit_tiny_patch16_224", pretrained=False, num_classes=100)
