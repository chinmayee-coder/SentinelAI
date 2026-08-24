import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0


NUM_CLASSES = 10


def create_model():
    model = efficientnet_b0(weights=None)

    model.classifier[1] = nn.Linear(
        model.classifier[1].in_features,
        NUM_CLASSES
    )

    return model


def load_model(model_path):
    model = create_model()

    checkpoint = torch.load(
        model_path,
        map_location="cpu"
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model
