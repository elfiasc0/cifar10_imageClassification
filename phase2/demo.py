"""Small Gradio image demo for a saved CIFAR-10 model checkpoint."""
import argparse

import gradio as gr
import torch
from PIL import Image
from torchvision import transforms

from train import CLASSES, make_model
from preprocess import prepare_image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", help="Path to best.pt or checkpoint.pt")
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else
                          "mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = make_model(checkpoint["model_name"]).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()
    preprocess = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(checkpoint.get("mean", (0.4914, 0.4822, 0.4465)),
                             checkpoint.get("std", (0.2470, 0.2435, 0.2616))),
    ])

    def predict(image: Image.Image):
        if image is None:
            return None, {}
        small = prepare_image(image)
        x = preprocess(small).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = model(x).softmax(1)[0].cpu().tolist()
        # Enlarge with nearest-neighbour so the 32x32 pixels stay visible on screen.
        preview = small.resize((256, 256), Image.Resampling.NEAREST)
        return preview, {name: probs[i] for i, name in enumerate(CLASSES)}

    gr.Interface(predict, gr.Image(type="pil"),
                 [gr.Image(label="What the model sees (32×32, enlarged)"), gr.Label(num_top_classes=3)],
                 title="CIFAR-10 image classifier",
                 description="Photos are padded to a square and shrunk to 32×32. The model predicts one of CIFAR-10's 10 classes.").launch(share=True)


if __name__ == "__main__":
    main()
