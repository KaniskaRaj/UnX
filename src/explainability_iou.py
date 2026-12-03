import argparse
import os
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torchvision import models, transforms
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from tqdm import tqdm

DISEASES = [
    "Atelectasis", "Cardiomegaly", "Consolidation",
    "Edema", "Effusion", "Pneumonia", "Pneumothorax"
]

def build_model(num_classes=7, dropout_rate=0.2):
    model = models.densenet121(weights=None)
    in_features = model.classifier.in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(in_features, num_classes)
    )
    return model

def box_to_mask(box, img_size=224):
    """Rasterise [x, y, w, h] into a binary mask (rows = y, cols = x)."""
    x, y, w, h = box
    mask = np.zeros((img_size, img_size), dtype=bool)
    x1, y1 = max(0, int(np.floor(x))), max(0, int(np.floor(y)))
    x2, y2 = min(img_size, int(np.ceil(x + w))), min(img_size, int(np.ceil(y + h)))
    mask[y1:y2, x1:x2] = True
    return mask

def compute_iou(heatmap, box, threshold=0.5):
    box_mask = box_to_mask(box, img_size=heatmap.shape[0])
    max_val = heatmap.max()
    if max_val <= 0:
        return 0.0
    cam_mask = heatmap >= (threshold * max_val)
    intersection = np.logical_and(box_mask, cam_mask).sum()
    union = np.logical_or(box_mask, cam_mask).sum()
    return float(intersection / union) if union > 0 else 0.0

def run_unit_tests():
    dummy = np.zeros((224, 224), dtype=np.float32)
    box = [50, 50, 100, 100]

    dummy[50:150, 50:150] = 1.0
    assert np.isclose(compute_iou(dummy, box, 0.5), 1.0), "Unit test failed: identical box != 1.0"

    dummy[:] = 0.0
    dummy[0:40, 0:40] = 1.0
    assert np.isclose(compute_iou(dummy, box, 0.5), 0.0), "Unit test failed: disjoint box != 0.0"
    print("IoU unit tests passed (identical=1.0, disjoint=0.0).")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, default="/content/drive/MyDrive/UnCXR_Dataset/checkpoints/seed10.pt")
    parser.add_argument("--data_dir", type=str, default="/content/drive/MyDrive/UnX/data")
    parser.add_argument("--img_dir", type=str, default="/content/images_224")
    parser.add_argument("--out_dir", type=str, default="/content/drive/MyDrive/UnCXR_Dataset/preds")
    parser.add_argument("--layer", type=str, choices=["denseblock4", "features_last"], default="denseblock4")
    parser.add_argument("--main_threshold", type=float, default=0.5)
    args = parser.parse_args()

    run_unit_tests()

    device = torch.device(
        "cuda" if torch.cuda.is_available()
        else "mps" if torch.backends.mps.is_available()
        else "cpu"
    )
    print(f"Running Grad-CAM on {device} using layer: {args.layer}")

    model = build_model(num_classes=len(DISEASES)).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt)
    model.eval()

    target_layers = [model.features.denseblock4] if args.layer == "denseblock4" else [model.features[-1]]
    cam = GradCAM(model=model, target_layers=target_layers)

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    bbox_df = pd.read_csv(os.path.join(args.data_dir, "bbox_5diseases_224.csv"))
    test_df = pd.read_csv(os.path.join(args.data_dir, "test.csv"))
    test_images = set(test_df["Image Index"].unique())
    bbox_df = bbox_df[bbox_df["Image Index"].isin(test_images)].reset_index(drop=True)

    thresholds = [0.3, 0.5, 0.7]
    rows = []

    for _, row in tqdm(bbox_df.iterrows(), total=len(bbox_df), desc="Grad-CAM IoU"):
        img_name = row["Image Index"]
        disease = row["Finding Label"]
        box = [row["x_224"], row["y_224"], row["w_224"], row["h_224"]]

        img_path = os.path.join(args.img_dir, img_name)
        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path).convert("RGB")
        input_tensor = transform(img).unsqueeze(0).to(device)
        targets = [ClassifierOutputTarget(DISEASES.index(disease))]
        grayscale_cam = cam(input_tensor=input_tensor, targets=targets)[0]

        rec = {"image_id": img_name, "disease": disease}
        for t in thresholds:
            rec[f"iou_{t}"] = compute_iou(grayscale_cam, box, threshold=t)
        rows.append(rec)

    all_df = pd.DataFrame(rows)

    print("\n--- Mean IoU by Threshold ---")
    for t in thresholds:
        print(f"  Threshold {t}: {all_df[f'iou_{t}'].mean():.4f}")

    main_col = f"iou_{args.main_threshold}"
    print(f"\n--- Mean IoU per Disease (threshold={args.main_threshold}) ---")
    print(all_df.groupby("disease")[main_col].agg(["count", "mean", "median", "std"]))

    os.makedirs(args.out_dir, exist_ok=True)
    iou_table = all_df[["image_id", "disease", main_col]].rename(columns={main_col: "iou"})
    out_path = os.path.join(args.out_dir, "iou_table.csv")
    iou_table.to_csv(out_path, index=False)
    print(f"\nSaved {len(iou_table)} rows to {out_path}")

if __name__ == "__main__":
    main()
