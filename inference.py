import os
import argparse
import ast
import random
import pandas as pd
import torch
import torch.nn.functional as F
import numpy as np
import cv2
from PIL import Image
from torchvision import transforms
from model import AttentionGuidedDeiT

def run_inference(args):
    device = torch.device('cuda' if torch.cuda.is_available() else ('mps' if torch.backends.mps.is_available() else 'cpu'))
    
    # 1. Resolve paths if using an experiment directory
    if args.exp_dir:
        args.ckpt = os.path.join(args.exp_dir, 'best_model.pth')
        # Create the subfolder inside the experiment directory
        args.out_dir = os.path.join(args.exp_dir, 'inference_visuals')
    else:
        args.out_dir = args.out_dir or '.'

    os.makedirs(args.out_dir, exist_ok=True)
    
    # Transform Image Setup
    transform = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    # Load Model Once
    print(f"Loading Model Checkpoint from {args.ckpt}...")
    model = AttentionGuidedDeiT(make_hybrid=True, num_classes=1)
    if os.path.exists(args.ckpt):
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
    else:
        print(f"Warning: Checkpoint '{args.ckpt}' not found. Using untrained weights.")
    
    model.to(device)
    model.eval()
    
    # Load ground truth metadata
    df = pd.read_csv(os.path.join(args.data_dir, 'data.csv'))
    test_df = df[df['source'] == 'val']
    
    selected_rows = []
    if args.image_name:
        row = test_df[test_df['fname'] == args.image_name]
        if len(row) == 0:
            raise ValueError(f"Image {args.image_name} not found in the 'val' split of data.csv")
        selected_rows.append(row.iloc[0])
    else:
        print("Selecting 5 mixed patient cases (3 TB, 2 Healthy) for evaluation...")
        tb_df = test_df[test_df['target'] == 'tb']
        healthy_df = test_df[test_df['target'] == 'no_tb']
        
        sample_tb = min(3, len(tb_df))
        sample_healthy = min(2, len(healthy_df))
        
        subset_tb = tb_df.sample(n=sample_tb)
        subset_healthy = healthy_df.sample(n=sample_healthy)
        
        mixed_df = pd.concat([subset_tb, subset_healthy]).sample(frac=1).reset_index(drop=True)
        for _, row in mixed_df.iterrows():
            selected_rows.append(row)
            
    # Iterate through selected images
    for idx, row in enumerate(selected_rows):
        img_name = row['fname']
        print(f"\n======================================")
        print(f"Evaluating Image {idx+1}/{len(selected_rows)}: {img_name}")
        
        gt_label = 1 if row['target'] == 'tb' else 0
        gt_bboxes_str = row['bbox'] if 'bbox' in row else "['none']"
        
        if isinstance(gt_bboxes_str, str):
            if gt_bboxes_str.lower() in ['none', 'nan', "['none']", "[]"]:
                gt_bboxes = []
            else:
                try:
                    gt_bboxes = ast.literal_eval(gt_bboxes_str)
                    if isinstance(gt_bboxes, dict):
                        gt_bboxes = [gt_bboxes] 
                except:
                    gt_bboxes = []
        else:
            if isinstance(gt_bboxes_str, dict):
                gt_bboxes = [gt_bboxes_str]
            elif hasattr(gt_bboxes_str, '__iter__') and not isinstance(gt_bboxes_str, str):
                gt_bboxes = list(gt_bboxes_str)
            else:
                gt_bboxes = []
            
        # Load Image
        img_path = os.path.join(args.data_dir, 'images', img_name)
        if not os.path.exists(img_path):
            img_path = os.path.join(args.data_dir, 'test', img_name)
            
        orig_img = cv2.imread(img_path)
        if orig_img is None:
            print(f"Could not read image at {img_path}. Skipping.")
            continue
            
        orig_h, orig_w = orig_img.shape[:2]
        
        # Forward pass
        pil_img = Image.fromarray(cv2.cvtColor(orig_img, cv2.COLOR_BGR2RGB))
        img_tensor = transform(pil_img).unsqueeze(0).to(device)
        
        with torch.no_grad():
            logits, attn_map = model(img_tensor)
            prob = torch.sigmoid(logits).item()
            
        pred_label = 1 if prob > args.threshold_cls else 0
        is_correct = (pred_label == gt_label)
        
        pred_str = "Tuberculosis" if pred_label == 1 else "Healthy"
        gt_str = "Tuberculosis" if gt_label == 1 else "Healthy"
        
        print(f"Ground Truth: {gt_str}")
        print(f"Model Predict: {pred_str} (Conf: {prob*100:.1f}%) -> {'CORRECT ✅' if is_correct else 'INCORRECT ❌'}")
        
        # Visualizations
        # 1. Ground Truth (Green)
        if gt_bboxes: 
            for bbox_str in gt_bboxes:
                if isinstance(bbox_str, str) and '{' in bbox_str:
                    box_dict = ast.literal_eval(bbox_str)
                elif isinstance(bbox_str, dict):
                    box_dict = bbox_str
                else:
                    continue
                    
                xmin = int(float(box_dict['xmin']))
                ymin = int(float(box_dict['ymin']))
                w = int(float(box_dict['width']))
                h = int(float(box_dict['height']))
                
                cv2.rectangle(orig_img, (xmin, ymin), (xmin+w, ymin+h), (0, 255, 0), 3)
                cv2.putText(orig_img, "Ground Truth", (xmin, max(10, ymin-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
        # 2. Predicted Bounding Box (Red)
        if pred_label == 1 or args.always_draw:
            attn_map = attn_map.unsqueeze(1) 
            attn_upsampled = F.interpolate(attn_map, size=(orig_h, orig_w), mode='bilinear', align_corners=False)
            attn_np = attn_upsampled.squeeze().cpu().numpy()
            
            attn_np = (attn_np - attn_np.min()) / (attn_np.max() - attn_np.min() + 1e-8)
            attn_np = (attn_np * 255).astype(np.uint8)
            
            _, binary_mask = cv2.threshold(attn_np, int(255 * args.threshold_attn), 255, cv2.THRESH_BINARY)
            contours, _ = cv2.findContours(binary_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            if contours:
                for contour in contours:
                    if cv2.contourArea(contour) > 50:
                        x, y, w, h = cv2.boundingRect(contour)
                        cv2.rectangle(orig_img, (x, y), (x+w, y+h), (0, 0, 255), 4) 
                        cv2.putText(orig_img, f"AI Pred", (x, min(orig_h-10, y+h+25)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # Status Bar
        status_color = (0, 255, 0) if is_correct else (0, 0, 255)
        cv2.putText(orig_img, f"Pred: {pred_str} | Correct: {is_correct}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_color, 2)

        # Save specific image output inside the experiment directory
        save_path = os.path.join(args.out_dir, f"test_val_{img_name}")
        cv2.imwrite(save_path, orig_img)
        print(f"Saved: {save_path}")

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Test Inference with Ground Truth comparision")
    parser.add_argument('--exp_dir', type=str, default=None, help="Experiment directory containing config and best_model.pth. Supercedes ckpt/output paths.")
    parser.add_argument('--data_dir', type=str, default='.', help="Directory with data.csv and images")
    parser.add_argument('--image_name', type=str, default=None, help="Explicit image filename. If empty, runs 5 mixed random.")
    parser.add_argument('--ckpt', type=str, default="models/best_model.pth", help="Path to best saved model (ignored if --exp_dir provides)")
    parser.add_argument('--out_dir', type=str, default="inference_output", help="Folder to save visual output (ignored if --exp_dir heavily manages it)")
    parser.add_argument('--img_size', type=int, default=224, help="Model input size")
    parser.add_argument('--threshold_cls', type=float, default=0.5, help="Classification cutoff")
    parser.add_argument('--threshold_attn', type=float, default=0.5, help="Heatmap cutoff for bounding box outline (0.0 to 1.0)")
    parser.add_argument('--always_draw', action='store_true', help="Outline attention even if Healthy")
    args = parser.parse_args()
    
    run_inference(args)
