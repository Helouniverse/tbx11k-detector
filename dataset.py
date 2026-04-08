import os
import ast
import pandas as pd
import numpy as np
import cv2
import torch
from torch.utils.data import Dataset
from torchvision import transforms
from PIL import Image

class Tbx11kDataset(Dataset):
    def __init__(self, csv_file, img_dir, split='train', transform=None, mask_size=(512, 512)):
        """
        Args:
            csv_file (string): Path to the csv file with annotations.
            img_dir (string): Directory with all the images.
            split (string): 'train' or 'test'.
            transform (callable, optional): Optional transform to be applied on an image.
            mask_size (tuple): Target size for the binary attention mask.
        """
        self.df = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.split = split
        self.transform = transform
        self.mask_size = mask_size
        
        # Filter by split (train/test)
        self.df = self.df[self.df['source'] == self.split]
        
        # Group by fname because some images have multiple bounding boxes
        self.grouped_df = self.df.groupby('fname').agg({
            'bbox': list,
            'target': 'first',     # 'tb' or 'no_tb'
            'tb_type': 'first',    # 'active_tb', 'latent_tb', 'none'
            'image_height': 'first',
            'image_width': 'first'
        }).reset_index()

    def __len__(self):
        return len(self.grouped_df)

    def __getitem__(self, idx):
        row = self.grouped_df.iloc[idx]
        img_name = row['fname']
        img_path = os.path.join(self.img_dir, img_name)
        
        # Check if file exists, if not, it might be in 'test' subdir based on earlier listing
        if not os.path.exists(img_path) and self.split == 'test':
             img_path = os.path.join(os.path.dirname(self.img_dir), 'test', img_name)
             
        # Read image safely
        try:
            image = Image.open(img_path).convert('RGB')
        except Exception as e:
            print(f"\nWarning: Error loading image {img_path} ({e}). Skipping...")
            return self.__getitem__((idx + 1) % len(self))
        orig_w, orig_h = image.size
        
        # Generate classification label (1 for TB, 0 for Non-TB)
        label = 1 if row['target'] == 'tb' else 0
        
        # Generate attention mask
        mask = np.zeros((self.mask_size[1], self.mask_size[0]), dtype=np.float32)
        
        bboxes = row['bbox']
        # If 'none' is in the list, there are no boxes
        if bboxes[0] != 'none' and bboxes[0] is not np.nan:
            for bbox_str in bboxes:
                try:
                    # Convert string dict to actual dict
                    # Example: "{'xmin': 381.8, 'ymin': 126.8, 'width': 40.2, 'height': 44.5}"
                    box_dict = ast.literal_eval(bbox_str)
                    xmin = float(box_dict['xmin'])
                    ymin = float(box_dict['ymin'])
                    width = float(box_dict['width'])
                    height = float(box_dict['height'])
                    
                    # Scale coordinates if image is resized (here images are already 512x512 usually, but just in case)
                    scale_w = self.mask_size[0] / row['image_width']
                    scale_h = self.mask_size[1] / row['image_height']
                    
                    x1 = int(xmin * scale_w)
                    y1 = int(ymin * scale_h)
                    x2 = int((xmin + width) * scale_w)
                    y2 = int((ymin + height) * scale_h)
                    
                    # Ensure within bounds
                    x1 = max(0, min(x1, self.mask_size[0]-1))
                    y1 = max(0, min(y1, self.mask_size[1]-1))
                    x2 = max(0, min(x2, self.mask_size[0]-1))
                    y2 = max(0, min(y2, self.mask_size[1]-1))
                    
                    # Fill mask with 1s in the bounding box area
                    mask[y1:y2, x1:x2] = 1.0
                except Exception as e:
                    print(f"Error parsing bbox {bbox_str} for image {img_name}: {e}")
                    
        # Convert mask to tensor
        mask = torch.tensor(mask, dtype=torch.float32).unsqueeze(0) # Shape: [1, H, W]
        
        if self.transform:
            image = self.transform(image)
        else:
            # Default fallback transform
            to_tensor = transforms.ToTensor()
            image = to_tensor(image)
            
        return image, torch.tensor(label, dtype=torch.float32), mask

# --- Quick Test Block ---
if __name__ == '__main__':
    csv_path = 'data.csv'
    img_dir = 'images'
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)), # DeiT standard input size
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    
    try:
        dataset = Tbx11kDataset(csv_file=csv_path, img_dir=img_dir, split='train', transform=transform, mask_size=(14, 14)) # DeiT-Base patch grid is 14x14
        print(f"Dataset length: {len(dataset)}")
        img, label, mask = dataset[0]
        print(f"Image shape: {img.shape}")
        print(f"Label: {label}")
        print(f"Mask shape: {mask.shape}")
        print("Dataset setup successful!")
    except Exception as e:
        print(f"Dataset load failed: {e}")
