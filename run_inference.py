import os
import sys
import glob
import time
import argparse
from tqdm import tqdm
import torch
import torch.nn.functional as F
import cv2
import numpy as np

# Suppress warnings
import warnings
warnings.filterwarnings('ignore')

# Add repo to python path
repo_path = os.path.join(os.path.dirname(__file__), 'repo')
sys.path.insert(0, repo_path)
sys.path.insert(0, os.path.join(repo_path, 'Enhancement'))

from basicsr.models import create_model
from basicsr.utils.options import parse
import utils

def main():
    parser = argparse.ArgumentParser(description='Retinexformer Standalone Inference')
    parser.add_argument('--input', type=str, required=True, help='Path to input image or folder')
    parser.add_argument('--output', type=str, required=True, help='Path to output folder')
    parser.add_argument('--opt', type=str, default=os.path.join(repo_path, 'Options', 'RetinexFormer_LOL_v1.yml'), help='Path to option YAML file')
    parser.add_argument('--weights', type=str, default=os.path.join(os.path.dirname(__file__), 'pretrained_weights', 'LOL_v1.pth'), help='Path to model weights')
    args = parser.parse_args()

    # Determine device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"GPU: {'Available' if torch.cuda.is_available() else 'Not Available'}")
    print(f"Device: {device}")

    # Load options and model
    opt = parse(args.opt, is_train=False)
    opt['dist'] = False
    model = create_model(opt).net_g
    print("Model Loaded")

    # Load weights strictly
    checkpoint = torch.load(args.weights, map_location='cpu')
    params = checkpoint['params']
    
    if 'module.' in list(params.keys())[0] and not isinstance(model, torch.nn.DataParallel):
        params = {k.replace('module.', ''): v for k, v in params.items()}
    elif 'module.' not in list(params.keys())[0] and isinstance(model, torch.nn.DataParallel):
        params = {'module.' + k: v for k, v in params.items()}

    model.load_state_dict(params, strict=True)
    model = model.to(device)
    model.eval()
    print("Weights Loaded")

    # Prepare inputs
    if os.path.isfile(args.input):
        inputs = [args.input]
    else:
        exts = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tif', '*.tiff')
        inputs = []
        for ext in exts:
            inputs.extend(glob.glob(os.path.join(args.input, ext)))
            inputs.extend(glob.glob(os.path.join(args.input, ext.upper())))

    if not inputs:
        print(f"No valid images found in {args.input}")
        return

    os.makedirs(args.output, exist_ok=True)
    
    factor = 4
    
    with torch.no_grad():
        for i, img_path in enumerate(inputs):
            print(f"\nCurrent image: {os.path.basename(img_path)} ({i+1}/{len(inputs)})")
            start_time = time.time()
            
            # Read and format image
            img = np.float32(utils.load_img(img_path)) / 255.
            img = torch.from_numpy(img).permute(2, 0, 1).unsqueeze(0).to(device)
            
            # Pad image
            b, c, h, w = img.shape
            H, W = ((h + factor) // factor) * factor, ((w + factor) // factor) * factor
            padh = H - h if h % factor != 0 else 0
            padw = W - w if w % factor != 0 else 0
            img = F.pad(img, (0, padw, 0, padh), 'reflect')
            
            # Inference
            restored = model(img)
            
            # Unpad image
            restored = restored[:, :, :h, :w]
            
            # Process output
            restored = torch.clamp(restored, 0, 1).cpu().permute(0, 2, 3, 1).squeeze(0).numpy()
            restored = (restored * 255.0).round().astype(np.uint8)
            
            # Save
            output_path = os.path.join(args.output, os.path.basename(img_path))
            utils.save_img(output_path, restored)
            
            end_time = time.time()
            print(f"Processing time: {end_time - start_time:.2f} seconds")
            print(f"Output path: {output_path}")

if __name__ == '__main__':
    main()
