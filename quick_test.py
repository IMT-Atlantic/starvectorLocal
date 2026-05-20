import torch
import cv2
import numpy as np
import argparse
from pathlib import Path
from models.vectorization_model import EncoderDecoder, UNetVectorizer

def quick_test(model_path, input_tif, output_dir='quick_test', model_type='unet', img_size=256):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading model from {model_path}...")
    if model_type == 'unet':
        model = UNetVectorizer(input_channels=3, output_channels=3).to(device)
    else:
        model = EncoderDecoder(input_channels=3, output_channels=3).to(device)
    
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Processing {input_tif}...")
    img = cv2.imread(str(input_tif))
    if img is None:
        print(f"Error: Cannot read {input_tif}")
        return
    
    original_size = (img.shape[1], img.shape[0])
    img_resized = cv2.resize(img, (img_size, img_size))
    
    img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
    img_tensor = img_tensor.unsqueeze(0).to(device)
    
    with torch.no_grad():
        output = model(img_tensor)
    
    output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
    output = (output * 255).clip(0, 255).astype(np.uint8)
    output_resized = cv2.resize(output, original_size)
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    output_img_path = output_path / f"{input_tif.stem}_predicted.png"
    cv2.imwrite(str(output_img_path), output_resized)
    
    print(f"Saved prediction to {output_img_path}")
    
    gray = cv2.cvtColor(output_resized, cv2.COLOR_RGB2GRAY)
    _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)
    
    edges_path = output_path / f"{input_tif.stem}_edges.png"
    cv2.imwrite(str(edges_path), binary)
    print(f"Saved edges to {edges_path}")
    
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    contour_img = output_resized.copy()
    cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
    
    contour_path = output_path / f"{input_tif.stem}_contours.png"
    cv2.imwrite(str(contour_path), contour_img)
    print(f"Saved contours to {contour_path}")
    
    print(f"\nStatistics:")
    print(f"  Number of contours: {len(contours)}")
    print(f"  Image size: {original_size}")
    print(f"  Output directory: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Quick test trained model')
    parser.add_argument('--model', type=str, default='checkpoints/best_model.pth.tar',
                       help='Path to model checkpoint')
    parser.add_argument('--input', type=str, default='trainData/3.3-1.tif',
                       help='Input TIF file')
    parser.add_argument('--output', type=str, default='quick_test',
                       help='Output directory')
    parser.add_argument('--model-type', type=str, default='unet',
                       choices=['unet', 'encoder_decoder'], help='Model type')
    parser.add_argument('--img-size', type=int, default=256,
                       help='Input image size')
    
    args = parser.parse_args()
    
    quick_test(
        model_path=args.model,
        input_tif=Path(args.input),
        output_dir=args.output,
        model_type=args.model_type,
        img_size=args.img_size
    )
