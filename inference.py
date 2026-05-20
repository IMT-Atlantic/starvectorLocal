import torch
import torch.nn as nn
import cv2
import numpy as np
import argparse
from pathlib import Path
from tqdm import tqdm
import svgwrite

from models.vectorization_model import EncoderDecoder, ResNetVectorizer, UNetVectorizer

class VectorizationInference:
    def __init__(self, model_path, model_type='encoder_decoder', device=None):
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        
        if model_type == 'encoder_decoder':
            self.model = EncoderDecoder(input_channels=3, output_channels=3)
        elif model_type == 'resnet':
            self.model = ResNetVectorizer(pretrained=False)
        elif model_type == 'unet':
            self.model = UNetVectorizer(input_channels=3, output_channels=3)
        else:
            raise ValueError(f"Unknown model type: {model_type}")
        
        checkpoint = torch.load(model_path, map_location=device, weights_only=False)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.to(device)
        self.model.eval()
        
        print(f"Loaded model from {model_path}")
    
    def preprocess_image(self, img_path, img_size=512):
        img = cv2.imread(str(img_path))
        if img is None:
            raise ValueError(f"Cannot read image: {img_path}")
        
        if len(img.shape) == 2 or img.shape[2] == 1:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        
        original_size = (img.shape[1], img.shape[0])
        img_resized = cv2.resize(img, (img_size, img_size))
        img_tensor = torch.from_numpy(img_resized).permute(2, 0, 1).float() / 255.0
        img_tensor = img_tensor.unsqueeze(0).to(self.device)
        
        return img_tensor, original_size
    
    def predict(self, img_path, img_size=512):
        img_tensor, original_size = self.preprocess_image(img_path, img_size)
        
        with torch.no_grad():
            output = self.model(img_tensor)
        
        output = output.squeeze(0).permute(1, 2, 0).cpu().numpy()
        output = (output * 255).clip(0, 255).astype(np.uint8)
        output_resized = cv2.resize(output, original_size)
        
        return output_resized
    
    def edges_to_svg(self, edge_image, output_path, scale=1.0):
        if len(edge_image.shape) == 3:
            gray = cv2.cvtColor(edge_image, cv2.COLOR_RGB2GRAY)
        else:
            gray = edge_image
        
        _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY)
        
        height, width = binary.shape
        dwg = svgwrite.Drawing(output_path, size=(f"{width*scale}px", f"{height*scale}px"))
        
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        for contour in contours:
            if len(contour) > 2:
                path_data = []
                for i, point in enumerate(contour):
                    x, y = point[0]
                    x *= scale
                    y *= scale
                    if i == 0:
                        path_data.append(f"M {x:.2f} {y:.2f}")
                    else:
                        path_data.append(f"L {x:.2f} {y:.2f}")
                if len(path_data) > 1:
                    path_data.append("Z")
                    dwg.add(dwg.path(d=" ".join(path_data), fill='none', stroke='black', stroke_width='1'))
        
        dwg.save()
        print(f"Saved SVG to {output_path}")
    
    def convert_batch(self, input_dir, output_dir, img_size=512):
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        tif_files = list(input_path.glob("*.tif")) + list(input_path.glob("*.tiff"))
        
        for tif_file in tqdm(tif_files, desc="Converting"):
            try:
                output_img = self.predict(str(tif_file), img_size=img_size)
                
                output_img_path = output_path / f"{tif_file.stem}_vectorized.png"
                cv2.imwrite(str(output_img_path), output_img)
                
                output_svg_path = output_path / f"{tif_file.stem}_vectorized.svg"
                self.edges_to_svg(output_img, str(output_svg_path))
                
                print(f"Converted {tif_file.name}")
            except Exception as e:
                print(f"Error processing {tif_file.name}: {e}")

def main():
    parser = argparse.ArgumentParser(description='Convert TIF to SVG using trained model')
    parser.add_argument('--model', type=str, required=True, help='Path to trained model checkpoint')
    parser.add_argument('--input', type=str, default='trainData', help='Input directory with TIF files')
    parser.add_argument('--output', type=str, default='output_vectorized', help='Output directory')
    parser.add_argument('--img-size', type=int, default=512, help='Input image size for model')
    parser.add_argument('--model-type', type=str, default='encoder_decoder', 
                       choices=['encoder_decoder', 'resnet', 'unet'], help='Model architecture')
    
    args = parser.parse_args()
    
    inference = VectorizationInference(
        model_path=args.model,
        model_type=args.model_type
    )
    
    inference.convert_batch(args.input, args.output, img_size=args.img_size)
    
    print("\nBatch conversion completed!")

if __name__ == "__main__":
    main()
