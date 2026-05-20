import cv2
import numpy as np
from skimage import io
import svgwrite
from svgwrite import cm, mm
import os

class TifToSvgConverter:
    def __init__(self, output_dir='output'):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def load_tif(self, tif_path):
        img = io.imread(tif_path)
        if img.ndim == 3 and img.shape[-1] == 3:
            img = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        elif img.ndim == 2:
            pass
        else:
            img = img[:, :, 0]
        return img
    
    def preprocess_image(self, img):
        blurred = cv2.GaussianBlur(img, (5, 5), 0)
        return blurred
    
    def extract_edges(self, img, low_threshold=50, high_threshold=150):
        edges = cv2.Canny(img, low_threshold, high_threshold)
        return edges
    
    def edge_to_paths(self, edges, scale=1.0):
        paths = []
        contours, _ = cv2.findContours(edges.copy(), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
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
                    paths.append(" ".join(path_data))
        return paths
    
    def detect_lines(self, edges, threshold=50, min_line_length=10, max_line_gap=5):
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=threshold,
                               minLineLength=min_line_length, maxLineGap=max_line_gap)
        return lines
    
    def lines_to_segments(self, lines, scale=1.0):
        segments = []
        if lines is not None:
            for line in lines:
                x1, y1, x2, y2 = line[0]
                segments.append((x1*scale, y1*scale, x2*scale, y2*scale))
        return segments
    
    def detect_rectangles(self, edges):
        contours, _ = cv2.findContours(edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        rectangles = []
        
        for contour in contours:
            perimeter = cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
            
            if len(approx) == 4 and cv2.isContourConvex(approx):
                rect = cv2.boundingRect(approx)
                x, y, w, h = rect
                if w > 5 and h > 5:
                    rectangles.append((x, y, w, h))
        return rectangles
    
    def convert(self, tif_path, output_filename=None, edge_thresholds=(50, 150), scale=1.0):
        print(f"Processing {tif_path}...")
        
        img = self.load_tif(tif_path)
        blurred = self.preprocess_image(img)
        edges = self.extract_edges(blurred, edge_thresholds[0], edge_thresholds[1])
        
        height, width = edges.shape
        
        if output_filename is None:
            base_name = os.path.splitext(os.path.basename(tif_path))[0]
            output_filename = f"{base_name}_converted.svg"
        
        output_path = os.path.join(self.output_dir, output_filename)
        
        dwg = svgwrite.Drawing(output_path, size=(f"{width*scale}px", f"{height*scale}px"))
        
        paths = self.edge_to_paths(edges, scale)
        for path_data in paths:
            dwg.add(dwg.path(d=path_data, fill='none', stroke='black', stroke_width='1'))
        
        lines = self.detect_lines(edges)
        segments = self.lines_to_segments(lines, scale)
        for x1, y1, x2, y2 in segments:
            dwg.add(dwg.line(start=(x1, y1), end=(x2, y2), stroke='black', stroke_width='1'))
        
        rectangles = self.detect_rectangles(edges)
        for x, y, w, h in rectangles:
            dwg.add(dwg.rect(insert=(x*scale, y*scale), size=(w*scale, h*scale),
                           fill='none', stroke='blue', stroke_width='1'))
        
        dwg.save()
        print(f"Saved to {output_path}")
        return output_path

    def convert_all(self, input_dir='trainData', pattern='*.tif'):
        import glob
        tif_files = glob.glob(os.path.join(input_dir, pattern))
        
        for tif_path in tif_files:
            self.convert(tif_path)

if __name__ == "__main__":
    converter = TifToSvgConverter(output_dir='output')
    
    converter.convert_all(input_dir='trainData')
    
    print("Conversion complete!")
