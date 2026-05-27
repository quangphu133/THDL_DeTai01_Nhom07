import sys
import os
import json
import numpy as np
import torch
from torchvision import transforms, models
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'oxford102_resnet50.pth')
CAT_TO_NAME_FILE = os.path.join(BASE_DIR, 'oxford-flowers-102', 'cat_to_name.json')

def predict_flower(image_path):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    if not os.path.exists(image_path):
        print(f"❌ Khong tim thay anh: {image_path}")
        return
    if not os.path.exists(MODEL_PATH):
        print(f"❌ Khong tim thay model: {MODEL_PATH}")
        return
        
    # Load class mapping
    with open(CAT_TO_NAME_FILE, 'r') as f:
        cat_to_name = json.load(f)

    # Load model state
    checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
    class_to_idx = checkpoint['class_to_idx']
    idx_to_class = {v: k for k, v in class_to_idx.items()}

    # Initialize model
    print(f"🔄 Dang load model ResNet50 (device: {device})...")
    model = models.resnet50(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 102)
    model.load_state_dict(checkpoint['state_dict'])
    model.to(device)
    model.eval()

    # Image transformation
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1)[0].cpu().numpy()

    # Get Top 5 predictions
    top5_idx = np.argsort(probs)[-5:][::-1]
    
    print("\n" + "=" * 50)
    print(f"  Anh: {os.path.basename(image_path)}")
    print("=" * 50)
    print("  DU DOAN (TOP 5 KHA NANG):")
    
    for i in top5_idx:
        class_id = idx_to_class[i]
        flower_name = cat_to_name[class_id].title()
        
        # Display with a bar chart style
        prob_percent = probs[i] * 100
        bar = '█' * int(probs[i] * 30)
        
        if i == top5_idx[0]:
            print(f"  ⭐ {flower_name:25s} | {prob_percent:6.2f}% | {bar}")
        else:
            print(f"     {flower_name:25s} | {prob_percent:6.2f}% | {bar}")
            
    print("=" * 50 + "\n")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Sử dụng: python predict.py <đường_dẫn_ảnh>")
        sys.exit(1)
    predict_flower(sys.argv[1])
