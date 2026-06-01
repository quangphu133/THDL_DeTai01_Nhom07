import os
import json
import numpy as np
import torch
from torchvision import transforms, models
from PIL import Image
import gradio as gr

# CAU HINH & LOAD MODEL
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, 'oxford102_resnet50.pth')
CAT_TO_NAME_FILE = os.path.join(BASE_DIR, 'oxford-flowers-102', 'cat_to_name.json')

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

# Load class names
with open(CAT_TO_NAME_FILE, 'r') as f:
    cat_to_name = json.load(f)

# Load model
print("Dang load model ResNet50...")
checkpoint = torch.load(MODEL_PATH, map_location=device, weights_only=False)
class_to_idx = checkpoint['class_to_idx']
idx_to_class = {v: k for k, v in class_to_idx.items()}

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 102)
model.load_state_dict(checkpoint['state_dict'])
model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

print("Model da san sang!")


# HAM DU DOAN
def classify_flower(image):
    """Nhan dien loai hoa tu anh dau vao."""
    if image is None:
        return {}

    # Convert numpy array (from Gradio) to PIL Image
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image).convert('RGB')

    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(img_tensor)
        probs = torch.softmax(output, dim=1)[0].cpu().numpy()

    # Tra ve dictionary {ten_hoa: xac_suat} cho gr.Label
    results = {}
    for i in range(len(probs)):
        class_id = idx_to_class[i]
        flower_name = cat_to_name[class_id].title()
        results[flower_name] = float(probs[i])

    return results


# GIAO DIEN GRADIO
CUSTOM_CSS = """
.gradio-container {
    font-family: 'Inter', 'Segoe UI', sans-serif !important;
    max-width: 900px !important;
    margin: auto !important;
}

.gr-button-primary {
    background: linear-gradient(135deg, #667eea 0%, #764ba2 100%) !important;
    border: none !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 12px 28px !important;
    border-radius: 12px !important;
    transition: all 0.3s !important;
}

.gr-button-primary:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 30px rgba(102, 126, 234, 0.4) !important;
}

footer { display: none !important; }
"""

# Lay anh mau tu dataset de test
examples = []
test_dir = os.path.join(BASE_DIR, 'oxford-flowers-102', 'test')
if os.path.exists(test_dir):
    for class_folder in sorted(os.listdir(test_dir))[:5]:
        class_path = os.path.join(test_dir, class_folder)
        if os.path.isdir(class_path):
            imgs = [f for f in os.listdir(class_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if imgs:
                examples.append(os.path.join(class_path, imgs[0]))

with gr.Blocks(css=CUSTOM_CSS, title="Phan Loai Hoa - Oxford 102", theme=gr.themes.Soft(
    primary_hue="violet",
    secondary_hue="pink",
    neutral_hue="slate",
    font=gr.themes.GoogleFont("Inter")
)) as demo:

    gr.Markdown("""
    # 🌸 Nhận Diện Loại Hoa - Oxford 102
    **Tải lên một bức ảnh hoa bất kỳ** và AI sẽ cho bạn biết đó là loại hoa gì trong **102 loại hoa** khác nhau.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                label="📸 Tải ảnh lên (Kéo thả hoặc bấm chọn)",
                type="pil",
                height=350
            )
            predict_btn = gr.Button(
                "🔍 Nhận diện loại hoa",
                variant="primary",
                size="lg"
            )

        with gr.Column(scale=1):
            label_output = gr.Label(
                label="🎯 Kết quả nhận diện (Top 5)",
                num_top_classes=5
            )

    if examples:
        gr.Examples(
            examples=examples,
            inputs=image_input,
            label="🖼️ Thử với ảnh mẫu từ dataset"
        )

    gr.Markdown("""
    ---
    *Deep Learning • CNN ResNet50 • PyTorch • Oxford 102 Flowers Dataset*
    """)

    # Events
    predict_btn.click(fn=classify_flower, inputs=image_input, outputs=label_output)


if __name__ == '__main__':
    print("\nMo trinh duyet: http://localhost:7860")
    demo.launch(server_name="0.0.0.0", server_port=7860, inbrowser=True)
