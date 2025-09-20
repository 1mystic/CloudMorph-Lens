
import os
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import numpy as np
import io
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify, send_file, send_from_directory
from werkzeug.utils import secure_filename

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CLOUD_CLASSES = ['cirrus', 'cumulus', 'stratus', 'nimbus', 'altostratus']

# Define CloudClassifier model
class CloudClassifier(nn.Module):
    def __init__(self, num_classes=5, pretrained=True):
        super(CloudClassifier, self).__init__()
        self.resnet = models.resnet50(pretrained=pretrained)
        # Replace final layer
        num_features = self.resnet.fc.in_features
        self.resnet.fc = nn.Linear(num_features, num_classes)
        self.sigmoid = nn.Sigmoid()  # For multi-label classification

    def forward(self, x):
        x = self.resnet(x)
        x = self.sigmoid(x)
        return x

# Define UNet model components
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=True),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)

class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]
        x1 = nn.functional.pad(x1, [diffX // 2, diffX - diffX // 2, diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)

class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_channels, n_classes, bilinear=True):
        super(UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv(n_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        self.down4 = Down(512, 512)
        self.up1 = Up(1024, 256, bilinear)
        self.up2 = Up(512, 128, bilinear)
        self.up3 = Up(256, 64, bilinear)
        self.up4 = Up(128, 64, bilinear)
        self.outc = OutConv(64, n_classes)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits

# Load models
clf_model = CloudClassifier(len(CLOUD_CLASSES))
clf_model.load_state_dict(torch.load('model-2/cloud_model.pth', map_location=DEVICE))
clf_model.eval()

seg_model = UNet(n_channels=3, n_classes=1)
try:
    seg_model.load_state_dict(torch.load('model-2/cloud_seg_model.pth', map_location=DEVICE))
    seg_model.eval()
    print("Segmentation model loaded successfully")
except RuntimeError as e:
    print(f"Warning: Could not load segmentation model due to architecture mismatch: {e}")
    print("Segmentation features will be disabled")
    seg_model = None

# Preprocessing
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# Flask app setup
app = Flask(__name__)
app.secret_key = 'supersecretkey'
script_dir = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(script_dir, 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Helper function
def predict_classification(image_path):
    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        output = clf_model(input_tensor)
        pred_idx = torch.argmax(output, dim=1).item()
        pred_class = CLOUD_CLASSES[pred_idx]
        probs = output[0].cpu().numpy().tolist()  # Convert to Python list
    return pred_class, probs

@app.route('/', methods=['GET', 'POST'])
def index():
    prediction = None
    probabilities = None
    filename = None
    
    if request.method == 'POST':
        if 'file' not in request.files:
            flash('No file part')
            return redirect(request.url)
        file = request.files['file']
        if file.filename == '':
            flash('No selected file')
            return redirect(request.url)
        if file:
            filename = secure_filename(file.filename)
            filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(filepath)
            prediction, probabilities = predict_classification(filepath)
    
    return render_template('index.html', prediction=prediction, probabilities=probabilities, filename=filename, cloud_classes=CLOUD_CLASSES)

@app.route('/uploads/<filename>')
def uploaded_file(filename):
    print(f"Serving file: {filename} from {app.config['UPLOAD_FOLDER']}")
    file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    print(f"Full file path: {file_path}")
    print(f"File exists: {os.path.exists(file_path)}")
    return send_from_directory(app.config['UPLOAD_FOLDER'], filename)

@app.route('/predict_class', methods=['POST'])
def predict_class():
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files['file']
    img = Image.open(file.stream).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        probs = clf_model(img_tensor)[0].cpu().numpy()

    result = {
        "cloud_probabilities": {CLOUD_CLASSES[i]: float(probs[i]) for i in range(len(CLOUD_CLASSES))}
    }
    return jsonify(result)

@app.route('/predict_mask', methods=['POST'])
def predict_mask():
    if seg_model is None:
        return jsonify({"error": "Segmentation model not available"}), 500
    
    if 'file' not in request.files:
        return jsonify({"error": "No file"}), 400
    file = request.files['file']
    img = Image.open(file.stream).convert('RGB')
    img_tensor = transform(img).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        mask = torch.sigmoid(seg_model(img_tensor)).squeeze().cpu().numpy()
        mask = (mask > 0.5).astype(np.uint8) * 255

    mask_img = Image.fromarray(mask)
    img_io = io.BytesIO()
    mask_img.save(img_io, 'PNG')
    img_io.seek(0)
    return send_file(img_io, mimetype='image/png')

if __name__ == '__main__':
    app.run(debug=True)