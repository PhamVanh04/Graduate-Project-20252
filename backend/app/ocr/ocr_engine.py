import torch
import torch.nn as nn
import cv2
import numpy as np
import torchvision.models as models
from PIL import Image
from torchvision import transforms
from ultralytics import YOLO
import base64

# ==============================================================
# 1. ĐỊNH NGHĨA LẠI KIẾN TRÚC CRNN (Khớp 100% với ResNet-34 Training)
# ==============================================================
class CRNN(nn.Module):
    def __init__(self, vocab_size, hidden_size=256, n_layers=3, dropout=0.3):
        super(CRNN, self).__init__()
        
        # Dùng lại kiến trúc ResNet-34 và hack Stride
        resnet = models.resnet34(weights=None) # Không cần pretrained lúc load test
        resnet.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)

        resnet.layer3[0].conv1.stride = (2, 1)
        resnet.layer3[0].downsample[0].stride = (2, 1)
        resnet.layer4[0].conv1.stride = (2, 1)
        resnet.layer4[0].downsample[0].stride = (2, 1)

        modules = list(resnet.children())[:-2]
        modules.append(nn.AdaptiveAvgPool2d((1, None)))
        self.backbone = nn.Sequential(*modules)
        
        # ResNet34 trả ra 512 channels
        self.mapSeq = nn.Sequential(
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout)
        )
        self.lstm = nn.LSTM(512, hidden_size, num_layers=n_layers, bidirectional=True, batch_first=True)
        self.layer_norm = nn.LayerNorm(hidden_size * 2)
        self.out = nn.Sequential(
            nn.Linear(hidden_size * 2, vocab_size),
            nn.LogSoftmax(dim=2)
        )

    def forward(self, x):
        x = self.backbone(x)
        x = x.view(x.size(0), x.size(1), -1)
        x = x.permute(0, 2, 1)
        x = self.mapSeq(x)
        x, _ = self.lstm(x)
        x = self.layer_norm(x)
        x = self.out(x)
        x = x.permute(1, 0, 2)
        return x

# ==============================================================
# 2. KHỐI ENGINE TÍCH HỢP CHO CREDIT GUIDE
# ==============================================================
class CreditGuideEngine:
    def __init__(self, yolo_path, crnn_path, vocab_chars=None, blank_char="-", device=None):
        self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 Khởi động CreditGuide Engine trên {self.device.upper()}...")
        
        # 1. Load YOLOv11m
        self.yolo_model = YOLO(yolo_path)
        self.yolo_model.to(self.device)
        
        # 2. Setup Vocabulary
        self.blank_char = "-"
        self.idx_to_char = {0: '-', 1: ' ', 2: "'", 3: '(', 4: ')', 5: ',', 6: '.', 7: '/', 8: '0', 9: '1', 10: '2', 11: '3', 12: '4', 13: '5', 14: '6', 15: '7', 16: '8', 17: '9', 18: ':', 19: ';', 20: 'A', 21: 'B', 22: 'C', 23: 'D', 24: 'E', 25: 'F', 26: 'G', 27: 'H', 28: 'I', 29: 'J', 30: 'K', 31: 'L', 32: 'M', 33: 'N', 34: 'O', 35: 'P', 36: 'Q', 37: 'R', 38: 'S', 39: 'T', 40: 'U', 41: 'V', 42: 'W', 43: 'X', 44: 'Y', 45: 'Z', 46: 'a', 47: 'b', 48: 'c', 49: 'd', 50: 'e', 51: 'f', 52: 'g', 53: 'h', 54: 'i', 55: 'j', 56: 'k', 57: 'l', 58: 'm', 59: 'n', 60: 'o', 61: 'p', 62: 'q', 63: 'r', 64: 's', 65: 't', 66: 'u', 67: 'v', 68: 'w', 69: 'x', 70: 'y', 71: 'z', 72: 'À', 73: 'Á', 74: 'Â', 75: 'Ã', 76: 'È', 77: 'É', 78: 'Ê', 79: 'Ì', 80: 'Í', 81: 'Ò', 82: 'Ó', 83: 'Ô', 84: 'Õ', 85: 'Ù', 86: 'Ú', 87: 'Ý', 88: 'à', 89: 'á', 90: 'â', 91: 'ã', 92: 'è', 93: 'é', 94: 'ê', 95: 'ì', 96: 'í', 97: 'ò', 98: 'ó', 99: 'ô', 100: 'õ', 101: 'ù', 102: 'ú', 103: 'ý', 104: 'Ă', 105: 'ă', 106: 'Đ', 107: 'đ', 108: 'Ĩ', 109: 'ĩ', 110: 'Ũ', 111: 'ũ', 112: 'Ơ', 113: 'ơ', 114: 'Ư', 115: 'ư', 116: 'Ạ', 117: 'ạ', 118: 'Ả', 119: 'ả', 120: 'Ấ', 121: 'ấ', 122: 'Ầ', 123: 'ầ', 124: 'Ẩ', 125: 'ẩ', 126: 'Ẫ', 127: 'ẫ', 128: 'Ậ', 129: 'ậ', 130: 'Ắ', 131: 'ắ', 132: 'Ằ', 133: 'ằ', 134: 'Ẳ', 135: 'ẳ', 136: 'Ẵ', 137: 'ẵ', 138: 'Ặ', 139: 'ặ', 140: 'Ẹ', 141: 'ẹ', 142: 'Ẻ', 143: 'ẻ', 144: 'Ẽ', 145: 'ẽ', 146: 'Ế', 147: 'ế', 148: 'Ề', 149: 'ề', 150: 'Ể', 151: 'ể', 152: 'Ễ', 153: 'ễ', 154: 'Ệ', 155: 'ệ', 156: 'Ỉ', 157: 'ỉ', 158: 'Ị', 159: 'ị', 160: 'Ọ', 161: 'ọ', 162: 'Ỏ', 163: 'ỏ', 164: 'Ố', 165: 'ố', 166: 'Ồ', 167: 'ồ', 168: 'Ổ', 169: 'ổ', 170: 'Ỗ', 171: 'ỗ', 172: 'Ộ', 173: 'ộ', 174: 'Ớ', 175: 'ớ', 176: 'Ờ', 177: 'ờ', 178: 'Ở', 179: 'ở', 180: 'Ỡ', 181: 'ỡ', 182: 'Ợ', 183: 'ợ', 184: 'Ụ', 185: 'ụ', 186: 'Ủ', 187: 'ủ', 188: 'Ứ', 189: 'ứ', 190: 'Ừ', 191: 'ừ', 192: 'Ử', 193: 'ử', 194: 'Ữ', 195: 'ữ', 196: 'Ự', 197: 'ự', 198: 'Ỳ', 199: 'ỳ', 200: 'Ỵ', 201: 'ỵ', 202: 'Ỷ', 203: 'ỷ', 204: 'Ỹ', 205: 'ỹ'}
        self.char_to_idx = {char: idx for idx, char in self.idx_to_char.items()}
        self.blank_idx = self.char_to_idx[self.blank_char]
        
        # 3. Load CRNN Model
        vocab_size = len(self.idx_to_char)
        self.crnn_model = CRNN(vocab_size=vocab_size).to(self.device)
        self.crnn_model.load_state_dict(torch.load(crnn_path, map_location=self.device))
        self.crnn_model.eval()
        
        # 4. Transform (Chỉ Tensor và Normalize)
        self.transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5,), (0.5,))
        ])
        print("✅ Đã nạp thành công bộ đôi YOLO + CRNN!")

    def decode_predictions(self, preds):
        """Giải mã đầu ra của CTC Loss"""
        chars = []
        for i in range(len(preds)):
            idx = preds[i].item()
            if idx != self.blank_idx and not (i > 0 and preds[i - 1] == preds[i]):
                if idx in self.idx_to_char:
                    chars.append(self.idx_to_char[idx])
        return ''.join(chars)

    def preprocess_crop(self, crop_img, target_h=48, target_w=512):
        """Tiền xử lý chuẩn như lúc Training: Giữ tỷ lệ, đắp lề Trắng, H=48, W=512"""
        h, w = crop_img.shape[:2]
        
        # Khử lỗi ảnh rỗng
        if h == 0 or w == 0: 
            gray = np.full((target_h, target_w), 255, dtype=np.uint8)
            return gray

        # Tính toán tỷ lệ
        ratio = w / float(h)
        new_w = int(target_h * ratio)

        if new_w >= target_w:
            # Ép dẹt nếu quá dài
            resized = cv2.resize(crop_img, (target_w, target_h), interpolation=cv2.INTER_CUBIC)
        else:
            # Giữ tỷ lệ nếu ngắn
            resized = cv2.resize(crop_img, (new_w, target_h), interpolation=cv2.INTER_CUBIC)
            
            # Đắp LỀ TRẮNG bên phải (255, 255, 255)
            padding_w = target_w - new_w
            resized = cv2.copyMakeBorder(resized, 0, 0, 0, padding_w, 
                                         cv2.BORDER_CONSTANT, value=[255, 255, 255])
        
        # Chuyển về ảnh xám
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        
        # (Tùy chọn) Nhấn nhá độ tương phản nếu ảnh gốc bị mờ
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8,8))
        gray = clahe.apply(gray)
        
        return gray

    def extract_information(self, image_path):
        """Luồng chính: YOLO -> Cắt -> Tiền xử lý -> CRNN -> Text"""
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Không thể đọc ảnh"}

        # BƯỚC 1: YOLO dự đoán
        results = self.yolo_model.predict(img, conf=0.5, verbose=False)
        extracted_data = []
        
        for box in results[0].boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            class_id = int(box.cls[0])
            class_name = self.yolo_model.names[class_id]
            
            # Mở rộng Box bảo vệ dấu tiếng Việt
            h_box = y2 - y1
            w_box = x2 - x1
            pad_y = int(h_box * 0.10)
            pad_x = int(w_box * 0.02)
            
            y1_safe = max(0, y1 - pad_y)
            y2_safe = min(img.shape[0], y2 + pad_y)
            x1_safe = max(0, x1 - pad_x)
            x2_safe = min(img.shape[1], x2 + pad_x)
            
            crop_img = img[y1_safe:y2_safe, x1_safe:x2_safe]
            if crop_img.size == 0: continue
            
            # BƯỚC 2: Tiền xử lý (Đúng chuẩn 48x512)
            processed_crop = self.preprocess_crop(crop_img, target_h=48, target_w=512)
            
            # Chuyển thành Tensor
            pil_img = Image.fromarray(processed_crop)
            tensor_img = self.transform(pil_img).unsqueeze(0).to(self.device)
            
            # BƯỚC 3: CRNN Đọc chữ
            with torch.no_grad():
                output = self.crnn_model(tensor_img)
                pred_idx = output.permute(1, 0, 2).argmax(2).squeeze(0)
                text = self.decode_predictions(pred_idx)
                
            # Base64 cho UI
            _, buffer1 = cv2.imencode('.jpg', crop_img)
            crop_b64 = base64.b64encode(buffer1).decode('utf-8')
            
            _, buffer2 = cv2.imencode('.jpg', processed_crop)
            proc_b64 = base64.b64encode(buffer2).decode('utf-8')

            extracted_data.append({
                "label": class_name,
                "text": text,
                "confidence": float(box.conf[0]),
                "y_coord": y1_safe,
                "crop_base64": crop_b64,
                "processed_base64": proc_b64
            })
            
        extracted_data = sorted(extracted_data, key=lambda k: k['y_coord'])
        for item in extracted_data:
            del item['y_coord']
            
        return extracted_data