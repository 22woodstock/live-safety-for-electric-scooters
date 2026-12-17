# 학습된 sidewalk_cnn.pth 를 웹에서 쓸 수 있는 sidewalk_cnn.onnx 로 변환하는 스크립트
# 사용법:  python export_onnx.py
#   (sidewalk_cnn.pth 가 있는 폴더에서 실행 → 같은 폴더에 sidewalk_cnn.onnx 생성)
# 필요한 패키지:  pip install torch onnx

import torch
import torch.nn as nn

IMG_SIZE = 128
PTH_PATH = "sidewalk_cnn.pth"
ONNX_PATH = "sidewalk_cnn.onnx"


# 원래 프로그램과 똑같은 모델 구조 (구조가 같아야 가중치를 불러올 수 있음)
class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


if __name__ == "__main__":
    model = SimpleCNN(num_classes=2)
    model.load_state_dict(torch.load(PTH_PATH, map_location="cpu"))
    model.eval()

    dummy = torch.randn(1, 3, IMG_SIZE, IMG_SIZE)
    torch.onnx.export(
        model,
        dummy,
        ONNX_PATH,
        input_names=["input"],
        output_names=["logits"],
        opset_version=17,
        dynamo=False,  # 웹(onnxruntime-web)과 호환이 잘 되는 예전 방식으로 내보내기
    )
    print(f"변환 완료: {PTH_PATH} -> {ONNX_PATH}")
