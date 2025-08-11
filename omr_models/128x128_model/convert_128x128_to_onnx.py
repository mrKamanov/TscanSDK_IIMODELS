# -*- coding: utf-8 -*-
"""
Конвертация модели 128x128 в ONNX формат
"""
import torch
import torch.onnx
import torchvision.models as models
import torch.nn as nn
import os
import onnx
import onnxruntime as ort
import numpy as np

class SimpleOMRNet128(nn.Module):
    """
    Архитектура модели 128x128 из test_128x128_full_dataset.py
    """
    def __init__(self, num_classes=3):
        super(SimpleOMRNet128, self).__init__()
        self.backbone = models.mobilenet_v2(weights=None)
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

def main():
    print("=" * 70)
    print("🚀 КОНВЕРТАЦИЯ МОДЕЛИ 128x128 В ONNX")
    print("=" * 70)
    
    # 1. Загружаем модель 128x128
    print("🔄 Загружаем PyTorch модель 128x128...")
    model = SimpleOMRNet128(num_classes=3)
    
    checkpoint_path = '128x128_output_medium/best_128x128_medium_model.pth'
    if not os.path.exists(checkpoint_path):
        print(f"❌ Модель не найдена: {checkpoint_path}")
        return
    
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print("✅ Модель 128x128 загружена успешно!")
    print(f"📊 Точность при обучении: {checkpoint['val_acc']:.2f}%")
    
    # 2. Конвертируем в ONNX
    print("🔄 Конвертируем в ONNX...")
    
    # Создаем dummy input для 128x128
    dummy_input = torch.randn(1, 3, 128, 128)
    onnx_path = "best_128x128_model.onnx"
    
    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=11,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )
    
    print(f"✅ ONNX модель сохранена: {onnx_path}")
    
    # 3. Проверяем ONNX модель
    print("🔍 Проверяем ONNX модель...")
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    
    file_size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
    print(f"📦 Размер ONNX модели: {file_size_mb:.1f} MB")
    
    # 4. Тестируем inference
    print("🧪 Тестируем ONNX inference...")
    
    # PyTorch предсказание
    with torch.no_grad():
        pytorch_output = model(dummy_input)
        pytorch_probs = torch.softmax(pytorch_output, dim=1)
    
    # ONNX предсказание
    ort_session = ort.InferenceSession(onnx_path)
    ort_inputs = {ort_session.get_inputs()[0].name: dummy_input.numpy()}
    ort_output = ort_session.run(None, ort_inputs)[0]
    onnx_probs = torch.softmax(torch.from_numpy(ort_output), dim=1)
    
    # Сравниваем
    diff = torch.abs(pytorch_probs - onnx_probs).max().item()
    print(f"📊 Максимальная разница: {diff:.8f}")
    
    is_identical = diff < 1e-5
    
    print("\n" + "=" * 70)
    print("🎉 КОНВЕРТАЦИЯ МОДЕЛИ 128x128 ЗАВЕРШЕНА!")
    print("=" * 70)
    print(f"📁 PyTorch: {checkpoint_path}")
    print(f"📁 ONNX: {onnx_path} ({file_size_mb:.1f} MB)")
    print(f"🎯 Точность: {'✅ Идентична' if is_identical else '⚠️ Есть различия'}")
    print(f"🏗️ Формат: ONNX (готов для Android)")
    print(f"📐 Размер входа: 128x128x3")
    print(f"🎯 Классы: 3 (no, yes, fixed)")
    print("=" * 70)

if __name__ == "__main__":
    main()
