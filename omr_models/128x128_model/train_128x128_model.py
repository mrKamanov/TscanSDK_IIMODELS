# -*- coding: utf-8 -*-
"""
Обучение модели с увеличенным размером входа 128x128
На основе лучшей Fixed_Focused модели для достижения 100% точности
"""
import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import pandas as pd
from PIL import Image
import numpy as np
from tqdm import tqdm
import json
import shutil
import glob

class OMRDataset128(Dataset):
    def __init__(self, csv_file, img_dir, transform=None):
        self.data = pd.read_csv(csv_file)
        self.img_dir = img_dir
        self.transform = transform
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        img_name = self.data.iloc[idx]['file']
        img_path = os.path.join(self.img_dir, img_name)
        
        try:
            image = Image.open(img_path).convert('RGB')
            label = int(self.data.iloc[idx]['label'])
        except Exception as e:
            print(f"Error loading image {img_path}: {e}")
            image = Image.new('RGB', (128, 128), color='gray')
            label = 0
            
        if self.transform:
            image = self.transform(image)
            
        return image, label, img_name

class SimpleOMRNet128(nn.Module):
    def __init__(self, num_classes=3):
        super(SimpleOMRNet128, self).__init__()
        self.backbone = models.mobilenet_v2(weights=None)
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 512),  # Увеличиваем скрытый слой
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512, 256),  # Добавляем еще один слой
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

def create_128x128_dataset():
    """
    Создает СРЕДНИЙ датасет для дальнейшего обучения модели 128x128
    """
    print("🎯 Создаем СРЕДНИЙ датасет для модели 128x128")
    
    # Создаем директории
    output_dir = '128x128_data_medium'
    os.makedirs(output_dir, exist_ok=True)
    
    # Используем СРЕДНИЙ датасет для дальнейшего обучения
    print("📊 Загружаем СРЕДНИЙ датасет (~15000 изображений)...")
    
    # Создаем обучающий и валидационный наборы (80/20 split)
    train_data = []
    val_data = []
    
    # Загружаем данные из всех папок (только часть)
    data_folders = ['data/no', 'data/yes', 'data/fixed']
    
    # Ограничиваем количество изображений для среднего датасета
    max_images_per_class = 5000  # ~5000 * 3 = 15000 изображений
    
    for folder_idx, folder in enumerate(data_folders):
        if os.path.exists(folder):
            files = [f for f in os.listdir(folder) if f.endswith(('.jpg', '.png', '.jpeg'))]
            print(f"📁 {folder}: {len(files)} изображений (берем {min(max_images_per_class, len(files))})")
            
            # Перемешиваем файлы и берем только часть
            np.random.shuffle(files)
            files = files[:max_images_per_class]  # Ограничиваем количество
            
            # Разделяем на train/val
            split_idx = int(len(files) * 0.8)
            
            for i, file in enumerate(files):
                data_item = {
                    'file': os.path.join(folder, file),
                    'label': folder_idx
                }
                
                if i < split_idx:
                    train_data.append(data_item)
                else:
                    val_data.append(data_item)
    
    # Сохраняем CSV файлы
    train_df = pd.DataFrame(train_data)
    val_df = pd.DataFrame(val_data)
    
    train_df.to_csv(os.path.join(output_dir, 'train_labels.csv'), index=False)
    val_df.to_csv(os.path.join(output_dir, 'val_labels.csv'), index=False)
    
    print(f"✅ Создан датасет 128x128:")
    print(f"   🏋️ Тренировочный: {len(train_df)} изображений")
    print(f"   🧪 Валидационный: {len(val_df)} изображений")
    
    return output_dir

def train_128x128_model():
    """
    Обучает новую модель с входом 128x128
    """
    print("🚀 Начинаем обучение модели 128x128!")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🖥️ Устройство: {device}")
    
    # Создаем датасет
    data_dir = create_128x128_dataset()
    
    # Создаем новую модель
    model = SimpleOMRNet128(num_classes=3)
    model = model.to(device)
    
    print("✅ Новая модель 128x128 создана")
    
    # Аугментации для 128x128
    train_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.RandomRotation(degrees=5),  # Немного больше поворот
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        transforms.RandomHorizontalFlip(p=0.1),  # Редкое отражение
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Создаем датасеты
    train_dataset = OMRDataset128(
        csv_file=os.path.join(data_dir, 'train_labels.csv'),
        img_dir='.',
        transform=train_transform
    )
    
    val_dataset = OMRDataset128(
        csv_file=os.path.join(data_dir, 'val_labels.csv'),
        img_dir='.',
        transform=val_transform
    )
    
    # Уменьшаем batch size для 128x128
    train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=16, shuffle=False, num_workers=0)
    
    print(f"📊 Датасеты загружены:")
    print(f"   🏋️ Тренировочный: {len(train_dataset)} изображений")
    print(f"   🧪 Валидационный: {len(val_dataset)} изображений")
    
    # Функция потерь
    criterion = nn.CrossEntropyLoss()
    
    # Оптимизатор
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=5, factor=0.7)
    
    # Создаем папку для сохранения
    output_dir = '128x128_output_medium'
    os.makedirs(output_dir, exist_ok=True)
    
    best_acc = 0.0
    patience = 0
    max_patience = 10
    
    print("🚀 Начинаем обучение модели 128x128...")
    
    for epoch in range(30):
        # Тренировочная фаза
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        with tqdm(train_loader, desc=f"Эпоха {epoch+1}/30 [Тренировка]") as pbar:
            for images, labels, _ in pbar:
                images, labels = images.to(device), labels.to(device)
                
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
                
                pbar.set_postfix({
                    'Loss': f"{loss.item():.4f}",
                    'Acc': f"{100.*train_correct/train_total:.2f}%"
                })
        
        # Валидационная фаза
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            with tqdm(val_loader, desc=f"Эпоха {epoch+1}/30 [Валидация]") as pbar:
                for images, labels, _ in pbar:
                    images, labels = images.to(device), labels.to(device)
                    
                    outputs = model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item()
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
                    
                    pbar.set_postfix({
                        'Loss': f"{loss.item():.4f}",
                        'Acc': f"{100.*val_correct/val_total:.2f}%"
                    })
        
        train_acc = 100. * train_correct / train_total
        val_acc = 100. * val_correct / val_total
        
        print(f"📊 Эпоха {epoch+1}/30:")
        print(f"   🏋️ Тренировка: Loss={train_loss/len(train_loader):.4f}, Acc={train_acc:.2f}%")
        print(f"   🧪 Валидация: Loss={val_loss/len(val_loader):.4f}, Acc={val_acc:.2f}%")
        
        # Сохраняем лучшую модель
        if val_acc > best_acc:
            best_acc = val_acc
            patience = 0
            
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc
            }
            
            torch.save(checkpoint, os.path.join(output_dir, 'best_128x128_medium_model.pth'))
            print(f"🎯 Новая лучшая модель сохранена! Точность: {val_acc:.2f}%")
        else:
            patience += 1
            print(f"⏳ Пациенс: {patience}/{max_patience}")
        
        # Обновляем learning rate
        scheduler.step(val_acc)
        
        # Early stopping
        if patience >= max_patience:
            print(f"🛑 Early stopping на эпохе {epoch+1}")
            break
    
    print(f"🏆 Обучение завершено!")
    print(f"🎯 Лучшая точность: {best_acc:.2f}%")
    print(f"📁 Модель сохранена в: {output_dir}/best_128x128_medium_model.pth")
    
    return model, best_acc

if __name__ == "__main__":
    print("🚀 ЗАПУСК ОБУЧЕНИЯ МОДЕЛИ 128x128!")
    print("=" * 50)
    
    try:
        model, best_acc = train_128x128_model()
        print(f"✅ Обучение успешно завершено!")
        print(f"🎯 Лучшая точность: {best_acc:.2f}%")
        
    except Exception as e:
        print(f"❌ Ошибка во время обучения: {e}")
        import traceback
        traceback.print_exc()
