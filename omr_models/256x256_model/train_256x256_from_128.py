# -*- coding: utf-8 -*-
"""
Дообучение модели 128x128 на 256x256
Поэтапный подход: максимум 10 эпох на этап
Пропорция 70/30 для train/validation
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import torchvision.transforms.functional as TF
from PIL import Image
import os
import json
import numpy as np
from datetime import datetime
import random # Added for create_256x256_from_raw_images

class OMRDataset256(Dataset):
    """
    Датасет для 256x256 изображений
    """
    def __init__(self, data_dir, transform=None):
        self.data_dir = data_dir
        self.transform = transform
        self.images = []
        self.labels = []
        
        # Классы: no, yes, fixed
        self.classes = ['no', 'yes', 'fixed']
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        
        # Собираем данные
        for class_name in self.classes:
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                for img_name in os.listdir(class_dir):
                    if img_name.lower().endswith(('.png', '.jpg', '.jpeg')):
                        self.images.append(os.path.join(class_dir, img_name))
                        self.labels.append(self.class_to_idx[class_name])
        
        print(f"📊 Загружено {len(self.images)} изображений для 256x256")
        for i, class_name in enumerate(self.classes):
            count = self.labels.count(i)
            print(f"   {class_name}: {count} изображений")
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # Загружаем и преобразуем изображение
        image = Image.open(img_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label

class SimpleOMRNet256(nn.Module):
    """
    Архитектура модели 256x256 (аналогична 128x128)
    """
    def __init__(self, num_classes=3):
        super(SimpleOMRNet256, self).__init__()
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

def create_transforms_256():
    """
    Трансформации для 256x256 изображений
    """
    return transforms.Compose([
        transforms.Resize((256, 256)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

def load_model():
    """
    Загружаем существующую модель 256x256 или создаем новую из 128x128
    """
    print("🔄 Проверяем существующие модели...")
    
    # Сначала проверяем, есть ли уже обученная модель 256x256
    checkpoint_256_path = '256x256_output/best_256x256_model.pth'
    if os.path.exists(checkpoint_256_path):
        print("✅ Найдена существующая модель 256x256! Загружаем для продолжения обучения...")
        
        # Создаем модель 256x256
        model = SimpleOMRNet256(num_classes=3)
        
        # Загружаем веса из 256x256 модели
        checkpoint = torch.load(checkpoint_256_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        
        print(f"✅ Модель 256x256 загружена!")
        print(f"   Эпоха: {checkpoint.get('epoch', 'N/A')}")
        print(f"   Точность валидации: {checkpoint.get('val_acc', 'N/A')}%")
        print(f"   Точность обучения: {checkpoint.get('train_acc', 'N/A')}%")
        print(f"   Дата обучения: {checkpoint.get('training_date', 'N/A')}")
        print(f"   Размер входа: 256x256x3")
        return model
    
    # Если модели 256x256 нет, создаем новую из 128x128
    print("📁 Модель 256x256 не найдена. Создаем новую из модели 128x128...")
    
    # Создаем модель 256x256
    model = SimpleOMRNet256(num_classes=3)

    # Загружаем веса из 128x128 модели
    checkpoint_path = '128x128_output_medium/best_128x128_medium_model.pth'
    if not os.path.exists(checkpoint_path):
        print(f"❌ Модель 128x128 не найдена: {checkpoint_path}")
        return None

    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    
    # Загружаем веса backbone (первые слои)
    model_state_dict = model.state_dict()
    checkpoint_state_dict = checkpoint['model_state_dict']
    
    # Фильтруем веса, которые можно перенести
    transferable_weights = {}
    for name, param in checkpoint_state_dict.items():
        if name in model_state_dict and param.shape == model_state_dict[name].shape:
            transferable_weights[name] = param
            print(f"   ✅ Переносим: {name} {param.shape}")
        else:
            print(f"   ⚠️  Пропускаем: {name} (размеры не совпадают)")
    
    # Загружаем переносимые веса
    model_state_dict.update(transferable_weights)
    model.load_state_dict(model_state_dict)

    print(f"✅ Модель 256x256 создана с переносом весов из 128x128!")
    print(f"   Точность исходной модели: {checkpoint['val_acc']:.2f}%")
    print(f"   Размер входа: 256x256x3")
    return model

def create_256x256_from_raw_images(source_dir="data", target_dir="256x256_raw_data_2000"):
    """
    Создаем датасет 256x256 из оригинальных изображений
    """
    print("=" * 70)
    print("�� СОЗДАНИЕ ДАТАСЕТА 256x256 ИЗ ОРИГИНАЛЬНЫХ ДАННЫХ")
    print("=" * 70)
    
    # Проверяем исходную папку
    if not os.path.exists(source_dir):
        print(f"❌ Исходная папка не найдена: {source_dir}")
        return False
    
    # Создаем целевую папку
    os.makedirs(target_dir, exist_ok=True)
    
    # Классы для обработки
    classes = ['no', 'yes', 'fixed']
    
    # Создаем папки для классов
    for class_name in classes:
        os.makedirs(os.path.join(target_dir, class_name), exist_ok=True)
    
    total_processed = 0
    total_success = 0
    
    # Обрабатываем каждый класс
    for class_name in classes:
        print(f"\n📁 Обрабатываем класс: {class_name}")
        
        # Путь к исходным данным класса
        source_class_dir = os.path.join(source_dir, class_name)
        
        if not os.path.exists(source_class_dir):
            print(f"   ⚠️ Папка {source_class_dir} не найдена, пропускаем")
            continue
        
        # Получаем список изображений
        image_files = [f for f in os.listdir(source_class_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        
        print(f"   📊 Найдено {len(image_files)} оригинальных изображений")
        
        # Новая стратегия: делим на 10 частей и берем по 200 из каждой
        total_images = len(image_files)
        part_size = total_images // 10
        selected_images = []
        
        print(f"   🔀 Разделяем на 10 частей по {part_size} изображений...")
        
        for part in range(10):
            start_idx = part * part_size
            end_idx = start_idx + part_size if part < 9 else total_images
            
            part_images = image_files[start_idx:end_idx]
            if part_images:
                # Берем 200 случайных изображений из этой части
                samples_from_part = min(200, len(part_images))
                selected_from_part = random.sample(part_images, samples_from_part)
                selected_images.extend(selected_from_part)
                
                print(f"      📦 Часть {part+1}: {len(part_images)} изображений → выбрано {samples_from_part}")
        
        print(f"   🎯 Итого выбрано {len(selected_images)} изображений для обучения")
        
        class_processed = 0
        class_success = 0
        
        for img_file in selected_images:
            source_path = os.path.join(source_class_dir, img_file)
            target_path = os.path.join(target_dir, class_name, img_file)
            
            try:
                # Открываем оригинальное изображение
                with Image.open(source_path) as img:
                    # Конвертируем в RGB если нужно
                    if img.mode != 'RGB':
                        img = img.convert('RGB')
                    
                    # Изменяем размер до 256x256 с высоким качеством
                    resized_img = img.resize((256, 256), Image.Resampling.LANCZOS)
                    
                    # Сохраняем с высоким качеством
                    resized_img.save(target_path, 'PNG', quality=95, optimize=True)
                    
                    class_success += 1
                    total_success += 1
                    
            except Exception as e:
                print(f"   ❌ Ошибка при обработке {img_file}: {e}")
            
            class_processed += 1
            total_processed += 1
            
            # Прогресс каждые 50 изображений (увеличили интервал)
            if class_processed % 50 == 0:
                print(f"   📈 Обработано: {class_processed}/{len(selected_images)}")
        
        print(f"   ✅ Успешно обработано: {class_success}/{class_processed}")
    
    # Итоговая статистика
    print("\n" + "=" * 70)
    print("📊 ИТОГОВАЯ СТАТИСТИКА")
    print("=" * 70)
    print(f"📁 Исходная папка: {source_dir}")
    print(f"📁 Целевая папка: {target_dir}")
    print(f"📊 Всего обработано: {total_processed}")
    print(f"✅ Успешно: {total_success}")
    print(f"❌ Ошибок: {total_processed - total_success}")
    
    if total_success > 0:
        print(f"\n🎯 Датасет 256x256 из ОРИГИНАЛЬНЫХ данных готов!")
        print(f"📁 Расположение: {os.path.abspath(target_dir)}")
        print(f"🚀 Можно запускать обучение: python train_256x256_from_128.py")
        print(f"💡 Создано {total_success} изображений для обучения (2000 на класс)")
    else:
        print(f"\n❌ Не удалось создать датасет")
    
    print("=" * 70)
    return total_success > 0

def create_256x256_dataset(data_dir, batch_size=32):
    """
    Создаем датасет 256x256
    """
    print(f"🔄 Создаем датасет 256x256 из {data_dir}...")
    
    transform = create_transforms_256()
    
    # Создаем полный датасет
    full_dataset = OMRDataset256(data_dir, transform=transform)
    
    # Разделяем на train/validation (70/30)
    total_size = len(full_dataset)
    train_size = int(0.7 * total_size)
    val_size = total_size - train_size
    
    train_dataset, val_dataset = torch.utils.data.random_split(
        full_dataset, [train_size, val_size]
    )
    
    print(f"📊 Разделение: Train={len(train_dataset)}, Val={len(val_dataset)}")
    
    # Создаем DataLoader'ы
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader

def train_epoch(model, train_loader, criterion, optimizer, device):
    """
    Обучение одной эпохи
    """
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    print(f"   📚 Обрабатываем {len(train_loader)} батчей...")
    
    for batch_idx, (data, target) in enumerate(train_loader):
        data, target = data.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = output.max(1)
        total += target.size(0)
        correct += predicted.eq(target).sum().item()
        
        # Прогресс-бар каждые 10 батчей
        if batch_idx % 10 == 0:
            progress = (batch_idx + 1) / len(train_loader)
            bar_length = 30
            filled_length = int(bar_length * progress)
            bar = '█' * filled_length + '░' * (bar_length - filled_length)
            current_acc = 100. * correct / total
            print(f"\r   📊 [{bar}] {progress*100:.1f}% | Loss: {loss.item():.4f} | Acc: {current_acc:.1f}%", end='', flush=True)
    
    # Завершаем строку прогресса
    print()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def validate_epoch(model, val_loader, criterion, device):
    """
    Валидация одной эпохи
    """
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    print(f"   🔍 Валидируем {len(val_loader)} батчей...")
    
    with torch.no_grad():
        for batch_idx, (data, target) in enumerate(val_loader):
            data, target = data.to(device), target.to(device)
            output = model(data)
            loss = criterion(output, target)
            
            running_loss += loss.item()
            _, predicted = output.max(1)
            total += target.size(0)
            correct += predicted.eq(target).sum().item()
            
            # Прогресс-бар каждые 10 батчей
            if batch_idx % 10 == 0:
                progress = (batch_idx + 1) / len(val_loader)
                bar_length = 30
                filled_length = int(bar_length * progress)
                bar = '█' * filled_length + '░' * (bar_length - filled_length)
                current_acc = 100. * correct / total
                print(f"\r   🔍 [{bar}] {progress*100:.1f}% | Loss: {loss.item():.4f} | Acc: {current_acc:.1f}%", end='', flush=True)
    
    # Завершаем строку прогресса
    print()
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = 100. * correct / total
    
    return epoch_loss, epoch_acc

def main():
    print("=" * 70)
    print("🚀 ДООБУЧЕНИЕ МОДЕЛИ 256x256 НА НОВОМ СТРАТЕГИЧЕСКОМ ДАТАСЕТЕ (2000 НА КЛАСС)")
    print("=" * 70)
    print("💡 Стратегия обучения:")
    print("   • Максимум 10 эпох на этап")
    print("   • Умная остановка при переобучении")
    print("   • Адаптивный learning rate")
    print("   • Мониторинг качества валидации")
    print("   • Новый стратегический датасет: 2000 изображений на класс (10 частей × 200)")
    print("=" * 70)

    # Настройки
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"💻 Устройство: {device}")
    if device.type == 'cpu':
        print("⚠️  ВНИМАНИЕ: Обучение на CPU может занять много времени!")
        print("   Рекомендуется использовать GPU для ускорения")

    # 1. Автоматически создаем/обновляем датасет 256x256
    print("\n🔄 ПОДГОТОВКА ДАТАСЕТА 256x256 (2000 на класс)...")
    data_dir = "256x256_raw_data_2000"
    
    # Проверяем существующий датасет
    if os.path.exists(data_dir):
        # Подсчитываем количество изображений в существующем датасете
        existing_counts = {}
        for class_name in ['no', 'yes', 'fixed']:
            class_dir = os.path.join(data_dir, class_name)
            if os.path.exists(class_dir):
                count = len([f for f in os.listdir(class_dir) 
                           if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
                existing_counts[class_name] = count
            else:
                existing_counts[class_name] = 0
        
        print(f"📊 Существующий датасет:")
        for class_name, count in existing_counts.items():
            print(f"   {class_name}: {count} изображений")
        
        # Проверяем, нужно ли обновить датасет
        needs_update = any(count < 2000 for count in existing_counts.values())
        if needs_update:
            print(f"⚠️  Датасет неполный! Создаем новый с 2000 изображений на класс...")
            if create_256x256_from_raw_images("data", data_dir):
                print("✅ Датасет успешно обновлен!")
            else:
                print("❌ Не удалось обновить датасет!")
                return
        else:
            print("✅ Датасет уже содержит 2000 изображений на класс!")
    else:
        print(f"📁 Датасет не найден. Создаем новый с 2000 изображений на класс...")
        if create_256x256_from_raw_images("data", data_dir):
            print("✅ Датасет успешно создан!")
        else:
            print("❌ Не удалось создать датасет!")
            return

    # 2. Загружаем модель
    model = load_model()
    if model is None:
        return

    model = model.to(device)

    # 3. Создаем датасет 256x256
    train_loader, val_loader = create_256x256_dataset(data_dir, batch_size=16)

    # 4. Настройки обучения с умными параметрами
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.01)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=3, factor=0.5)

    # Умные параметры остановки
    max_epochs = 10
    best_val_acc = 0.0
    patience_counter = 0
    max_patience = 5  # Максимальное количество эпох без улучшения
    min_improvement = 0.5  # Минимальное улучшение для продолжения

    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []

    print(f"\n🎯 Начинаем обучение на {max_epochs} эпох...")
    print(f"📊 Размер датасета: Train={len(train_loader.dataset)}, Val={len(val_loader.dataset)}")
    print(f"🔧 Параметры остановки: Patience={max_patience}, Min Improvement={min_improvement}%")
    print(f"📈 Новый стратегический датасет: 2000 изображений на класс (всего ~6000)")
    print("=" * 70)

    for epoch in range(max_epochs):
        print(f"\n📚 ЭПОХА {epoch+1}/{max_epochs}")
        print("=" * 50)

        # Обучение
        print("🔄 Обучение...")
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        train_losses.append(train_loss)
        train_accs.append(train_acc)

        # Валидация
        print("🔍 Валидация...")
        val_loss, val_acc = validate_epoch(model, val_loader, criterion, device)
        val_losses.append(val_loss)
        val_accs.append(val_acc)

        # Обновляем learning rate
        old_lr = optimizer.param_groups[0]['lr']
        scheduler.step(val_acc)
        new_lr = optimizer.param_groups[0]['lr']

        # Детальная статистика эпохи
        print(f"\n📊 СТАТИСТИКА ЭПОХИ {epoch+1}:")
        print(f"   🎯 Обучение: Loss={train_loss:.4f}, Точность={train_acc:.2f}%")
        print(f"   🔍 Валидация: Loss={val_loss:.4f}, Точность={val_acc:.2f}%")
        print(f"   📈 Learning Rate: {old_lr:.6f} → {new_lr:.6f}")

        # Сохраняем лучшую модель
        if val_acc > best_val_acc:
            improvement = val_acc - best_val_acc
            best_val_acc = val_acc
            patience_counter = 0  # Сбрасываем счетчик терпения

            print(f"\n🎉 НОВАЯ ЛУЧШАЯ МОДЕЛЬ!")
            print(f"   🏆 Точность: {best_val_acc:.2f}% (+{improvement:.2f}%)")

            # Сохраняем модель
            checkpoint = {
                'epoch': epoch + 1,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': best_val_acc,
                'train_acc': train_acc,
                'input_size': 256,
                'training_date': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }

            os.makedirs('256x256_output', exist_ok=True)
            torch.save(checkpoint, '256x256_output/best_256x256_model.pth')
            print("   💾 Модель сохранена: 256x256_output/best_256x256_model.pth")
        else:
            patience_counter += 1
            print(f"\n⚠️  Точность не улучшилась (Patience: {patience_counter}/{max_patience})")

        # Умная остановка обучения
        if patience_counter >= max_patience:
            print(f"\n🛑 ОСТАНОВКА ОБУЧЕНИЯ!")
            print(f"   Точность не улучшалась {max_patience} эпох подряд")
            print(f"   Лучшая достигнутая точность: {best_val_acc:.2f}%")
            break

        # Проверка на переобучение
        if epoch >= 3:
            train_val_gap = train_acc - val_acc
            if train_val_gap > 5.0:  # Разрыв больше 5%
                print(f"\n⚠️  ВНИМАНИЕ: Возможное переобучение!")
                print(f"   Разрыв Train-Val: {train_val_gap:.2f}%")
                print(f"   Рекомендуется остановить обучение")
                break

        # Проверка минимального улучшения
        if epoch >= 5 and val_acc < best_val_acc - min_improvement:
            print(f"\n⚠️  Точность падает ниже порога улучшения")
            print(f"   Текущая: {val_acc:.2f}%, Лучшая: {best_val_acc:.2f}%")
            print(f"   Порог: {min_improvement}%")
            break

        print("-" * 50)

    # 5. Итоговые результаты
    print("\n" + "=" * 70)
    print("🎉 ОБУЧЕНИЕ ЗАВЕРШЕНО!")
    print("=" * 70)
    print(f"🏆 Лучшая точность валидации: {best_val_acc:.2f}%")
    print(f"📁 Модель сохранена: 256x256_output/best_256x256_model.pth")
    print(f"📊 Размер входа: 256x256x3")
    print(f"🎯 Классы: 3 (no, yes, fixed)")
    print(f"⏱️  Время обучения: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Анализ результатов
    if best_val_acc >= 95.0:
        print(f"\n✅ ОТЛИЧНЫЙ РЕЗУЛЬТАТ! Модель готова к использованию!")
    elif best_val_acc >= 90.0:
        print(f"\n👍 ХОРОШИЙ РЕЗУЛЬТАТ! Можно попробовать дообучить на большем датасете")
    else:
        print(f"\n⚠️  ТРЕБУЕТСЯ ДОРАБОТКА! Рекомендуется:")
        print(f"   • Увеличить датасет")
        print(f"   • Настроить гиперпараметры")
        print(f"   • Проверить качество данных")

    print("=" * 70)

if __name__ == "__main__":
    main()
