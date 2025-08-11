# -*- coding: utf-8 -*-
import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import pandas as pd
from PIL import Image
import numpy as np
from tqdm import tqdm
import time
import json

class OMRDataset(Dataset):
    """
    Dataset for OMR cell classification with 3 classes
    """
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
            # Return a dummy image and label
            image = Image.new('RGB', (64, 64), color='gray')
            label = 0
            
        if self.transform:
            image = self.transform(image)
            
        return image, label

class SimpleOMRNet(nn.Module):
    """
    Простая CNN модель для OMR cell classification
    """
    def __init__(self, num_classes=3):
        super(SimpleOMRNet, self).__init__()
        
        # Используем более легкую модель MobileNet
        self.backbone = models.mobilenet_v2(weights=models.MobileNet_V2_Weights.IMAGENET1K_V1)
        
        # Замораживаем только ранние слои
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False
            
        # Изменяем классификатор
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes)
        )
        
    def forward(self, x):
        return self.backbone(x)

def get_transforms(img_size=64):
    """
    Get training and validation transforms - упрощенные для быстрого обучения
    """
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    return train_transform, val_transform

def calculate_accuracy(outputs, labels):
    """
    Calculate accuracy manually
    """
    _, predicted = torch.max(outputs.data, 1)
    total = labels.size(0)
    correct = (predicted == labels).sum().item()
    return correct, total

def train_model(model, train_loader, val_loader, criterion, optimizer, scheduler, num_epochs, device, save_dir):
    """
    Training function for small model
    """
    best_val_acc = 0.0
    train_losses = []
    val_losses = []
    train_accs = []
    val_accs = []
    
    print(f"Starting training for {num_epochs} epochs...")
    
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Training phase
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        print(f'\nEpoch {epoch+1}/{num_epochs} [Training]')
        for i, (images, labels) in enumerate(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            batch_correct, batch_total = calculate_accuracy(outputs, labels)
            correct += batch_correct
            total += batch_total
            
            if (i + 1) % 5 == 0:  # Print every 5 batches
                print(f'  Batch {i+1}/{len(train_loader)}: Loss: {loss.item():.4f}, Acc: {100*correct/total:.2f}%')
        
        train_loss = running_loss / len(train_loader)
        train_acc = 100 * correct / total
        train_losses.append(train_loss)
        train_accs.append(train_acc)
        
        # Validation phase
        model.eval()
        running_loss = 0.0
        correct = 0
        total = 0
        
        print(f'Epoch {epoch+1}/{num_epochs} [Validation]')
        with torch.no_grad():
            for i, (images, labels) in enumerate(val_loader):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                batch_correct, batch_total = calculate_accuracy(outputs, labels)
                correct += batch_correct
                total += batch_total
        
        val_loss = running_loss / len(val_loader)
        val_acc = 100 * correct / total
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # Learning rate scheduling
        if scheduler:
            scheduler.step(val_loss)
        
        epoch_time = time.time() - start_time
        
        print(f'Epoch {epoch+1}/{num_epochs} SUMMARY:')
        print(f'  Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%')
        print(f'  Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%')
        print(f'  Time: {epoch_time:.1f}s')
        
        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'train_loss': train_loss
            }, os.path.join(save_dir, 'best_small_model.pth'))
            print(f'  *** NEW BEST MODEL SAVED! Val Acc: {val_acc:.2f}% ***')
        
        print('-' * 60)
    
    return train_losses, val_losses, train_accs, val_accs

def evaluate_model(model, test_loader, device, class_names):
    """
    Evaluate small model
    """
    model.eval()
    all_predictions = []
    all_labels = []
    
    print('\nEvaluating model...')
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            
            all_predictions.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    # Calculate accuracy manually
    correct = sum(1 for p, l in zip(all_predictions, all_labels) if p == l)
    accuracy = correct / len(all_labels)
    
    print(f"\n=== EVALUATION RESULTS ===")
    print(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Correct predictions: {correct}/{len(all_labels)}")
    
    # Calculate per-class accuracy
    print(f"\nPer-class accuracy:")
    for i, class_name in enumerate(class_names):
        class_correct = sum(1 for p, l in zip(all_predictions, all_labels) if p == l and l == i)
        class_total = sum(1 for l in all_labels if l == i)
        if class_total > 0:
            class_acc = class_correct / class_total
            print(f"  {class_name}: {class_acc:.4f} ({class_acc*100:.2f}%) - {class_correct}/{class_total}")
    
    return accuracy, all_predictions, all_labels

def main():
    # Configuration для маленькой модели
    config = {
        'data_dir': r'C:\Users\mrkam\AndroidStudioProjects\MyApplication\TscanSDK\neironka\iimodel\small_data',
        'train_csv': 'small_train_labels.csv',
        'val_csv': 'small_val_labels.csv',
        'img_size': 64,
        'batch_size': 16,  # Маленький batch size
        'num_epochs': 10,  # Мало эпох для быстрого обучения
        'learning_rate': 0.001,
        'num_classes': 3,
        'save_dir': 'small_model_output'
    }
    
    # Create save directory
    os.makedirs(config['save_dir'], exist_ok=True)
    
    # Save config
    with open(os.path.join(config['save_dir'], 'config.json'), 'w') as f:
        json.dump(config, f, indent=2)
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Class names
    class_names = ['no', 'yes', 'fixed']
    
    # Get transforms
    train_transform, val_transform = get_transforms(config['img_size'])
    
    # Create datasets
    train_dataset = OMRDataset(
        csv_file=os.path.join(config['data_dir'], config['train_csv']),
        img_dir=config['data_dir'],
        transform=train_transform
    )
    
    val_dataset = OMRDataset(
        csv_file=os.path.join(config['data_dir'], config['val_csv']),
        img_dir=config['data_dir'],
        transform=val_transform
    )
    
    print(f"Train dataset size: {len(train_dataset)}")
    print(f"Validation dataset size: {len(val_dataset)}")
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], 
                            shuffle=True, num_workers=0, pin_memory=False)  # num_workers=0 для избежания проблем
    val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], 
                          shuffle=False, num_workers=0, pin_memory=False)
    
    # Create model
    model = SimpleOMRNet(num_classes=config['num_classes'])
    model = model.to(device)
    
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=2, verbose=True)
    
    # Train model
    train_losses, val_losses, train_accs, val_accs = train_model(
        model, train_loader, val_loader, criterion, optimizer, scheduler, 
        config['num_epochs'], device, config['save_dir']
    )
    
    # Load best model for evaluation
    checkpoint = torch.load(os.path.join(config['save_dir'], 'best_small_model.pth'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate model
    accuracy, predictions, labels = evaluate_model(model, val_loader, device, class_names)
    
    # Save evaluation results
    results = {
        'accuracy': accuracy,
        'best_epoch': checkpoint['epoch'],
        'best_val_acc': checkpoint['val_acc'],
        'best_train_acc': checkpoint['train_acc'],
        'final_train_losses': train_losses,
        'final_val_losses': val_losses,
        'final_train_accs': train_accs,
        'final_val_accs': val_accs
    }
    
    with open(os.path.join(config['save_dir'], 'small_evaluation_results.json'), 'w') as f:
        json.dump(results, f, indent=2)
    
    print(f"\n" + "="*60)
    print(f"SMALL MODEL TRAINING COMPLETED!")
    print(f"Results saved in: {config['save_dir']}")
    print(f"Best validation accuracy: {checkpoint['val_acc']:.2f}%")
    print(f"Final test accuracy: {accuracy*100:.2f}%")
    print(f"Model file: best_small_model.pth")
    print(f"="*60)

if __name__ == "__main__":
    main()
