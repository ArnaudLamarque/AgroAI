"""
ResNet18 Training Script
Generic ResNet18 training for any image classification dataset.
Automatically detects classes from folder structure: data/class_name/image.jpg
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import json
from datetime import datetime
from tqdm import tqdm
import glob
import albumentations as A
from albumentations.pytorch import ToTensorV2


class ResNet18Classifier(nn.Module):
    """ResNet18 model for image classification"""

    def __init__(self, num_classes, pretrained=True):
        super(ResNet18Classifier, self).__init__()

        # Load ResNet18 pretrained or not
        self.backbone = models.resnet18(pretrained=pretrained)

        # Replace the last fully connected layer
        # ResNet18 has 512 features output before FC layer
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class ImageDataset(Dataset):
    """Custom dataset for loading images from folders"""
    
    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        image_path = self.image_paths[idx]
        label = self.labels[idx]
        
        # Load the image
        image = Image.open(image_path).convert('RGB')
        image = np.array(image)

        # Apply transformations if defined
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed["image"]
        
        return image, label


class ResNet18Trainer:
    """Class for training ResNet18 model"""
    
    def __init__(self, data_dir, model_path=None, num_epochs=50, batch_size=32, 
                 learning_rate=0.001, image_size=(128, 128)):
        self.data_dir = data_dir
        self.model_path = model_path
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.image_size = image_size
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        # Initialize variables
        self.model = None
        self.train_loader = None
        self.val_loader = None
        self.test_loader = None
        self.label_mapping = {}
        self.idx_to_label = {}

        print(f"Device used: {self.device}")
    
    def load_data(self):
        """Load data from class folders"""
        image_paths = []
        labels = []
        class_names = []
        
        # Browse each class folder
        for class_dir in os.listdir(self.data_dir):
            class_path = os.path.join(self.data_dir, class_dir)

            if os.path.isdir(class_path):
                class_names.append(class_dir)

                # Supported image extensions
                extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']
                
                for ext in extensions:
                    pattern = os.path.join(class_path, ext)
                    files = glob.glob(pattern, recursive=False)
                    
                    for file_path in files:
                        image_paths.append(file_path)
                        labels.append(class_dir)
        
        if not image_paths:
            raise ValueError(f"No images found in {self.data_dir}")

        # Create label mapping
        unique_classes = sorted(list(set(labels)))
        self.label_mapping = {class_name: idx for idx, class_name in enumerate(unique_classes)}
        self.idx_to_label = {idx: class_name for class_name, idx in self.label_mapping.items()}

        # Convert labels to indices
        numeric_labels = [self.label_mapping[label] for label in labels]

        print(f"Detected classes: {list(self.label_mapping.keys())}")
        print(f"Total number of images: {len(image_paths)}")

        # Class distribution
        for class_name, class_idx in self.label_mapping.items():
            count = numeric_labels.count(class_idx)
            print(f"  {class_name}: {count} images")
        
        return image_paths, numeric_labels
    
    def create_transforms(self):
        """Create transformations for training and validation"""
        
        # Training transformations (with augmentation)
        train_transform = A.Compose([
            A.Resize(self.image_size[0], self.image_size[1]),
            A.HorizontalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.RandomBrightnessContrast(p=0.2),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ])
        
        # Validation/test transformations (without augmentation)
        val_transform = A.Compose([
            A.Resize(self.image_size[0], self.image_size[1]),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ])
        
        return train_transform, val_transform
    
    def prepare_data_loaders(self):
        """Prepare DataLoaders for training, validation and test"""
        image_paths, labels = self.load_data()
        
        # Train/temp split (80/20)
        train_paths, temp_paths, train_labels, temp_labels = train_test_split(
            image_paths, labels, test_size=0.2, random_state=42, stratify=labels
        )
        
        # Split temp into validation/test (50/50, i.e. 10/10 of total)
        val_paths, test_paths, val_labels, test_labels = train_test_split(
            temp_paths, temp_labels, test_size=0.5, random_state=42, stratify=temp_labels
        )
        
        print(f"Data distribution:")
        print(f"  Training: {len(train_paths)} images")
        print(f"  Validation: {len(val_paths)} images")
        print(f"  Test: {len(test_paths)} images")
        
        # Create transformations
        train_transform, val_transform = self.create_transforms()
        
        # Create datasets
        train_dataset = ImageDataset(train_paths, train_labels, train_transform)
        val_dataset = ImageDataset(val_paths, val_labels, val_transform)
        test_dataset = ImageDataset(test_paths, test_labels, val_transform)
        
        # Create DataLoaders
        self.train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=2)
        self.val_loader = DataLoader(val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2)
        self.test_loader = DataLoader(test_dataset, batch_size=self.batch_size, shuffle=False, num_workers=2)
        
        return len(self.label_mapping)
    
    def create_model(self, num_classes):
        """Create or load ResNet18 model"""
        self.model = ResNet18Classifier(num_classes=num_classes, pretrained=True)
        
        if self.model_path and os.path.exists(self.model_path):
            print(f"Loading pre-trained model from: {self.model_path}")
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
            else:
                self.model.load_state_dict(checkpoint)
        else:
            print("Creating new ResNet18 model")
        
        self.model = self.model.to(self.device)
        return self.model
    
    def train_epoch(self, optimizer, criterion):
        """Train model for one epoch"""
        self.model.train()
        running_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        progress_bar = tqdm(self.train_loader, desc="Training")
        
        for inputs, labels in progress_bar:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            
            optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total_predictions += labels.size(0)
            correct_predictions += (predicted == labels).sum().item()
            
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100 * correct_predictions / total_predictions:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100 * correct_predictions / total_predictions
        
        return epoch_loss, epoch_acc
    
    def validate(self, criterion):
        """Evaluate model on validation set"""
        self.model.eval()
        running_loss = 0.0
        correct_predictions = 0
        total_predictions = 0
        
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                
                outputs = self.model(inputs)
                loss = criterion(outputs, labels)
                
                running_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                total_predictions += labels.size(0)
                correct_predictions += (predicted == labels).sum().item()
        
        val_loss = running_loss / len(self.val_loader)
        val_acc = 100 * correct_predictions / total_predictions
        
        return val_loss, val_acc
    
    def test_model(self):
        """Test final model on test set"""
        self.model.eval()
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for inputs, labels in self.test_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        test_acc = accuracy_score(all_labels, all_predictions)
        
        # Detailed classification report
        class_names = [self.idx_to_label[i] for i in sorted(self.idx_to_label.keys())]
        report = classification_report(all_labels, all_predictions, 
                                     target_names=class_names, output_dict=True)
        
        return test_acc, report
    
    def train(self):
        """Launch complete model training"""
        print("=== Training Start ===")
        
        # Prepare data
        num_classes = self.prepare_data_loaders()
        
        # Create model
        model = self.create_model(num_classes)
        
        # Define optimizer and loss function
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=self.learning_rate, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', patience=10, factor=0.5)
        
        # Variables to save best model
        best_val_acc = 0.0
        best_model_state = None
        training_history = []
        
        # Training loop
        for epoch in range(self.num_epochs):
            print(f"\nEpoch {epoch+1}/{self.num_epochs}")
            print("-" * 30)
            
            # Training
            train_loss, train_acc = self.train_epoch(optimizer, criterion)
            
            # Validation
            val_loss, val_acc = self.validate(criterion)
            
            # Adjust learning rate
            scheduler.step(val_acc)
            current_lr = optimizer.param_groups[0]['lr']
            
            print(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.2f}%")
            print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.2f}%")
            print(f"Learning Rate: {current_lr:.6f}")
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_model_state = model.state_dict().copy()
                print(f"🎉 New best model! Validation Acc: {val_acc:.2f}%")
            
            # Training history
            training_history.append({
                'epoch': epoch + 1,
                'train_loss': train_loss,
                'train_acc': train_acc,
                'val_loss': val_loss,
                'val_acc': val_acc,
                'lr': current_lr
            })
        
        # Load best model for testing
        if best_model_state is not None:
            model.load_state_dict(best_model_state)
            print(f"\nLoaded model with best validation accuracy: {best_val_acc:.2f}%")
        
        # Final test
        print("\n=== Final Test ===")
        test_acc, test_report = self.test_model()
        print(f"Test accuracy: {test_acc*100:.2f}%")
        
        # Save model and results
        self.save_model_and_results(model, training_history, test_acc, test_report)
        
        return model, training_history, test_acc, test_report
    
    def save_model_and_results(self, model, training_history, test_acc, test_report):
        """Sauvegarde le modèle et les résultats d'entraînement"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Créer le dossier de sauvegarde s'il n'existe pas
        save_dir = "models"
        os.makedirs(save_dir, exist_ok=True)
        
        # Sauvegarder le modèle
        model_filename = f"resnet18_trained_{timestamp}.pth"
        model_path = os.path.join(save_dir, model_filename)
        
        torch.save({
            'model_state_dict': model.state_dict(),
            'label_mapping': self.label_mapping,
            'idx_to_label': self.idx_to_label,
            'num_classes': len(self.label_mapping),
            'test_accuracy': test_acc * 100,
            'image_size': self.image_size,
            'training_params': {
                'num_epochs': self.num_epochs,
                'batch_size': self.batch_size,
                'learning_rate': self.learning_rate
            }
        }, model_path)
        
        print(f"Model saved: {model_path}")
        
        # Sauvegarder les résultats d'entraînement
        results_filename = f"training_results_{timestamp}.json"
        results_path = os.path.join(save_dir, results_filename)
        
        results = {
            'training_history': training_history,
            'test_accuracy': test_acc * 100,
            'test_report': test_report,
            'label_mapping': self.label_mapping,
            'model_path': model_path,
            'timestamp': timestamp
        }
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"Results saved: {results_path}")


def main():
    parser = argparse.ArgumentParser(description="ResNet18 training for image classification")
    
    parser.add_argument('--data_dir', type=str, required=True,
                       help='Path to directory containing class folders')
    parser.add_argument('--model_path', type=str, default=None,
                       help='Path to pre-trained model (optional)')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs (default: 50)')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size (default: 32)')
    parser.add_argument('--learning_rate', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--image_size', type=int, nargs=2, default=[128, 128],
                       help='Image size (height width, default: 128 128)')
    
    args = parser.parse_args()
    
    # Check that data directory exists
    if not os.path.exists(args.data_dir):
        raise ValueError(f"Data directory {args.data_dir} does not exist")
    
    # Create trainer and launch training
    trainer = ResNet18Trainer(
        data_dir=args.data_dir,
        model_path=args.model_path,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        image_size=tuple(args.image_size)
    )
    
    try:
        model, history, test_acc, test_report = trainer.train()
        print(f"\n✅ Training completed successfully!")
        print(f"📊 Final accuracy: {test_acc*100:.2f}%")
        
    except Exception as e:
        print(f"❌ Training error: {e}")
        raise


if __name__ == "__main__":
    main()