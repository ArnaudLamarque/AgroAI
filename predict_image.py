"""
ResNet18 Image Prediction Script
Loads a trained model and makes predictions on individual images.
Generic version compatible with any image dataset.
"""

import os
import argparse
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from PIL import Image
import numpy as np
import json
from datetime import datetime
import albumentations as A
from albumentations.pytorch import ToTensorV2


class ResNet18Classifier(nn.Module):
    """Modèle ResNet18 pour classification d'images"""

    def __init__(self, num_classes, pretrained=True):
        super(ResNet18Classifier, self).__init__()

        # Charger ResNet18 pré-entraîné ou non
        self.backbone = models.resnet18(pretrained=pretrained)

        # Remplacer la dernière couche fully connected
        # ResNet18 a 512 features en sortie de la dernière couche avant la FC
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


class ImagePredictor:
    """Classe pour faire des prédictions sur des images avec ResNet18"""
    
    def __init__(self, model_path, device='auto'):
        """
        Initialise le prédicteur
        
        Args:
            model_path (str): Chemin vers le modèle .pth
            device (str): 'auto', 'cpu', ou 'cuda'
        """
        self.model_path = model_path
        
        # Configuration du device
        if device == 'auto':
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)
        
        print(f"Device utilisé: {self.device}")
        
        # Variables à initialiser
        self.model = None
        self.label_mapping = {}
        self.idx_to_label = {}
        self.image_size = (128, 128)
        self.transform = None
        
        # Charger le modèle
        self._load_model()
        self._create_transform()
    
    def _load_model(self):
        """Charge le modèle depuis le fichier .pth"""
        if not os.path.exists(self.model_path):
            raise FileNotFoundError(f"Modèle non trouvé: {self.model_path}")
        
        print(f"Chargement du modèle depuis: {self.model_path}")
        
        # Charger le checkpoint
        checkpoint = torch.load(self.model_path, map_location=self.device)
        
        # Extraire les informations du checkpoint
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            # Nouveau format (du script d'entraînement)
            self.label_mapping = checkpoint.get('label_mapping', {})
            self.idx_to_label = checkpoint.get('idx_to_label', {})
            num_classes = checkpoint.get('num_classes', len(self.label_mapping))
            self.image_size = tuple(checkpoint.get('image_size', [128, 128]))
            
            # Créer le modèle
            self.model = ResNet18Classifier(num_classes=num_classes, pretrained=False)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            
            print(f"✅ Modèle chargé avec {num_classes} classes")
            print(f"📊 Accuracy de test: {checkpoint.get('test_accuracy', 'N/A')}%")
            
        else:
            # Legacy format - extract classes from model architecture
            # Cannot determine classes without metadata, will need to be provided
            raise ValueError(
                "Model file doesn't contain class information. "
                "Please retrain your model with the updated training script to include class metadata."
            )
        
        # Mettre le modèle en mode évaluation
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"Classes disponibles: {list(self.label_mapping.keys())}")
    
    def _create_transform(self):
        """Crée les transformations pour le preprocessing des images"""
        self.transform = A.Compose([
            A.Resize(self.image_size[0], self.image_size[1]),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],  # Normalisation ImageNet
                std=[0.229, 0.224, 0.225],
                max_pixel_value=255.0
            ),
            ToTensorV2()
        ])
    
    def predict_image(self, image_path, top_k=None):
        """
        Fait une prédiction sur une image
        
        Args:
            image_path (str): Chemin vers l'image
            top_k (int, optional): Nombre de prédictions à retourner (défaut: toutes)
        
        Returns:
            dict: Résultats de la prédiction
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image non trouvée: {image_path}")
        
        try:
            # Charger et preprocesser l'image
            image = Image.open(image_path).convert('RGB')
            image_np = np.array(image)
            
            # Appliquer les transformations
            transformed = self.transform(image=image_np)
            image_tensor = transformed["image"].unsqueeze(0).to(self.device)  # Ajouter batch dimension
            
            # Faire la prédiction
            with torch.no_grad():
                outputs = self.model(image_tensor)
                probabilities = F.softmax(outputs, dim=1)[0]  # Probabilités normalisées
                
                # Trier par probabilité décroissante
                sorted_probs, sorted_indices = torch.sort(probabilities, descending=True)
            
            # Préparer les résultats
            results = {
                'image_path': image_path,
                'image_size': list(image.size),
                'model_input_size': list(self.image_size),
                'timestamp': datetime.now().isoformat(),
                'predictions': []
            }
            
            # Nombre de prédictions à retourner
            if top_k is None:
                top_k = len(self.idx_to_label)
            else:
                top_k = min(top_k, len(self.idx_to_label))
            
            # Ajouter les top-k prédictions
            for i in range(top_k):
                class_idx = sorted_indices[i].item()
                probability = sorted_probs[i].item()
                class_name = self.idx_to_label[class_idx]
                
                results['predictions'].append({
                    'class': class_name,
                    'confidence': probability,
                    'confidence_percent': probability * 100
                })
            
            # Ajouter la meilleure prédiction
            best_prediction = results['predictions'][0]
            results['best_prediction'] = {
                'class': best_prediction['class'],
                'confidence': best_prediction['confidence'],
                'confidence_percent': best_prediction['confidence_percent']
            }
            
            return results
            
        except Exception as e:
            raise Exception(f"Erreur lors de la prédiction: {e}")
    
    def predict_batch(self, image_paths, top_k=1):
        """
        Fait des prédictions sur plusieurs images
        
        Args:
            image_paths (list): Liste des chemins d'images
            top_k (int): Nombre de prédictions par image
        
        Returns:
            list: Liste des résultats de prédiction
        """
        results = []
        
        print(f"Prédiction sur {len(image_paths)} images...")
        
        for i, image_path in enumerate(image_paths, 1):
            try:
                result = self.predict_image(image_path, top_k=top_k)
                results.append(result)
                
                best = result['best_prediction']
                print(f"[{i:3d}/{len(image_paths)}] {os.path.basename(image_path):30} -> {best['class']:10} ({best['confidence_percent']:.1f}%)")
                
            except Exception as e:
                print(f"[{i:3d}/{len(image_paths)}] {os.path.basename(image_path):30} -> ERREUR: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e),
                    'timestamp': datetime.now().isoformat()
                })
        
        return results
    
    def save_results(self, results, output_path):
        """Sauvegarde les résultats dans un fichier JSON"""
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Résultats sauvegardés: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Prédiction d'images avec ResNet18")
    
    parser.add_argument('--model', type=str, required=True,
                       help='Chemin vers le modèle .pth')
    parser.add_argument('--image', type=str,
                       help='Chemin vers une image à prédire')
    parser.add_argument('--batch', type=str, nargs='+',
                       help='Chemins vers plusieurs images à prédire')
    parser.add_argument('--directory', type=str,
                       help='Dossier contenant les images à prédire')
    parser.add_argument('--top_k', type=int, default=3,
                       help='Nombre de prédictions à afficher (défaut: 3)')
    parser.add_argument('--output', type=str,
                       help='Fichier JSON pour sauvegarder les résultats')
    parser.add_argument('--device', type=str, default='auto', choices=['auto', 'cpu', 'cuda'],
                       help='Device à utiliser (défaut: auto)')
    
    args = parser.parse_args()
    
    # Vérifier les arguments
    if not any([args.image, args.batch, args.directory]):
        print("❌ Erreur: Vous devez spécifier --image, --batch, ou --directory")
        return
    
    try:
        # Initialiser le prédicteur
        predictor = ImagePredictor(args.model, device=args.device)
        
        # Collecter les images à prédire
        image_paths = []
        
        if args.image:
            image_paths = [args.image]
        elif args.batch:
            image_paths = args.batch
        elif args.directory:
            # Chercher toutes les images dans le dossier
            extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
            for filename in os.listdir(args.directory):
                if any(filename.lower().endswith(ext) for ext in extensions):
                    image_paths.append(os.path.join(args.directory, filename))
            
            if not image_paths:
                print(f"❌ Aucune image trouvée dans {args.directory}")
                return
        
        print(f"\n=== Prédictions ===")
        
        # Faire les prédictions
        if len(image_paths) == 1:
            # Prédiction unique avec affichage détaillé
            result = predictor.predict_image(image_paths[0], top_k=args.top_k)
            
            print(f"\n📸 Image: {result['image_path']}")
            print(f"📐 Taille originale: {result['image_size'][0]}x{result['image_size'][1]}")
            print(f"🔄 Taille modèle: {result['model_input_size'][0]}x{result['model_input_size'][1]}")
            
            best = result['best_prediction']
            print(f"\n🏆 Meilleure prédiction: {best['class']} ({best['confidence_percent']:.2f}%)")
            
            print(f"\n📊 Top {len(result['predictions'])} prédictions:")
            for i, pred in enumerate(result['predictions'], 1):
                print(f"  {i}. {pred['class']:12} : {pred['confidence_percent']:6.2f}%")
            
            results = [result]
        else:
            # Prédictions multiples
            results = predictor.predict_batch(image_paths, top_k=args.top_k)
        
        # Sauvegarder si demandé
        if args.output:
            predictor.save_results(results, args.output)
        
        print(f"\n✅ Terminé! {len(results)} image(s) traitée(s)")
        
    except Exception as e:
        print(f"❌ Erreur: {e}")


if __name__ == "__main__":
    main()