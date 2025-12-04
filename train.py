import os
import json
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import Wav2Vec2FeatureExtractor
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
import seaborn as sns
import kagglehub

from dataset import CoswaraDataset, create_data_splits
from model import IllnessDetectionModel


def train_epoch(model, dataloader, criterion, optimizer, device, phase="train"):
    """Train or validate for one epoch."""
    model.train() if phase == "train" else model.eval()
    
    total_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.set_grad_enabled(phase == "train"):
        for batch in tqdm(dataloader, desc=f"{phase.capitalize()}"):
            input_values = batch['input_values'].to(device)
            labels = batch['label'].to(device)
            
            # Forward pass
            logits = model(input_values)
            loss = criterion(logits, labels)
            
            # Backward pass (only in training)
            if phase == "train":
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            
            # Accumulate metrics
            total_loss += loss.item()
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='binary')
    
    return avg_loss, accuracy, f1


def evaluate_test_set(model, dataloader, criterion, device, output_dir):
    """Evaluate on test set and save results."""
    model.eval()
    
    all_preds = []
    all_labels = []
    all_probs = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Test"):
            input_values = batch['input_values'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(input_values)
            probs = torch.softmax(logits, dim=1)
            preds = torch.argmax(logits, dim=1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
            all_probs.extend(probs[:, 1].cpu().numpy())  # Probability of class 1 (ill)
    
    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='binary')
    cm = confusion_matrix(all_labels, all_preds)
    
    # Save results
    results = {
        'accuracy': float(accuracy),
        'f1_score': float(f1),
        'confusion_matrix': cm.tolist()
    }
    
    results_path = os.path.join(output_dir, 'test_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # Save confusion matrix visualization
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Healthy', 'Ill'], 
                yticklabels=['Healthy', 'Ill'])
    plt.title('Confusion Matrix - Test Set')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'))
    plt.close()
    
    print(f"\nTest Set Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"Confusion Matrix:\n{cm}")
    
    return results


def download_coswara_dataset():
    """
    Download Coswara dataset using kagglehub with progress visualization.
    Returns the path to the downloaded dataset.
    """
    dataset_name = "janashreeananthan/coswara"
    
    print("=" * 70)
    print(" " * 15 + "Downloading Coswara Dataset from Kaggle")
    print("=" * 70)
    print(f"Dataset: {dataset_name}")
    print("\nNote: This may take several minutes depending on your internet connection.")
    print("The dataset will be cached for future use.\n")
    
    try:
        # Check if dataset is already downloaded by trying to access it
        # kagglehub caches datasets, so we check if it exists first
        print("Checking for cached dataset...")
        
        # Download with progress indication
        print("Starting download...\n")
        
        # kagglehub doesn't expose direct progress, so we show a spinner
        import time
        import sys
        import threading
        
        # Spinner characters for visual feedback
        spinner_chars = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        
        # Use a thread to show progress while downloading
        download_complete = threading.Event()
        spinner_state = {'idx': 0}  # Use dict to share state between threads
        
        def show_progress():
            """Show animated spinner while download is in progress."""
            while not download_complete.is_set():
                char = spinner_chars[spinner_state['idx'] % len(spinner_chars)]
                # Show progress with file size estimate (we don't know actual size)
                sys.stdout.write(f'\r{char} Downloading dataset files... (this may take a while)')
                sys.stdout.flush()
                spinner_state['idx'] = (spinner_state['idx'] + 1) % len(spinner_chars)
                time.sleep(0.15)
        
        # Start progress indicator
        progress_thread = threading.Thread(target=show_progress, daemon=True)
        progress_thread.start()
        
        try:
            # Perform the actual download
            # kagglehub will handle the download and show its own progress if available
            path = kagglehub.dataset_download(dataset_name)
            download_complete.set()
            
            # Wait a bit for the thread to finish
            time.sleep(0.2)
            
            # Clear progress line and show completion
            sys.stdout.write('\r' + ' ' * 70 + '\r')  # Clear line
            print("✓" + " " * 2 + "Download complete!")
            print("✓" + " " * 2 + f"Dataset saved to: {path}")
            print("=" * 70 + "\n")
            
            return path
            
        except Exception as e:
            download_complete.set()
            time.sleep(0.2)
            sys.stdout.write('\r' + ' ' * 70 + '\r')  # Clear line
            raise e
            
    except Exception as e:
        print(f"\n✗ Error downloading dataset: {e}")
        print("\n" + "=" * 70)
        print("Troubleshooting:")
        print("=" * 70)
        print("1. Make sure you have Kaggle credentials configured:")
        print("   - Set KAGGLE_USERNAME and KAGGLE_KEY environment variables, or")
        print("   - Place kaggle.json in ~/.kaggle/ directory")
        print("2. Check your internet connection")
        print("3. Verify the dataset name is correct")
        print("4. Make sure you have accepted the dataset terms on Kaggle")
        print("=" * 70)
        raise


def main():
    parser = argparse.ArgumentParser(description='Train wav2vec2 model on Coswara dataset')
    parser.add_argument('--dataset_root', type=str, default=None,
                       help='Root directory of Coswara dataset. If not provided, will download automatically using kagglehub.')
    parser.add_argument('--output_dir', type=str, default='../models',
                       help='Directory to save models and logs')
    parser.add_argument('--batch_size', type=int, default=8,
                       help='Batch size for training')
    parser.add_argument('--num_epochs', type=int, default=10,
                       help='Total number of training epochs')
    parser.add_argument('--freeze_epochs', type=int, default=5,
                       help='Number of epochs to freeze encoder')
    parser.add_argument('--lr_head', type=float, default=1e-4,
                       help='Learning rate for classifier head training')
    parser.add_argument('--lr_full', type=float, default=1e-5,
                       help='Learning rate for full model fine-tuning')
    parser.add_argument('--hidden_dim', type=int, default=256,
                       help='Hidden dimension for classification head')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout probability')
    parser.add_argument('--audio_type', type=str, default=None,
                       help='Optional: filter by audio type (e.g., cough, breathing-fast)')
    parser.add_argument('--max_length', type=float, default=10.0,
                       help='Maximum audio length in seconds')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu). Auto-detects if not specified')
    
    args = parser.parse_args()
    
    # Download dataset if not provided
    if args.dataset_root is None or not os.path.exists(args.dataset_root):
        if args.dataset_root is None:
            print("Dataset root not provided. Downloading from Kaggle...")
        else:
            print(f"Dataset root '{args.dataset_root}' does not exist. Downloading from Kaggle...")
        args.dataset_root = download_coswara_dataset()
    else:
        print(f"Using existing dataset at: {args.dataset_root}")
    
    # Set device
    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Create output directories
    os.makedirs(args.output_dir, exist_ok=True)
    logs_dir = os.path.join(args.output_dir, 'logs')
    eval_dir = os.path.join(args.output_dir, 'evaluation')
    os.makedirs(logs_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)
    
    # Initialize feature extractor
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")
    
    # Load dataset
    print("Loading dataset...")
    full_dataset = CoswaraDataset(
        dataset_root=args.dataset_root,
        feature_extractor=feature_extractor,
        audio_type=args.audio_type,
        max_length=args.max_length
    )
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = create_data_splits(full_dataset)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=2)
    
    # Initialize model
    print("Initializing model...")
    model = IllnessDetectionModel(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    ).to(device)
    
    # Loss function
    criterion = nn.CrossEntropyLoss()
    
    # Training logs
    logs = []
    best_val_f1 = 0.0
    best_epoch = 0
    
    # Training loop
    print("\nStarting training...")
    for epoch in range(1, args.num_epochs + 1):
        print(f"\nEpoch {epoch}/{args.num_epochs}")
        
        # Phase 1: Freeze encoder, train only classifier head
        if epoch <= args.freeze_epochs:
            print("Phase 1: Training classifier head only (encoder frozen)")
            model.freeze_encoder()
            optimizer = torch.optim.AdamW(
                model.get_classifier_parameters(),
                lr=args.lr_head
            )
        # Phase 2: Unfreeze encoder, fine-tune entire model
        else:
            print("Phase 2: Fine-tuning entire model (encoder unfrozen)")
            model.unfreeze_encoder()
            optimizer = torch.optim.AdamW(
                model.get_all_parameters(),
                lr=args.lr_full
            )
        
        # Train
        train_loss, train_acc, train_f1 = train_epoch(
            model, train_loader, criterion, optimizer, device, phase="train"
        )
        
        # Validate
        val_loss, val_acc, val_f1 = train_epoch(
            model, val_loader, criterion, optimizer, device, phase="val"
        )
        
        # Log metrics
        log_entry = {
            'epoch': epoch,
            'train_loss': train_loss,
            'train_accuracy': train_acc,
            'train_f1': train_f1,
            'val_loss': val_loss,
            'val_accuracy': val_acc,
            'val_f1': val_f1,
            'phase': 'head_only' if epoch <= args.freeze_epochs else 'full_model'
        }
        logs.append(log_entry)
        
        print(f"Train - Loss: {train_loss:.4f}, Acc: {train_acc:.4f}, F1: {train_f1:.4f}")
        print(f"Val   - Loss: {val_loss:.4f}, Acc: {val_acc:.4f}, F1: {val_f1:.4f}")
        
        # Save best model
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_model_path = os.path.join(args.output_dir, 'best_model.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_f1': val_f1,
                'val_acc': val_acc,
            }, best_model_path)
            print(f"Saved best model (F1: {val_f1:.4f})")
    
    # Save training logs
    logs_path = os.path.join(logs_dir, 'training_logs.json')
    with open(logs_path, 'w') as f:
        json.dump(logs, f, indent=2)
    
    # Load best model for test evaluation
    print(f"\nLoading best model from epoch {best_epoch}...")
    checkpoint = torch.load(os.path.join(args.output_dir, 'best_model.pt'))
    model.load_state_dict(checkpoint['model_state_dict'])
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    evaluate_test_set(model, test_loader, criterion, device, eval_dir)
    
    print(f"\nTraining complete! Best model saved to {args.output_dir}/best_model.pt")
    print(f"Training logs saved to {logs_path}")
    print(f"Test evaluation saved to {eval_dir}/")


if __name__ == '__main__':
    main()

