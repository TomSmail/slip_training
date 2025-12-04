import argparse
import torch
import numpy as np
import librosa
from transformers import Wav2Vec2FeatureExtractor
from model import IllnessDetectionModel


def load_audio(file_path: str, sample_rate: int = 16000, max_length: float = 10.0) -> np.ndarray:
    """
    Load and preprocess audio file.
    
    Args:
        file_path: Path to WAV file
        sample_rate: Target sample rate (16kHz for wav2vec2)
        max_length: Maximum audio length in seconds
    
    Returns:
        Preprocessed audio array
    """
    # Load audio
    audio, sr = librosa.load(file_path, sr=None)
    
    # Resample to target sample rate if needed
    if sr != sample_rate:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=sample_rate)
    
    # Truncate or pad to max_length
    max_samples = int(max_length * sample_rate)
    if len(audio) > max_samples:
        audio = audio[:max_samples]
    else:
        # Pad with zeros if shorter
        audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
    
    return audio


def predict_illness_probability(
    model: IllnessDetectionModel,
    feature_extractor: Wav2Vec2FeatureExtractor,
    audio_path: str,
    device: torch.device
) -> float:
    """
    Predict probability that the user is ill.
    
    Args:
        model: Trained IllnessDetectionModel
        feature_extractor: Wav2Vec2FeatureExtractor
        audio_path: Path to WAV file
        device: Device to run inference on
    
    Returns:
        Probability of being ill (class 1)
    """
    # Load and preprocess audio
    audio = load_audio(audio_path)
    
    # Extract features
    inputs = feature_extractor(
        audio,
        sampling_rate=16000,
        return_tensors="pt",
        padding=True
    )
    
    # Move to device
    input_values = inputs['input_values'].to(device)
    
    # Run inference
    model.eval()
    with torch.no_grad():
        logits = model(input_values)
        probs = torch.softmax(logits, dim=1)
        illness_prob = probs[0, 1].item()  # Probability of class 1 (ill)
    
    return illness_prob


def main():
    parser = argparse.ArgumentParser(description='Inference script for illness detection')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint (.pt file)')
    parser.add_argument('--audio_path', type=str, required=True,
                       help='Path to WAV audio file for inference')
    parser.add_argument('--hidden_dim', type=int, default=256,
                       help='Hidden dimension used during training (must match model)')
    parser.add_argument('--dropout', type=float, default=0.1,
                       help='Dropout used during training (must match model)')
    parser.add_argument('--device', type=str, default=None,
                       help='Device to use (cuda/cpu). Auto-detects if not specified')
    
    args = parser.parse_args()
    
    # Set device
    if args.device is None:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Initialize model
    print("Loading model...")
    model = IllnessDetectionModel(
        hidden_dim=args.hidden_dim,
        dropout=args.dropout
    ).to(device)
    
    # Load checkpoint
    checkpoint = torch.load(args.model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"Loaded model from epoch {checkpoint.get('epoch', 'unknown')}")
    
    # Initialize feature extractor
    feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/wav2vec2-base")
    
    # Run inference
    print(f"Processing audio: {args.audio_path}")
    illness_prob = predict_illness_probability(
        model, feature_extractor, args.audio_path, device
    )
    
    # Output result
    print(f"\nIllness Probability: {illness_prob:.4f}")
    print(f"Prediction: {'Ill' if illness_prob > 0.5 else 'Healthy'}")
    print(f"Confidence: {max(illness_prob, 1 - illness_prob):.2%}")


if __name__ == '__main__':
    main()

