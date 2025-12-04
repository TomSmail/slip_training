import os
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset
from transformers import Wav2Vec2FeatureExtractor
import librosa
from typing import List, Tuple, Optional
import glob
import tarfile
import shutil


class CoswaraDataset(Dataset):
    """
    Dataset loader for Coswara dataset.
    Loads audio files, resamples to 16kHz, and assigns binary labels based on metadata.
    """
    
    def __init__(
        self,
        dataset_root: str,
        feature_extractor: Wav2Vec2FeatureExtractor,
        audio_type: Optional[str] = None,
        max_length: float = 10.0,
        sample_rate: int = 16000
    ):
        """
        Args:
            dataset_root: Root directory containing date folders (e.g., 2020-04-13/)
            feature_extractor: Wav2Vec2FeatureExtractor instance
            audio_type: Optional filter for audio type (e.g., 'cough', 'breathing-fast')
                       If None, uses all available audio files
            max_length: Maximum audio length in seconds (longer audios will be truncated)
            sample_rate: Target sample rate for resampling (default 16kHz)
        """
        self.dataset_root = dataset_root
        self.feature_extractor = feature_extractor
        self.audio_type = audio_type
        self.max_length = max_length
        self.sample_rate = sample_rate
        
        # Load all samples
        self.samples = self._load_dataset()
        
    def _load_dataset(self) -> List[Tuple[str, int]]:
        """
        Parse all date folders, read CSV metadata, and create sample list.
        Returns list of (audio_path, label) tuples.
        """
        samples = []
        
        # Find all date folders (Coswara uses YYYYMMDD format, e.g., 20200413)
        date_folders = sorted([d for d in os.listdir(self.dataset_root) 
                              if os.path.isdir(os.path.join(self.dataset_root, d)) 
                              and (d.startswith('2020') or d.startswith('2021'))])
        
        print(f"Found {len(date_folders)} date folders")
        
        for date_folder in date_folders:
            folder_path = os.path.join(self.dataset_root, date_folder)
            
            # Extract tar files if they exist and haven't been extracted
            self._extract_tar_files(folder_path, date_folder)
            
            # Find CSV metadata file
            csv_files = glob.glob(os.path.join(folder_path, '*.csv'))
            if not csv_files:
                print(f"Warning: No CSV file found in {date_folder}")
                continue
                
            csv_path = csv_files[0]  # Assume one CSV per folder
            
            try:
                # Read metadata CSV
                df = pd.read_csv(csv_path)
                print(f"Processing {date_folder}: {len(df)} participants in CSV")
                
                # First, check if any WAV files exist at all
                all_wav_files = glob.glob(os.path.join(folder_path, '**/*.wav'), recursive=True)
                all_wav_files.extend(glob.glob(os.path.join(folder_path, '*.wav')))
                all_wav_files = list(set(all_wav_files))
                
                if len(all_wav_files) == 0:
                    print(f"  Warning: No WAV files found in {date_folder} (may need extraction)")
                else:
                    print(f"  Found {len(all_wav_files)} total WAV files in {date_folder}")
                    # Show sample filenames and first participant ID for debugging
                    if len(all_wav_files) > 0:
                        sample_wav = os.path.basename(all_wav_files[0])
                        first_participant_id = self._get_participant_id(df.iloc[0], 0) if len(df) > 0 else "N/A"
                        print(f"    Sample WAV filename: {sample_wav}")
                        print(f"    First participant ID: {first_participant_id}")
                
                # Process each row in the CSV
                participants_with_audio = 0
                for idx, row in df.iterrows():
                    # Determine label: 1 if infected or has symptoms, else 0
                    label = self._assign_label(row)
                    
                    # Find audio files for this participant
                    # CSV typically has a column identifying the participant (e.g., 'id', 'fname', etc.)
                    # Audio files might be named with participant identifier
                    participant_id = self._get_participant_id(row, idx)
                    
                    # Find matching audio files
                    audio_files = self._find_audio_files(folder_path, participant_id)
                    
                    if not audio_files:
                        continue
                    
                    participants_with_audio += 1
                    # Add all audio files for this participant
                    for audio_path in audio_files:
                        samples.append((audio_path, label))
                
                if participants_with_audio == 0:
                    print(f"  Warning: No audio files matched for any participants in {date_folder}")
                    if len(all_wav_files) > 0:
                        print(f"    (But {len(all_wav_files)} WAV files exist - ID matching may be incorrect)")
                else:
                    print(f"  Found audio for {participants_with_audio}/{len(df)} participants")
                        
            except Exception as e:
                print(f"Error processing {date_folder}: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print(f"\nLoaded {len(samples)} audio samples total")
        return samples
    
    def _assign_label(self, row: pd.Series) -> int:
        """
        Assign label based on metadata.
        Label = 1 if infected OR has symptoms, else 0.
        
        Coswara CSV columns:
        - covid_status: 'healthy', 'resp_illness_not_identified', 'no_resp_illness_exposed', etc.
        - fever: True/False or empty
        - Other symptom columns: diabetes, asthma, smoker, ht (hypertension), etc.
        """
        # Check for COVID infection status (covid_status column)
        if 'covid_status' in row and pd.notna(row['covid_status']):
            status = str(row['covid_status']).lower()
            # Not healthy = has some illness
            if status != 'healthy':
                return 1
        
        # Check for fever (common symptom indicator)
        if 'fever' in row and pd.notna(row['fever']):
            fever_val = str(row['fever']).lower()
            if fever_val in ['true', '1', 'yes', 'y']:
                return 1
        
        # Check for other symptom/condition indicators
        symptom_indicators = ['diabetes', 'asthma', 'smoker', 'ht', 'cough', 'cold', 
                              'pneumonia', 'ihd', 'cld']  # Common columns in Coswara
        for col in symptom_indicators:
            if col in row and pd.notna(row[col]):
                val = str(row[col]).lower()
                if val in ['true', '1', 'yes', 'y']:
                    return 1
        
        # Check for any column with 'symptom' in name
        for col in row.index:
            if 'symptom' in col.lower() and pd.notna(row[col]):
                val = str(row[col]).lower()
                if val not in ['no', 'none', 'false', '0', '']:
                    return 1
        
        return 0
    
    def _get_participant_id(self, row: pd.Series, idx: int) -> str:
        """
        Extract participant identifier from CSV row.
        Tries common column names, falls back to row index.
        """
        id_cols = ['id', 'fname', 'filename', 'participant_id', 'name']
        for col in id_cols:
            if col in row and pd.notna(row[col]):
                return str(row[col])
        return f"sample_{idx}"
    
    def _extract_tar_files(self, folder_path: str, date_folder: str):
        """
        Extract tar.gz files if they exist and haven't been extracted yet.
        Coswara dataset has split tar files that need to be combined and extracted.
        """
        # Check if tar files exist
        tar_files = sorted(glob.glob(os.path.join(folder_path, '*.tar.gz.*')))
        if not tar_files:
            # Also check for .tar. files (some dates use .tar instead of .tar.gz)
            tar_files = sorted(glob.glob(os.path.join(folder_path, '*.tar.*')))
        
        if not tar_files:
            return  # No tar files to extract
        
        # Check if already extracted (look for WAV files or extracted directories)
        wav_files = glob.glob(os.path.join(folder_path, '**/*.wav'), recursive=True)
        if len(wav_files) > 0:
            return  # Already extracted
        
        print(f"  Extracting tar files for {date_folder}...")
        
        try:
            # Determine tar file pattern
            if tar_files[0].endswith('.tar.gz.aa'):
                # Split tar.gz files - need to combine first
                output_tar = os.path.join(folder_path, f'{date_folder}.tar.gz')
                
                # Combine split files
                print(f"    Combining {len(tar_files)} split files...")
                with open(output_tar, 'wb') as outfile:
                    for tar_file in sorted(tar_files):
                        with open(tar_file, 'rb') as infile:
                            shutil.copyfileobj(infile, outfile)
                
                # Extract combined tar.gz
                print(f"    Extracting {output_tar}...")
                try:
                    with tarfile.open(output_tar, 'r:gz') as tar:
                        tar.extractall(folder_path)
                    print(f"    Extraction complete for {date_folder}")
                except tarfile.ReadError:
                    # Try as regular tar (not gzipped)
                    print("    Retrying as non-gzipped tar...")
                    with tarfile.open(output_tar, 'r:') as tar:
                        tar.extractall(folder_path)
                    print(f"    Extraction complete for {date_folder}")
                
            elif tar_files[0].endswith('.tar.aa'):
                # Split tar files (not gzipped)
                output_tar = os.path.join(folder_path, f'{date_folder}.tar')
                
                # Combine split files
                print(f"    Combining {len(tar_files)} split files...")
                with open(output_tar, 'wb') as outfile:
                    for tar_file in sorted(tar_files):
                        with open(tar_file, 'rb') as infile:
                            shutil.copyfileobj(infile, outfile)
                
                # Extract combined tar
                print(f"    Extracting {output_tar}...")
                with tarfile.open(output_tar, 'r:') as tar:
                    tar.extractall(folder_path)
                print(f"    Extraction complete for {date_folder}")
            
            # Verify extraction worked
            wav_files_after = glob.glob(os.path.join(folder_path, '**/*.wav'), recursive=True)
            if len(wav_files_after) > 0:
                print(f"    Found {len(wav_files_after)} WAV files after extraction")
            else:
                print(f"    Warning: No WAV files found after extraction")
            
        except Exception as e:
            print(f"    Warning: Failed to extract {date_folder}: {e}")
            import traceback
            traceback.print_exc()
    
    def _find_audio_files(self, folder_path: str, participant_id: str) -> List[str]:
        """
        Find audio files matching the participant ID.
        Coswara audio files are typically in subdirectories after extraction.
        If audio_type is specified, filter by that type.
        """
        # Find all WAV files recursively (in case they're in subdirectories)
        wav_files = glob.glob(os.path.join(folder_path, '**/*.wav'), recursive=True)
        
        # Also check directly in folder
        wav_files.extend(glob.glob(os.path.join(folder_path, '*.wav')))
        
        # Remove duplicates
        wav_files = list(set(wav_files))
        
        if not wav_files:
            return []
        
        # Coswara audio files are typically organized in subdirectories named after participant IDs
        # The structure is usually: folder_path/participant_id/audio_type.wav
        # OR: folder_path/participant_id_audio_type.wav
        
        # Strategy 1: Look for subdirectories named with participant_id
        participant_dir = os.path.join(folder_path, participant_id)
        if os.path.isdir(participant_dir):
            dir_wav_files = glob.glob(os.path.join(participant_dir, '*.wav'))
            if dir_wav_files:
                matching_files = dir_wav_files
            else:
                # Also check subdirectories within participant directory
                matching_files = glob.glob(os.path.join(participant_dir, '**/*.wav'), recursive=True)
        else:
            matching_files = []
        
        # Strategy 2: If no directory match, try filename matching
        if not matching_files:
            # Filter by participant ID (filename or path contains participant_id)
            matching_files = [f for f in wav_files if participant_id in f]
        
        # Strategy 3: Try partial matching if full ID doesn't work
        if not matching_files:
            # Use first 8-10 characters of participant_id as pattern
            for pattern_len in [10, 8, 6]:
                if len(participant_id) >= pattern_len:
                    pattern = participant_id[:pattern_len]
                    matching_files = [f for f in wav_files if pattern in f]
                    if matching_files:
                        break
        
        # Strategy 4: If still no matches, check if files are in a common pattern
        # Some Coswara datasets have all files in one folder with participant_id in filename
        if not matching_files:
            # Try matching by any substring of participant_id
            for i in range(len(participant_id) - 4):
                pattern = participant_id[i:i+8]
                matching_files = [f for f in wav_files if pattern in os.path.basename(f)]
                if matching_files:
                    break
        
        # Filter by audio_type if specified
        # Coswara audio types: breathing-fast, breathing-slow, cough-deep, cough-shallow,
        # vowel-a, vowel-i, vowel-o, counting-fast, counting-normal
        if self.audio_type:
            matching_files = [f for f in matching_files 
                            if self.audio_type.lower() in os.path.basename(f).lower()]
        
        return matching_files
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> dict:
        """
        Load and process a single audio sample.
        """
        audio_path, label = self.samples[idx]
        
        try:
            # Load audio file
            audio, sr = librosa.load(audio_path, sr=None)
            
            # Resample to target sample rate if needed
            if sr != self.sample_rate:
                audio = librosa.resample(audio, orig_sr=sr, target_sr=self.sample_rate)
            
            # Truncate or pad to max_length
            max_samples = int(self.max_length * self.sample_rate)
            if len(audio) > max_samples:
                audio = audio[:max_samples]
            else:
                # Pad with zeros if shorter
                audio = np.pad(audio, (0, max_samples - len(audio)), mode='constant')
            
            # Extract features using Wav2Vec2FeatureExtractor
            inputs = self.feature_extractor(
                audio,
                sampling_rate=self.sample_rate,
                return_tensors="pt",
                padding=True
            )
            
            return {
                'input_values': inputs['input_values'].squeeze(0),
                'label': torch.tensor(label, dtype=torch.long)
            }
            
        except Exception as e:
            print(f"Error loading {audio_path}: {e}")
            # Return a dummy sample on error
            dummy_audio = np.zeros(int(self.max_length * self.sample_rate))
            inputs = self.feature_extractor(
                dummy_audio,
                sampling_rate=self.sample_rate,
                return_tensors="pt",
                padding=True
            )
            return {
                'input_values': inputs['input_values'].squeeze(0),
                'label': torch.tensor(0, dtype=torch.long)
            }


def create_data_splits(
    dataset: CoswaraDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42
) -> Tuple[torch.utils.data.Subset, torch.utils.data.Subset, torch.utils.data.Subset]:
    """
    Split dataset into train, validation, and test sets with stratification.
    """
    from sklearn.model_selection import train_test_split
    
    if len(dataset) == 0:
        raise ValueError("Dataset is empty! No audio samples were found. "
                        "Please check that:\n"
                        "1. Tar files have been extracted\n"
                        "2. Audio files exist in the dataset directories\n"
                        "3. Participant IDs in CSV match audio filenames")
    
    # Extract labels for stratification
    labels = [sample[1] for sample in dataset.samples]
    
    # First split: train vs (val + test)
    train_indices, temp_indices = train_test_split(
        range(len(dataset)),
        test_size=(val_ratio + test_ratio),
        stratify=labels,
        random_state=random_seed
    )
    
    # Second split: val vs test
    val_labels = [labels[i] for i in temp_indices]
    val_indices, test_indices = train_test_split(
        temp_indices,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=val_labels,
        random_state=random_seed
    )
    
    train_dataset = torch.utils.data.Subset(dataset, train_indices)
    val_dataset = torch.utils.data.Subset(dataset, val_indices)
    test_dataset = torch.utils.data.Subset(dataset, test_indices)
    
    print(f"Train samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    print(f"Test samples: {len(test_dataset)}")
    
    return train_dataset, val_dataset, test_dataset

