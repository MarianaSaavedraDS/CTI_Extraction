import numpy as np
import pandas as pd

# TensorFlow and Keras
from tensorflow import keras
from tensorflow.keras.optimizers import Adam

# Custom libraries
from libs.paths import models_folder
from libs import feature_extraction_lib as ftelib
from libs import unet_model as unet
import libs.config_unet as config_unet

def create_patches_no_labels(Features, Patch_Size, Stride):
    """
    Create overlapping patches from Features for ANN training.

    Parameters
    ----------
    Features : numpy.ndarray
        Input feature matrix of size (Total_Samples, Num_Features).
    Patch_Size : int
        The number of samples for each patch.
    Stride : int
        The number of samples to stride between patches.

    Raises
    ------
    ValueError
        Checks input errors.

    Returns
    -------
    Features_Patch : numpy.ndarray
        Patches of features of size (Num_Patches, Patch_Size, Num_Features).

    """
    total_samples = Features.shape[0]
    num_features = Features.shape[1]

    num_patches = int(np.floor((total_samples - Patch_Size) / Stride)) + 1
    adjusted_stride_samples = (
        total_samples - Patch_Size) / (num_patches - 1) if num_patches > 1 else Stride
    adjusted_stride_samples = int(round(adjusted_stride_samples))

    Features_Patch = np.zeros((num_patches, Patch_Size, num_features))

    for i in range(num_patches):
        start_idx = i * adjusted_stride_samples
        end_idx = start_idx + Patch_Size
        if end_idx > total_samples:
            start_idx = total_samples - Patch_Size
            end_idx = total_samples
        Features_Patch[i] = Features[start_idx:end_idx, :]

    return Features_Patch

def process_dataset_no_labels(data, patch_size, stride):
    """
    Process the dataset by extracting features, creating patches, and aggregating them.

    Parameters
    ----------
    data : numpy.ndarray
        Input data array where each row corresponds to a sample.
        The features are expected to be in columns 1 to 4.
    patch_size : int
        The number of samples in each patch.
    stride : int
        The number of samples to skip between the starts of consecutive patches.

    Returns
    -------
    all_features : numpy.ndarray
        Concatenated array of all feature patches with shape (total_patches, patch_size, num_features).

    Notes
    -----
    - This function iterates over each sample in the dataset, extracts the relevant features,
      and uses `create_patches_no_labels` to generate patches from them.
    - The patches from all samples are concatenated to form a single array of features.
    """
    all_features = []

    for i in range(data.shape[0]):
        
        features = np.stack(data[i, 0:4], axis=-1)
        features_patches = create_patches_no_labels(
            features, patch_size, stride)
        all_features.append(features_patches)

    all_features = np.concatenate(all_features, axis=0)
    return all_features

def process_ecg_features(dataset, FS, ecg_column_name='ECG Signal'):
    """
    Process ECG signals from a DataFrame by extracting features.

    Parameters:
        dataset (pd.DataFrame): DataFrame containing ECG signals.
        FS (int): Sampling frequency of the signals.
        ecg_column_name (str): Name of the column containing the ECG signal.

    Returns:
        pd.DataFrame: DataFrame with extracted ECG features.
    """

    processed_features = []

    for i, row in dataset.iterrows():
        try:
            # Get the median ECG beat from the specified column
            data = row.get(ecg_column_name)
            
            # Debug: Check data validity
            if not isinstance(data, np.ndarray) or data.size == 0:
                print(f"Patient ID {i}: Invalid ECG data")
                continue
            
            hilbert_env = ftelib.hilbert_envelope(
                data, fs_inicial=FS, fs_final=50)
            shannon_env = ftelib.shannon_envelopenergy(
                data, fs_inicial=FS, fs_final=50)
            homomorphic_env = ftelib.homomorphic_envelope(
                data, median_window=21, fs_inicial=FS, fs_final=50)
            hamming_env = ftelib.hamming_smooth_envelope(
                data, window_size=21, fs_inicial=FS, fs_final=50)
            
            # Organize and stack features
            features = np.column_stack((
                hilbert_env, shannon_env, homomorphic_env, hamming_env
            ))

            # Append features to the list
            processed_features.append({
                'Features': features
            })
        except Exception as e:
            print(f"Error proccessing Patient ID {i}: {e}")
            continue  # Skip the file
    # Create a new DataFrame with features
    features_df = pd.DataFrame(processed_features)
    return features_df

def process_pcg_features(df, pcg_column_name='PCG'):
    """
    Process PCG signals from a DataFrame by extracting features.

    Parameters:
        df (pd.DataFrame): Input DataFrame with PCG signal in one of the columns.
        pcg_column_name (str): Name of the column containing the PCG signal.

    Returns:
        pd.DataFrame: DataFrame with extracted features for each processed signal.
    """

    processed_features = []

    for i, row in df.iterrows():
        try:
            data = row[pcg_column_name]

            # Feature extraction
            # Homomorphic Envelope
            homomorphic = ftelib.homomorphic_envelope(data, 1000, 50)

            # CWT Scalogram Envelope
            cwt_morl = ftelib.c_wavelet_envelope(
                data, 1000, 50, interest_frequencies=[40, 200]
            )

            cwt_mexh = ftelib.c_wavelet_envelope(
                data, 1000, 50, wv_family='mexh',
                interest_frequencies=[40, 200]
            )

            # Hilbert Envelope
            hilbert_env = ftelib.hilbert_envelope(data, 1000, 50)

            # Organize and stack features
            features = np.column_stack((
                homomorphic, cwt_morl, cwt_mexh, hilbert_env
            ))

            # Append features to the list
            processed_features.append({
                'Features': features
            })
        except Exception as e:
            print(f"Error proccessing Patient ID {i}: {e}")
            continue  # Skip the file
    # Create a new DataFrame with features
    features_df = pd.DataFrame(processed_features)
    return features_df

def segment_ecg_data(df, ecg_column='ECG', ecg_fs=500):
    """
    Process ECG data using U-Net model for prediction.
    
    Args:
        df (pd.DataFrame): DataFrame containing ECG data
        ecg_column (str): Column name containing ECG data (default: 'Median Beat ECG')
        ecg_fs (int): ECG sampling frequency (default: 500)
    
    Returns:
        tuple: (ecg_reconstructed_labels, ecg_features_df) - predictions and features
    """
    
    # ---------------------------
    # Configuration
    # ---------------------------
    
    # Feature creation - values from config.py
    BATCH_SIZE = config_unet.BATCH_SIZE
    patch_size = config_unet.patch_size
    nch = config_unet.nch
    stride = config_unet.stride
    
    # ---------------------------
    # Segment ECG 
    # ---------------------------
    
    ## Feature Extraction
    
    ecg_features_df = process_ecg_features(df, ecg_fs, ecg_column_name=ecg_column)
    
    ecg_features_df['Hilbert'] = ecg_features_df['Features'].apply(lambda x: x[:, 0])
    ecg_features_df['Shannon'] = ecg_features_df['Features'].apply(lambda x: x[:, 1])
    ecg_features_df['Homomorphic'] = ecg_features_df['Features'].apply(lambda x: x[:, 2])
    ecg_features_df['Hamming'] = ecg_features_df['Features'].apply(lambda x: x[:, 3])
    ecg_features_df = ecg_features_df.drop(columns=['Features'])
    
    feature_data = ecg_features_df[['Hilbert', 'Shannon', 'Homomorphic', 'Hamming']].to_numpy()
    
    # Create patches and structures for NN training
    patched_features = process_dataset_no_labels(feature_data, patch_size, stride)
    
    # # Upload Model
    
    # U-NET architecture
    
    model = unet.arch_unet(nch, patch_size=patch_size)
    
    EPOCHS = 15
    learning_rate = 1e-4
    model.compile(optimizer=Adam(learning_rate=learning_rate), loss='categorical_crossentropy',
                  metrics=['CategoricalAccuracy', 'Precision', 'Recall'])
    
    # Define checkpoint path
    checkpoint_path = models_folder / "ecg_unet_weights" / "checkpoint.h5"
    
    model.load_weights(checkpoint_path)
    ecg_pred = model.predict(patched_features)
    
    # Reconstruct from patches
    
    # Get original lengths from validation data
    original_lengths = [len(seq) for seq in feature_data[:, 1]]
    ecg_reconstructed_labels = ftelib.reconstruct_original_data(
        ecg_pred, original_lengths, patch_size, stride)
    
    return ecg_reconstructed_labels, ecg_features_df

def segment_pcg_data(df, pcg_column='PCG', pcg_fs=1000):
    """
    Process PCG data using U-Net model for prediction.
    
    Args:
        df (pd.DataFrame): DataFrame containing PCG data
        pcg_column (str): Column name containing PCG data (default: 'Median Beat PCG')
        pcg_fs (int): PCG sampling frequency (default: 1000)
    
    Returns:
        tuple: (pcg_reconstructed_labels, pcg_features_df) - predictions and features
    """
    
    # ---------------------------
    # Configuration
    # ---------------------------
    
    # Feature creation - values from config.py
    BATCH_SIZE = config_unet.BATCH_SIZE
    patch_size = config_unet.patch_size
    nch = config_unet.nch
    stride = config_unet.stride
    
    # ---------------------------
    # Segment PCG
    # ---------------------------
    
    ## Feature Extraction
    
    pcg_features_df = process_pcg_features(df, pcg_column_name=pcg_column)
    
    pcg_features_df['Homomorphic'] = pcg_features_df['Features'].apply(lambda x: x[:, 0])
    pcg_features_df['CWT_Morl'] = pcg_features_df['Features'].apply(lambda x: x[:, 1])
    pcg_features_df['CWT_Mexh'] = pcg_features_df['Features'].apply(lambda x: x[:, 2])
    pcg_features_df['Hilbert_Env'] = pcg_features_df['Features'].apply(lambda x: x[:, 3])
    pcg_features_df = pcg_features_df.drop(columns=['Features'])
    
    # Convert the loaded DataFrames to numpy arrays
    feature_data = pcg_features_df[['Homomorphic', 'CWT_Morl',
                       'CWT_Mexh', 'Hilbert_Env']].to_numpy()
    
    # Create patches and structures for NN training
    patched_features = process_dataset_no_labels(feature_data, patch_size, stride)
    
    # # Upload Model
    
    # U-NET architecture
    
    # Define the model architecture
    model = unet.arch_unet(nch, patch_size=patch_size)
    
    # Compile the model (this is necessary even if you are not training)
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=1e-4), 
                  loss='categorical_crossentropy',
                  metrics=['CategoricalAccuracy', 'Precision', 'Recall'])
    
    
    # Define checkpoint path
    checkpoint_path = models_folder / "pcg_unet_weights" / "checkpoint_butter.h5"
    
    
    model.load_weights(checkpoint_path)
    val_test = model.predict(patched_features)
    
    # # Predictions
    # Inference pipeline
    pcg_pred = model.predict(patched_features)
    
    # Reconstruct from patches
    
    # Get original lengths from validation data
    original_lengths = [len(seq) for seq in feature_data[:, 1]]
    pcg_reconstructed_labels = ftelib.reconstruct_original_data(
        pcg_pred, original_lengths, patch_size, stride)
    
    return pcg_reconstructed_labels, pcg_features_df