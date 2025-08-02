import numpy as np
import matplotlib.pyplot as plt
import neurokit2 as nk
import pandas as pd
from scipy import signal
from libs import preprocessing_lib as pplib
from typing import List, Dict, Tuple, Optional

def calculate_median_rr_per_recording(r_peak_df: pd.DataFrame, ecg_fs: int) -> Dict[int, float]:
    """
    Calculate median RR intervals for each recording.
    
    Args:
        r_peak_df: DataFrame with R-peak detection results.
        ecg_fs: ECG sampling frequency.
        
    Returns:
        Dictionary mapping recording index to median RR interval in seconds.
    """
    median_rr_dict = {}
    for idx, row in r_peak_df.iterrows():
        r_peaks = row['r_peaks_nk']
        
        if len(r_peaks) > 1:
            # Calculate RR intervals in samples and convert to seconds
            rr_intervals_seconds = np.diff(r_peaks) / ecg_fs
            median_rr = np.median(rr_intervals_seconds)
            median_rr_dict[idx] = median_rr
        else:
            # Fallback to a typical RR interval if not enough peaks are found
            median_rr_dict[idx] = 0.8
            
    return median_rr_dict

def median_heartbeat_ecg(ecg_signal, R_peaks, sampling_rate, pre_fraction=0.4, post_fraction=1):
    """
    Calculate the median heartbeat by extracting windows around each R-peak.
    
    Parameters:
    ecg_signal : numpy array
        The raw ECG signal.
    R_peaks : numpy array
        The R-peak locations.
    sampling_rate : int
        The sampling rate of the ECG signal (in Hz).
    pre_fraction : float
        Fraction of the window before the R-peak to include.
    post_fraction : float
        Fraction of the window after the R-peak to include.
    
    Returns:
    med_beat : numpy array
        The median heartbeat signal.
    beats_matrix : numpy array
        Matrix with each column representing an individual heartbeat.
    median_RR : float
        The median RR interval in samples.
    """
    # Calculate the window size for each heartbeat
    pre_samples = int(pre_fraction * sampling_rate)  # Samples before the R-peak
    post_samples = int(post_fraction * sampling_rate)  # Samples after the R-peak

    # Initialize lists to store the extracted beats
    beats_matrix = []

    # Extract windows around each R-peak
    for peak in R_peaks:
        # Define the window before and after the R-peak
        start = peak - pre_samples
        end = peak + post_samples

        # Ensure the window is within bounds of the signal
        if start < 0 or end > len(ecg_signal):
            continue

        # Extract the ECG segment
        beat = ecg_signal[start:end]
        beats_matrix.append(beat)

    # Convert the list to a numpy array for easier manipulation
    beats_matrix = np.array(beats_matrix)

    # Calculate the median heartbeat across all extracted beats
    if beats_matrix.size == 0:
        return None, None, None  # Return None if no beats were extracted

    # Median across all beats (axis 0 averages each point in the heartbeat window)
    med_beat = np.median(beats_matrix, axis=0)

    # Calculate the RR intervals (in samples) between successive R-peaks
    rr_intervals = np.diff(R_peaks)

    # Calculate the median RR interval (in samples)
    median_RR = np.median(rr_intervals)
    
    return med_beat, beats_matrix, median_RR


def median_heartbeat_pcg(pcg_signal, ecg_R_peaks, ecg_sampling_rate=500, pcg_sampling_rate=1000, pre_window_sec=0.4, post_window_sec=1.0):
    """
    Compute the median heartbeat for a PCG signal using ECG-based segmentation with fixed window durations.
    
    Parameters:
    pcg_signal : numpy array
        Raw PCG signal.
    ecg_R_peaks : numpy array
        Indices of detected R-peaks in the ECG signal.
    ecg_sampling_rate : int
        Sampling rate of the ECG signal (default 500 Hz).
    pcg_sampling_rate : int
        Sampling rate of the PCG signal (default 1000 Hz).
    pre_window_sec : float
        Time in seconds to include before the R-peak (default 0.4s).
    post_window_sec : float
        Time in seconds to include after the R-peak (default 1.0s).

    Returns:
    med_beat_pcg : numpy array
        The median heartbeat waveform for the PCG signal.
    beats_matrix_pcg : 2D numpy array
        Matrix containing all extracted PCG beats row-wise.
    """
    if len(ecg_R_peaks) < 2:
        raise ValueError("At least two R-peaks are required to calculate RR intervals.")
    
    # Convert time windows to PCG samples
    pre_window_pcg = int(pre_window_sec * pcg_sampling_rate)
    post_window_pcg = int(post_window_sec * pcg_sampling_rate)
    
    beat_length_pcg = pre_window_pcg + post_window_pcg
    beats_matrix_pcg = []
    
    for R_ecg in ecg_R_peaks:
        # Convert R-peak location from ECG to PCG sampling rate
        R_pcg = int(R_ecg * (pcg_sampling_rate / ecg_sampling_rate))
        start_pcg = R_pcg - pre_window_pcg
        end_pcg = R_pcg + post_window_pcg
        
        # Check if the current segment is within bounds
        if start_pcg < 0 or end_pcg > len(pcg_signal):
            continue  # Skip beats that exceed signal boundaries
        
        beat_segment = pcg_signal[start_pcg:end_pcg]
        if len(beat_segment) != beat_length_pcg:
            continue  # Ensure all beats have the exact required length
        
        beats_matrix_pcg.append(beat_segment)
    
    if not beats_matrix_pcg:
        raise ValueError("No valid beats extracted from PCG.")
    
    beats_matrix_pcg = np.array(beats_matrix_pcg)
    
    # Compute the median beat
    med_beat_pcg = np.median(beats_matrix_pcg, axis=0)
        
    return med_beat_pcg, beats_matrix_pcg

def plot_median_heartbeat_pcg(beats_matrix_pcg, med_beat_pcg):
    plt.figure(figsize=(12, 5))
    
    # Plot all individual PCG beats in light gray
    for i in range(beats_matrix_pcg.shape[0]):
        plt.plot(beats_matrix_pcg[i, :], color='gray', alpha=0.3)
    
    # Plot median PCG beat in blue
    plt.plot(med_beat_pcg, color='blue', linewidth=2, label="Median Beat (PCG)")
    
    plt.xlabel("Samples")
    plt.ylabel("PCG Amplitude")
    plt.title("Median Heartbeat Based on ECG Segments in PCG Signal")
    plt.legend()
    plt.show()
    
def plot_median_heartbeat_ecg(beats_matrix, med_beat):
    plt.figure(figsize=(12, 5))

    # Plot all individual beats in light gray
    for i in range(beats_matrix.shape[0]):
        plt.plot(beats_matrix[i, :], color='gray', alpha=0.3)

    # Plot median beat in blue
    plt.plot(med_beat, color='blue', linewidth=2, label="Median Beat")

    plt.xlabel("Samples")
    plt.ylabel("ECG Amplitude")
    plt.title("Median Heartbeat Based on RR Interval")
    plt.legend()
    plt.show()
    
def detect_r_peaks_neurokit(signals_df, ecg_column='ECG Signal', ecg_fs=500):
    """
    Detect R-peaks using NeuroKit2 for all ECG signals in a DataFrame.
    
    Parameters:
    -----------
    signals_df : pd.DataFrame
        DataFrame containing ECG signals
    ecg_column : str, default='ECG Signal'
        Column name containing the ECG signal data
    ecg_fs : int, default=500
        Sampling frequency of the ECG signal in Hz
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns 'original_index' and 'r_peaks_nk'
        containing the detected R-peak locations
    """
    
    def _detect_nk(raw_ecg, fs):
        """Helper function to detect R-peaks using NeuroKit2"""
        try:
            raw_ecg_np = np.asarray(raw_ecg).flatten()
            if raw_ecg_np.size == 0: 
                return np.array([], dtype=int)
            signals, info = nk.ecg_process(raw_ecg_np, sampling_rate=fs)
            return np.array(info["ECG_R_Peaks"])
        except Exception:
            return np.array([], dtype=int)
    
    annotations = []
    
    for idx, row in signals_df.iterrows():
        raw_ecg_signal = row[ecg_column]
        
        # Basic validation
        if raw_ecg_signal is None:
            continue
        
        # Ensure numpy array and flatten
        if not isinstance(raw_ecg_signal, np.ndarray): 
            raw_ecg_signal = np.array(raw_ecg_signal)
        if raw_ecg_signal.ndim > 1: 
            raw_ecg_signal = raw_ecg_signal.flatten()
        if raw_ecg_signal.size == 0:
            continue
            
        # Detect R-peaks using NeuroKit2
        r_peaks_nk = _detect_nk(raw_ecg_signal, ecg_fs)
        
        # Skip if fewer than 2 R-peaks detected
        if len(r_peaks_nk) < 2:
            continue
        
        # Create annotation entry
        annotation_entry = {
            'original_index': idx,
            'r_peaks_nk': r_peaks_nk
        }
        
        annotations.append(annotation_entry)
    
    return pd.DataFrame(annotations)

def calculate_median_heartbeats(signals_df, r_peak_df, method='r_peaks_nk', ecg_column='ECG Signal', ecg_fs=500):
    """
    Calculate median heartbeats from ECG signals using detected R-peaks.
    
    Parameters:
    -----------
    signals_df : pd.DataFrame
        DataFrame containing original ECG signals
    r_peak_df : pd.DataFrame
        DataFrame containing R-peak locations with 'original_index' column
    method : str, default='r_peaks_nk'
        Method column name to use for R-peaks ('r_peaks_nk', 'r_peaks_pan', etc.)
    ecg_column : str, default='ECG Signal'
        Column name containing the ECG signal data in signals_df
    ecg_fs : int, default=500
        Sampling frequency of the ECG signal in Hz
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns 'Median Beat ECG' and 'Beats Matrix ECG'
    """
    
    temp_med_beats_ecg_list = []
    temp_beats_matrix_ecg_list = []
    
    # Iterate over the r_peak_df
    for rpeak_df_idx, rpeak_entry_row in r_peak_df.iterrows():
        # Get the original index from the r_peak_df row
        original_idx = rpeak_entry_row['original_index']
        
        try:
            # Retrieve the corresponding original signal row
            original_signal_data_row = signals_df.loc[original_idx]
            raw_ecg = original_signal_data_row[ecg_column]
            
            # Get the R-peaks array for the current method
            r_peaks = rpeak_entry_row[method]
            
            # Basic validation for raw_ecg and r_peaks
            if raw_ecg is None or not isinstance(raw_ecg, np.ndarray) or raw_ecg.size == 0:
                continue
            if not isinstance(r_peaks, np.ndarray) or r_peaks.size < 2:
                continue
            
            # Process ECG: Bandpass filter, Notch filter, Detrending
            if raw_ecg.ndim > 1:
                raw_ecg = raw_ecg.flatten()
            
            B, A = signal.iirnotch(50, Q=30, fs=ecg_fs)
            ecg_bandpass = pplib.butterworth_filter(raw_ecg, "bandpass", order=6, fs=ecg_fs, fc=[0.5, 100])
            processed_ecg = signal.filtfilt(B, A, ecg_bandpass)
            processed_ecg -= np.median(processed_ecg)  # Detrend
            
            # Compute ECG median heartbeat
            med_beat_ecg, beats_matrix_ecg, _ = median_heartbeat_ecg(processed_ecg, r_peaks, ecg_fs)
            if med_beat_ecg is None:
                continue
            
            # Store results
            temp_med_beats_ecg_list.append(med_beat_ecg)
            temp_beats_matrix_ecg_list.append(beats_matrix_ecg)
            
        except KeyError:
            continue
        except Exception:
            continue
    
    # Convert results to DataFrame
    results_df = pd.DataFrame({
        "Median Beat ECG": temp_med_beats_ecg_list,
        "Beats Matrix ECG": temp_beats_matrix_ecg_list
    })
        
    return results_df

def calculate_pcg_median_heartbeats(signals_df, r_peak_df, method='r_peaks_nk', pcg_column='PCG Signal', pcg_fs=1000, ecg_fs=500):
    """
    Calculate median heartbeats from PCG signals using detected R-peaks.
    
    Parameters:
    -----------
    signals_df : pd.DataFrame
        DataFrame containing original PCG signals
    r_peak_df : pd.DataFrame
        DataFrame containing R-peak locations with 'original_index' column
    method : str, default='r_peaks_nk'
        Method column name to use for R-peaks ('r_peaks_nk', 'r_peaks_pan', etc.)
    pcg_column : str, default='PCG Signal'
        Column name containing the PCG signal data in signals_df
    pcg_fs : int, default=1000
        Sampling frequency of the PCG signal in Hz
    ecg_fs : int, default=500
        Sampling frequency of the ECG signal in Hz (for R-peak timing)
    
    Returns:
    --------
    pd.DataFrame
        DataFrame with columns 'Median Beat PCG' and 'Beats Matrix PCG'
    """
    
    temp_med_beats_pcg_list = []
    temp_beats_matrix_pcg_list = []
    
    # Iterate over the r_peak_df
    for rpeak_df_idx, rpeak_entry_row in r_peak_df.iterrows():
        # Get the original index from the r_peak_df row
        original_idx = rpeak_entry_row['original_index']
        
        try:
            # Retrieve the corresponding original signal row
            original_signal_data_row = signals_df.loc[original_idx]
            raw_pcg = original_signal_data_row[pcg_column]
            
            # Get the R-peaks array for the current method
            r_peaks = rpeak_entry_row[method]
            
            # Basic validation for raw_pcg and r_peaks
            if raw_pcg is None or not isinstance(raw_pcg, np.ndarray) or raw_pcg.size == 0:
                continue
            if not isinstance(r_peaks, np.ndarray) or r_peaks.size < 2:
                continue
            
            # Ensure raw_pcg is flattened if necessary
            if raw_pcg.ndim > 1:
                raw_pcg = raw_pcg.flatten()
            
            # Process PCG: Downsample, Despike, Bandpass filter
            pcg_downsampled = pplib.downsample(raw_pcg, 3000, pcg_fs)
            despiked_pcg = pplib.schmidt_spike_removal(pcg_downsampled, pcg_fs)
            processed_pcg = pplib.butterworth_filter(despiked_pcg, "bandpass", 4, pcg_fs, [15, 450])
            
            # Compute PCG median heartbeat
            med_beat_pcg, beats_matrix_pcg = median_heartbeat_pcg(
                processed_pcg, r_peaks, ecg_sampling_rate=ecg_fs, pcg_sampling_rate=pcg_fs
            )
            
            # Store results
            temp_med_beats_pcg_list.append(med_beat_pcg)
            temp_beats_matrix_pcg_list.append(beats_matrix_pcg)
            
        except KeyError:
            continue
        except Exception:
            continue
    
    # Convert results to DataFrame
    results_df = pd.DataFrame({
        "Median Beat PCG": temp_med_beats_pcg_list,
        "Beats Matrix PCG": temp_beats_matrix_pcg_list,
    })
    
    return results_df