# Standard libraries

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

import pickle
from pathlib import Path
from typing import List, Dict, Any

# Numerical/data processing
import pandas as pd
import numpy as np

# Assuming these are your custom modules available in your project structure
from libs import unet_utility_lib as utilib
from libs import unet_post_process as postproc
from libs import cti_extraction as ctilib
from libs import medbeat_lib as medbeat



# ----------------------------
# Helper Functions
# ----------------------------

def save_data(data: Any, file_path: Path) -> None:
    """Save data to a pickle file with a confirmation message."""
    try:
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)
        print(f"Saved: {file_path}")
    except IOError as e:
        print(f"Error saving data to {file_path}: {e}")

# ----------------------------
# Main Processing Function
# ----------------------------

def ctis_from_beat_by_beat(
    df: pd.DataFrame, 
    output_dir: str,
    ecg_column: str,
    pcg_column: str,
    ecg_fs: int,
    pcg_fs: int
) -> pd.DataFrame:
    """
    Main function to process ECG and PCG signals to extract Cardiac Time Intervals (CTI).

    Args:
        df (pd.DataFrame): Input DataFrame containing the signals.
        output_dir (str): Path to the directory where results will be saved.
        ecg_column (str): The name of the column containing the ECG signal.
        pcg_column (str): The name of the column containing the PCG signal.
        ecg_fs (int): The sampling frequency of the ECG signal.
        pcg_fs (int): The sampling frequency of the PCG signal.

    Returns:
        pd.DataFrame: A DataFrame with the aggregated CTI summary per recording.
    """
    print(f"Processing {len(df)} row(s).")
    
    # Create output directory if it doesn't exist
    results_dir = Path(output_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # --- R-peak Detection ---
    print("Detecting R-peaks using NeuroKit2...")
    r_peak_df = medbeat.detect_r_peaks_neurokit(
        signals_df=df, ecg_column=ecg_column, ecg_fs=ecg_fs
    )
    save_data(r_peak_df, results_dir / "r_peaks_results.pkl")
    
    # --- Calculate Median RR Intervals ---
    print("Calculating median RR intervals per recording...")
    median_rr_dict = medbeat.calculate_median_rr_per_recording(r_peak_df, ecg_fs)
    save_data(median_rr_dict, results_dir / "median_rr_intervals.pkl")

    
    # ----------------------------
    # ECG Processing
    # ----------------------------
    print("Processing ECG data...")
    ecg_predictions, ecg_features = utilib.segment_ecg_data(
        df=df,
        ecg_column=ecg_column,
        ecg_fs=ecg_fs
    )
    save_data(ecg_predictions, results_dir / "ECG_predictions.pkl")
    save_data(ecg_features, results_dir / "ECG_features.pkl")

    # ----------------------------
    # PCG Processing
    # ----------------------------
    print("Processing PCG data...")
    pcg_predictions, pcg_features = utilib.segment_pcg_data(
        df=df,
        pcg_column=pcg_column,
        pcg_fs=pcg_fs
    )
    save_data(pcg_predictions, results_dir / "PCG_predictions.pkl")
    save_data(pcg_features, results_dir / "PCG_features.pkl")

    # ----------------------------
    # Prediction Processing
    # ----------------------------
    print("Processing predictions...")
    # Combine and process model outputs
    predictions = postproc.prepare_predictions_data(ecg_predictions, pcg_predictions)
    processed_predictions = postproc.process_predictions(predictions, window_size=5)
    save_data(processed_predictions, results_dir / "processed_predictions.pkl")

    # ----------------------------
    # Event & CTI Extraction
    # ----------------------------
    print("Extracting CTI events...")
    all_events = postproc.extract_cti_events(processed_predictions)
    
    # ========================================================================
    # NEW: Merge R-peaks with the extracted events
    # ========================================================================
    print("Merging R-peaks into the events structure...")
    # Create a dictionary from the r_peak_df for easy lookup by sequence ID (index)
    r_peaks_map = r_peak_df['r_peaks_nk'].to_dict()

    for i, events_dict in enumerate(all_events):
        seq_id = i  # Use the loop index as the sequence ID

        # Add R-peaks using the sequence ID
        if seq_id in r_peaks_map:
            r_peaks_array = r_peaks_map[seq_id]
            
            # Convert R-peaks to tuple format (start_time, end_time, center_time)
            # R-peak is the center time, start and end are the same (just the R-peak position)
            r_peaks_tuples = []
            for r_peak in r_peaks_array:
                r_peaks_tuples.append((int(r_peak) -1 , int(r_peak)+ 1))
            
            events_dict['R'] = r_peaks_tuples
        else:
            # Handle cases where a sequence might not have R-peaks found
            events_dict['R'] = []
    # ========================================================================
    
    save_data(all_events, results_dir / "all_events_with_r_peaks.pkl")
    
    # --- Median Heartbeat CTI Extraction per Heartbeat ---
    print("Processing median heartbeat CTI extraction...")
    rr_intervals_per_sequence = [median_rr_dict.get(idx, 0.8) for idx in range(len(all_events))]

    print("Processing CTI extraction...")
    all_sequence_results = ctilib.process_cti_extraction(all_events, rr_intervals_per_sequence, ecg_fs=50, pcg_fs=50)
    save_data(all_sequence_results, results_dir / "all_sequence_results.pkl")
    
    # --- Aggregate CTI per Recording ---
    print("Aggregating CTI per recording...")
    recording_cti_df = ctilib.aggregate_cti_per_recording(all_sequence_results)

    
    # ========================================================================
    # NEW: Merge median RR intervals into the final summary DataFrame
    # ========================================================================
    if not recording_cti_df.empty:
        print("Merging median RR intervals into the final summary...")
        # Convert the median_rr_dict to a pandas Series for merging
        median_rr_series = pd.Series(median_rr_dict, name='median_RR_interval')
        median_rr_series.index.name = 'sequence_id'

        # Merge the median RR series with the recording_cti_df
        recording_cti_df = recording_cti_df.merge(
            median_rr_series,
            on='sequence_id',
            how='left'  # Use a left merge to keep all rows from the CTI summary
        )
    # ========================================================================
    save_data(recording_cti_df, results_dir / "per_recording_cti_summary.pkl")
    
    return recording_cti_df


# ----------------------------
# Example Usage
# ----------------------------
if __name__ == '__main__':
    # --- Configuration Parameters ---
    # Root directory setup
    ROOT_DIR = r"C:\Users\Mariana Saavedra\Desktop\Tese_copy"
    DATASET_PATH = os.path.join(ROOT_DIR, 'data', 'uslge_data', 'annotated_signals.pkl')
    OUTPUT_DIR = os.path.join(ROOT_DIR, 'Uslge_Project','Beat_by_Beat', 'results')
    
    ECG_COLUMN_NAME = 'ECG Signal'  # Updated to match your script
    PCG_COLUMN_NAME = 'PCG Signal'  # Updated to match your script
    ECG_SAMPLING_FREQ = 500
    PCG_SAMPLING_FREQ = 1000

    # --- Load Dataset ---
    try:
        input_df = pd.read_pickle(DATASET_PATH)
        print(f"Successfully loaded data from {DATASET_PATH}")
    except FileNotFoundError:
        print(f"Error: Dataset not found at {DATASET_PATH}")
        print("Please update the 'ROOT_DIR' and 'DATASET_PATH' variables in the script.")
        # As a placeholder, create a dummy DataFrame to allow the script to run for demonstration
        input_df = pd.DataFrame()

    # # To process a subset for debugging, you can slice the DataFrame here:
    # input_df = input_df.iloc[:5].copy()

    # --- Run Main Processing Function ---
    if not input_df.empty:
        final_cti_summary = ctis_from_beat_by_beat(
            df=input_df,
            output_dir=OUTPUT_DIR,
            ecg_column=ECG_COLUMN_NAME,
            pcg_column=PCG_COLUMN_NAME,
            ecg_fs=ECG_SAMPLING_FREQ,
            pcg_fs=PCG_SAMPLING_FREQ
        )

        # --- Display Final Results ---
        print("\n--- Final Aggregated CTI Summary ---")
        print(final_cti_summary.head())
    

    else:
        print("No data to process.")