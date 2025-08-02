# Standard libraries
import os
import pickle
from pathlib import Path
from typing import List, Dict, Any

# Numerical/data processing
import pandas as pd
import numpy as np

# Assuming these are your custom modules available in your project structure
from libs import medbeat_lib as medbeat
from libs import unet_utility_lib as utilib
from libs import unet_post_process as postproc
from libs import cti_extraction as ctilib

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

def ctis_from_median_hearbeat(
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
    
    # --- Setup & Initialization ---
    results_dir_path = Path(output_dir)
    results_dir_path.mkdir(parents=True, exist_ok=True)

    # --- R-peak Detection ---
    print("Detecting R-peaks using NeuroKit2...")
    r_peak_df = medbeat.detect_r_peaks_neurokit(
        signals_df=df, ecg_column=ecg_column, ecg_fs=ecg_fs
    )
    save_data(r_peak_df, results_dir_path / "r_peaks_results.pkl")

    # --- Calculate Median RR Intervals ---
    print("Calculating median RR intervals per recording...")
    median_rr_dict = medbeat.calculate_median_rr_per_recording(r_peak_df, ecg_fs)
    save_data(median_rr_dict, results_dir_path / "median_rr_intervals.pkl")

    # --- ECG Median Heartbeat Extraction ---
    print("Calculating ECG median heartbeats...")
    ecg_medbeats_df = medbeat.calculate_median_heartbeats(
        signals_df=df, r_peak_df=r_peak_df, ecg_column=ecg_column, ecg_fs=ecg_fs
    )
    save_data(ecg_medbeats_df, results_dir_path / "ECG_medbeats.pkl")

    # --- PCG Median Heartbeat Extraction ---
    print("Calculating PCG median heartbeats...")
    pcg_medbeats_df = medbeat.calculate_pcg_median_heartbeats(
        signals_df=df, r_peak_df=r_peak_df, pcg_column=pcg_column, pcg_fs=pcg_fs, ecg_fs=ecg_fs
    )
    save_data(pcg_medbeats_df, results_dir_path / "PCG_medbeats.pkl")

    # --- ECG & PCG Signal Processing (Segmentation) ---
    print("Processing ECG data...")
    ecg_predictions, ecg_features = utilib.segment_ecg_data(
        df=ecg_medbeats_df, ecg_column="Median Beat ECG", ecg_fs=ecg_fs
    )
    save_data(ecg_predictions, results_dir_path / "ECG_predictions.pkl")
    
    print("Processing PCG data...")
    pcg_predictions, pcg_features = utilib.segment_pcg_data(
        df=pcg_medbeats_df, pcg_column="Median Beat PCG", pcg_fs=pcg_fs
    )
    save_data(pcg_predictions, results_dir_path / "PCG_predictions.pkl")

    # --- Prediction Post-Processing ---
    print("Processing predictions...")
    predictions = postproc.prepare_predictions_data(ecg_predictions, pcg_predictions)
    processed_predictions = postproc.process_predictions(predictions, window_size=5)
    save_data(processed_predictions, results_dir_path / "processed_predictions.pkl")

    # --- Event & CTI Extraction ---
    print("Extracting CTI events...")
    all_events = postproc.extract_cti_events(processed_predictions)
    save_data(all_events, results_dir_path / "all_events.pkl")

    # --- Median Heartbeat CTI Extraction per Heartbeat ---
    print("Processing median heartbeat CTI extraction...")
    rr_intervals_per_sequence = [median_rr_dict.get(idx, 0.8) for idx in range(len(all_events))]
    
    all_sequence_results = ctilib.process_median_cti_extraction(
        all_events=all_events, rr_intervals=rr_intervals_per_sequence, ecg_fs=50, pcg_fs=50
    )
    save_data(all_sequence_results, results_dir_path / "median_heartbeat_cti_results.pkl")

    # --- Aggregate CTI per Recording ---
    print("Aggregating CTI per recording...")
    recording_cti_df = ctilib.aggregate_cti_per_recording(all_sequence_results)
    save_data(recording_cti_df, results_dir_path / "per_recording_cti_summary.pkl")
    
    # ========================================================================
    # NEW: Merge median RR intervals into the final summary DataFrame
    # ========================================================================
    if not recording_cti_df.empty:
        print("Merging median RR intervals into the final summary...")
        # Convert the median_rr_dict to a pandas Series for merging
        median_rr_series = pd.Series(median_rr_dict, name='median_RR_interval_s')
        median_rr_series.index.name = 'sequence_id'

        # Merge the median RR series with the recording_cti_df
        recording_cti_df = recording_cti_df.merge(
            median_rr_series,
            on='sequence_id',
            how='left'  # Use a left merge to keep all rows from the CTI summary
        )
    # ========================================================================
    save_data(recording_cti_df, results_dir_path / "per_recording_cti_summary.pkl")

    print("\nAll processing complete!")
    print(f"Processed {len(all_sequence_results)} median heartbeat sequences.")
    
    return recording_cti_df


# ----------------------------
# Example Usage
# ----------------------------
if __name__ == '__main__':
    # --- Configuration Parameters ---
    # Root directory setup
    ROOT_DIR = r"C:\Users\Mariana Saavedra\Desktop\Tese_copy"
    DATASET_PATH = os.path.join(ROOT_DIR, 'data', 'uslge_data', 'annotated_signals.pkl')
    OUTPUT_DIR = os.path.join(ROOT_DIR, 'Uslge_Project','Median_Heartbeat', 'results')
    
    ECG_COLUMN_NAME = 'ECG Signal'
    PCG_COLUMN_NAME = 'PCG Signal'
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


    # To process a subset for debugging, you can slice the DataFrame here:
    # input_df = input_df.iloc[:5].copy()

    # --- Run Main Processing Function ---
    final_cti_summary = ctis_from_median_hearbeat(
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