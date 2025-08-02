#!/usr/bin/env python
# Standard libraries
import pickle
import os
from pathlib import Path

# Numerical and data processing libraries
import numpy as np

# Custom libraries
from libs import feature_extraction_lib as ftelib
from libs import preprocessing_lib as pplib


def prepare_predictions_data(ecg_predictions=None, pcg_predictions=None):
    """
    Prepare predictions data from ECG and/or PCG predictions.
    
    Args:
        ecg_predictions: ECG predictions data (optional)
        pcg_predictions: PCG predictions data (optional)
    
    Returns:
        dict: Dictionary containing predictions for available signals
              Format: {'ECG': ecg_predictions, 'PCG': pcg_predictions}
    
    Raises:
        ValueError: If no predictions are provided
    """
    
    predictions = {}
    
    if ecg_predictions is not None:
        predictions['ECG'] = ecg_predictions
    
    if pcg_predictions is not None:
        predictions['PCG'] = pcg_predictions
    
    if not predictions:
        raise ValueError("No ECG or PCG predictions provided.")
    
    available_signals = list(predictions.keys())
    print(f"Prepared predictions successfully for signals: {available_signals}")
    
    return predictions

def process_predictions(predictions, window_size=5):
    """
    Process predictions by applying smoothing and generating point/sequence predictions.
    
    Args:
        predictions (dict): Dictionary containing predictions for different signals
                           Format: {'ECG': predictions_list, 'PCG': predictions_list}
        window_size (int): Window size for moving average smoothing (default: 5)
    
    Returns:
        dict: Processed predictions containing smoothed, point, and sequence predictions
              Format: {'ECG': {'smoothed': [...], 'point': [...], 'sequence': [...]}}
    """
    
    available_signals = list(predictions.keys())
    
    # Apply Moving Average smoothing
    smoothed_predictions = {}
    for sig in available_signals:
        smoothed = np.array([
            np.apply_along_axis(lambda col: pplib.moving_average(col, window_size), 
                             axis=0, arr=pred)
            for pred in predictions[sig]
        ], dtype=object)
        smoothed_predictions[sig] = smoothed
    
    # Generate point predictions
    point_predictions = {}
    for sig in available_signals:
        points = np.array([
            ftelib.reverse_one_hot_encoding(pred) 
            for pred in smoothed_predictions[sig]
        ], dtype=object)
        point_predictions[sig] = points
    
    # Generate sequence predictions (assuming same processing as point predictions)
    sequenced_predictions = {}
    for sig in available_signals:
        sequences = np.array([
            ftelib.reverse_one_hot_encoding(pred)
            for pred in smoothed_predictions[sig]
        ], dtype=object)
        sequenced_predictions[sig] = sequences
    
    # Create combined results structure
    all_processed_predictions = {}
    for sig in available_signals:
        all_processed_predictions[sig] = {
            "smoothed": smoothed_predictions[sig],
            "point": point_predictions[sig],
            "sequence": sequenced_predictions[sig],
        }
    
    return all_processed_predictions

def extract_label_events(sequence, target_labels, event_name):
    """
    Extracts the start and end indices of specific labels from a labeled sequence.

    Parameters:
    sequence (list or np.array): The sequence of labels (e.g., 0=S1, 1=Systole, 2=S2, 3=Diastole)
    target_labels (list): A list of labels to extract start/end indices (e.g., [0, 2] for S1 and S2)
    event_name (str): The name of the event to be used as a key in the returned dictionary

    Returns:
    dict: A dictionary with event names as keys and start/end indices as values.
    """
    events = {event_name: []}  # Initialize dictionary with event name as key

    prev_label = None
    start_idx = None

    for i, label in enumerate(sequence):
        if label in target_labels:  # Look for the target labels
            if prev_label != label:  # New event detected
                start_idx = i
        if prev_label in target_labels and label != prev_label:  # Transition out of a target label
            end_idx = i - 1
            events[event_name].append(
                (start_idx, end_idx)  # Store the start and end indices
            )
        prev_label = label

    # Handle last segment if sequence ends with a target label
    if prev_label in target_labels and start_idx is not None:
        events[event_name].append(
            (start_idx, len(sequence) - 1)
        )

    return events

def extract_cti_events(sequences_dict):
    """
    Extract CTI events from ECG and PCG sequence predictions.
    
    Args:
        sequences_dict (dict): Dictionary containing ECG and PCG sequence predictions
                              Format: {'ECG': {'sequence': [...]}, 'PCG': {'sequence': [...]}}
    
    Returns:
        list: List of dictionaries containing extracted events for each recording
              Format: [{'Q': [...], 'T': [...], 'S1': [...], 'S2': [...]}, ...]
    
    Raises:
        ValueError: If ECG or PCG signals are not found in the dataset
    """
    
    # Make sure the two signals exist
    for sig in ("ECG", "PCG"):
        if sig not in sequences_dict:
            raise ValueError(f"Signal {sig} not found in the dataset.")
    
    #############################################################################################################
    # Extract event coordinates
    #############################################################################################################
    
    # We know we want:
    #   - ECG: label 2 →  "Q"
    #   - ECG: label 3 →  "T"
    #   - PCG: label 0 →  "S1"
    #   - PCG: label 2 →  "S2"
    #
    # Pull out the raw "sequence" lists:
    ecg_seqs = sequences_dict["ECG"]["sequence"]
    pcg_seqs = sequences_dict["PCG"]["sequence"]
    
    all_events = []
    num_records = len(ecg_seqs)  # assume lengths match
    
    for i in range(num_records):
        seq_ecg = ecg_seqs[i]
        seq_pcg = pcg_seqs[i]
    
        # Four hard-coded extractions:
        events_p  = extract_label_events(seq_ecg, target_labels=[1], event_name="P")
        events_q  = extract_label_events(seq_ecg, target_labels=[2], event_name="Q")
        events_t  = extract_label_events(seq_ecg, target_labels=[3], event_name="T")
        events_s1 = extract_label_events(seq_pcg, target_labels=[0], event_name="S1")
        events_s2 = extract_label_events(seq_pcg, target_labels=[2], event_name="S2")
    
        # Merge them; if any names collide (they won't here), last one wins
        merged = {**events_p, **events_q, **events_t, **events_s1, **events_s2}
    
        all_events.append(merged)
        print(f"Processed recording {i + 1}/{num_records}...")
        
    print(f"Total recordings processed: {len(all_events)}")
    
    return all_events
