import pandas as pd
import os
import numpy as np
from typing import List, Dict, Tuple, Optional

from typing import List, Dict, Tuple

def convert_events_to_time_based(
    all_events: List[Dict[str, List[Tuple[int, int]]]],
    ecg_fs: float = 50.0,
    pcg_fs: float = 50.0
) -> List[Dict[str, List[Tuple[float, float, float]]]]:
    """
    Convert index-based events to time-based events, picking ECG vs PCG sampling rate
    based on event_name.

    Args:
        all_events: 
            List of dictionaries, each mapping event_name → list of (start_idx, end_idx). 
            e.g. [{"Q": [(100, 120), "S1": [(50, 70)], ...}, {...}, ...]
        ecg_fs:  ECG sampling frequency (Hz). Default = 50
        pcg_fs:  PCG sampling frequency (Hz). Default = 50

    Returns:
        A List of dictionaries, where each event_name now maps to a list of
        (start_time, end_time, center_time) tuples (in seconds).
    """

    # Define which event_names are ECG vs PCG
    ECG_EVENTS = {"Q", "T", "P", "R"}
    PCG_EVENTS = {"S1", "S2"}

    time_events: List[Dict[str, List[Tuple[float, float, float]]]] = []

    for event_dict in all_events:
        time_dict: Dict[str, List[Tuple[float, float, float]]] = {}

        for event_name, index_list in event_dict.items():

            # Decide which sampling rate to use
            if event_name == "R":
                fs = 500  # Custom fs for R-peaks
            elif event_name in {"Q", "T", "P"}:
                fs = ecg_fs
            elif event_name in PCG_EVENTS:
                fs = pcg_fs
            else:
                raise ValueError(
                    f"Unrecognized event_name '{event_name}'. "
                    "Cannot determine if it's ECG or PCG."
                )

            # Convert each (start_idx, end_idx) → (start_time, end_time, center_time)
            time_dict[event_name] = []
            for (start_idx, end_idx) in index_list:
                start_time = start_idx / fs
                end_time = end_idx / fs
                center_time = (start_time + end_time) / 2.0
                time_dict[event_name].append((start_time, end_time, center_time))

        time_events.append(time_dict)

    return time_events


def detect_heartbeats_from_events(time_events: Dict, typical_rr: float = 0.8) -> List[Tuple[float, float]]:
    """
    Detect heartbeat windows from event timings.
    Priority: R peaks > Q waves > S1 > estimate from all events
    
    Args:
        time_events: Dictionary with event_name: [(start_time, end_time, center_time), ...]
        typical_rr: Typical RR interval in seconds
        
    Returns:
        List of (start_time, end_time) tuples for each heartbeat
    """
    # Use R peaks as primary reference if available
    reference_times = []
    reference_source = None
    
    if 'R' in time_events and time_events['R']:
        reference_times = [center for _, _, center in time_events['R']]
        reference_source = 'R'
    elif 'Q' in time_events and time_events['Q']:
        reference_times = [center for _, _, center in time_events['Q']]
        reference_source = 'Q'
    elif 'S1' in time_events and time_events['S1']:
        reference_times = [center for _, _, center in time_events['S1']]
        reference_source = 'S1'
    else:
        # Use all available events to estimate heartbeats
        all_times = []
        for event_list in time_events.values():
            all_times.extend([center for _, _, center in event_list])
        if all_times:
            all_times.sort()
            # Estimate heartbeats based on typical RR interval
            reference_times = []
            current_time = min(all_times)
            while current_time <= max(all_times):
                reference_times.append(current_time)
                current_time += typical_rr
            reference_source = 'estimated'
    
    if not reference_times:
        return []
    
    reference_times.sort()
    
    # Calculate median RR interval from reference times
    if len(reference_times) > 1:
        rr_intervals = [reference_times[i] - reference_times[i-1] 
                       for i in range(1, len(reference_times))]
        median_rr = np.median(rr_intervals)
    else:
        median_rr = typical_rr
    
    # Define heartbeat windows - same logic for all heartbeats
    heartbeats = []
    half_rr = median_rr * 0.5
    
    for ref_time in reference_times:
        start = ref_time - half_rr
        end = ref_time + half_rr
        heartbeats.append((start, end))
    
    return heartbeats

def assign_events_to_heartbeats(time_events: Dict, heartbeats: List[Tuple[float, float]]) -> List[Dict]:
    heartbeat_events = [{} for _ in heartbeats]
    
    for event_name, event_list in time_events.items():
        for start_time, end_time, center_time in event_list:
            best_heartbeat = None
            best_overlap = 0
            center_candidates = []
            
            # First, find heartbeats where the event's center is within the window
            for i, (hb_start, hb_end) in enumerate(heartbeats):
                if hb_start <= center_time <= hb_end:
                    overlap_start = max(start_time, hb_start)
                    overlap_end = min(end_time, hb_end)
                    overlap = overlap_end - overlap_start
                    if overlap > 0:
                        center_candidates.append((i, overlap))
            
            # Check if there are center-based candidates
            if center_candidates:
                # Select the candidate with maximum overlap
                center_candidates.sort(key=lambda x: -x[1])
                best_heartbeat, best_overlap = center_candidates[0]
            else:
                # No center-based candidates, check all heartbeats
                for i, (hb_start, hb_end) in enumerate(heartbeats):
                    overlap_start = max(start_time, hb_start)
                    overlap_end = min(end_time, hb_end)
                    overlap = overlap_end - overlap_start
                    if overlap > best_overlap:
                        best_overlap = overlap
                        best_heartbeat = i
            
            if best_heartbeat is not None and best_overlap > 0:
                if event_name not in heartbeat_events[best_heartbeat]:
                    heartbeat_events[best_heartbeat][event_name] = []
                heartbeat_events[best_heartbeat][event_name].append((start_time, end_time, center_time))
    
    return heartbeat_events

def associate_events_in_heartbeat(heartbeat_events: Dict) -> Dict[str, Optional[Tuple]]:
    """
    Associate events within a single heartbeat.
    Drops only problematic events that violate physiological order for CTI calculations.
    """
    association = {
        'P': heartbeat_events.get('P', [None])[0] if heartbeat_events.get('P') else None,
        'Q': heartbeat_events.get('Q', [None])[0] if heartbeat_events.get('Q') else None,
        'R': heartbeat_events.get('R', [None])[0] if heartbeat_events.get('R') else None,
        'T': heartbeat_events.get('T', [None])[0] if heartbeat_events.get('T') else None,
        
        'S1': heartbeat_events.get('S1', [None])[0] if heartbeat_events.get('S1') else None,
        'S2': heartbeat_events.get('S2', [None])[0] if heartbeat_events.get('S2') else None
    }
    
    # Selectively remove problematic events
    return is_cti_physiological_order_valid(association)

def is_cti_physiological_order_valid(association: Dict[str, Optional[Tuple]]) -> Dict[str, Optional[Tuple]]:
    """
    Fix physiological order by selectively removing problematic events.
    Prioritizes keeping events that are part of multiple CTI calculations.
    """
    # Check each CTI pair and remove problematic events
    
    # QT interval check
    if association['Q'] and association['T']:
        if association['Q'][0] >= association['T'][1]:
            # Keep Q since it's used in multiple CTI calculations
            association['T'] = None
    
    # QS2 interval check  
    if association['Q'] and association['S2']:
        if association['Q'][0] >= association['S2'][2]:
            # Keep Q since it's used in multiple CTI calculations
            association['S2'] = None
    
    # QS1 interval check
    if association['Q'] and association['S1']:
        if association['Q'][0] >= association['S1'][1]:
            # Keep Q since it's used in multiple CTI calculations
            association['S1'] = None
    
    # S1S2 interval check
    if association['S1'] and association['S2']:
        if association['S1'][2] >= association['S2'][2]:
            # Keep S1 arbitrarily (or use confidence scores if available)
            association['S2'] = None
    
    # QS1 interval check
    if association['R'] and association['P']:
        if association['P'][0] >= association['R'][2]:
            # Keep Q since it's used in multiple CTI calculations
            association['P'] = None
    
    return association

def calculate_cti(association: Dict[str, Optional[Tuple]]) -> Dict[str, Optional[float]]:
    """
    Calculate CTI intervals from associated events.
    
    Args:
        association: Dictionary with event_name: (start, end, center) or None
        
    Returns:
        Dictionary with interval_name: value_in_seconds or None
    """
    cti = {}
    
    # S1-S2 interval
    if association['S1'] and association['S2']:
        cti['S1S2'] = association['S2'][2] - association['S1'][2]  # S2 center - S1 center
    else:
        cti['S1S2'] = None
    
    # QT interval
    if association['Q'] and association['T']:
        cti['QT'] = association['T'][1] - association['Q'][0]  # T end - Q start
    else:
        cti['QT'] = None
    
    # Q-S2 interval
    if association['Q'] and association['S2']:
        cti['QS2'] = association['S2'][2] - association['Q'][0]  # S2 center - Q start
    else:
        cti['QS2'] = None
        
    # Q-S2 interval
    if association['Q'] and association['S1']:
        cti['QS1'] = association['S1'][2] - association['Q'][0]  # S2 center - Q start
    else:
        cti['QS1'] = None
        
    # R-P interval
    if association['R'] and association['P']:
        cti['PR'] = association['R'][2] - association['P'][0]  # S2 center - Q start
    else:
        cti['PR'] = None
    
    return cti

def process_cti_extraction(all_events,
                           rr_intervals_per_sequence,
                           ecg_fs=50,
                           pcg_fs=50):
    """
    Extract CTI (Cardio-Temporal Intervals) from event data, using
    a per-sequence RR interval list instead of a single typical_rr.

    Args:
        all_events: List of event dictionaries containing cardiac event predictions
        rr_intervals_per_sequence: List of median RR intervals (seconds), one per sequence
        ecg_fs: ECG sampling frequency (default: 50 Hz)
        pcg_fs: PCG sampling frequency (default: 50 Hz)

    Returns:
        List of dictionaries containing CTI analysis results for each heartbeat
    """
    all_sequence_results = []
    n = len(all_events)

    # if the rr list is too short, fill the rest with a default
    if len(rr_intervals_per_sequence) < n:
        rr_intervals_per_sequence = (
            rr_intervals_per_sequence
            + [0.8] * (n - len(rr_intervals_per_sequence))
        )

    for seq_idx, event_dict in enumerate(all_events):
        typical_rr = rr_intervals_per_sequence[seq_idx]
        print(f"Sequence {seq_idx+1}/{n}: using RR = {typical_rr:.3f}s")

        # 1) Convert this recording's events to time-based form
        try:
            this_time_dict = convert_events_to_time_based(
                [event_dict],
                ecg_fs=ecg_fs,
                pcg_fs=pcg_fs
            )[0]
        except (ValueError, IndexError) as e:
            print(f"  ⚠️  Failed to convert events for seq {seq_idx}: {e}")
            continue

        # 2) Detect heartbeat windows for this recording
        heartbeats = detect_heartbeats_from_events(
            this_time_dict,
            typical_rr=typical_rr
        )
        if not heartbeats:
            print(f"  ⚠️  No heartbeats detected for seq {seq_idx}")
            continue

        # 3) Assign each event to its heartbeat window
        heartbeat_events = assign_events_to_heartbeats(
            this_time_dict, heartbeats
        )

        # 4) Process each detected heartbeat and compute CTI
        for hb_idx, hb_event_dict in enumerate(heartbeat_events):
            if not hb_event_dict:
                continue

            association = associate_events_in_heartbeat(hb_event_dict)
            cti = calculate_cti(association)
            num_detected = sum(len(v) for v in hb_event_dict.values())
            num_associated = sum(1 for v in association.values() if v)

            all_sequence_results.append({
                'sequence_id': seq_idx,
                'heartbeat_id': hb_idx,
                'heartbeat_start':  heartbeats[hb_idx][0],
                'heartbeat_end':    heartbeats[hb_idx][1],
                'heartbeat_duration': heartbeats[hb_idx][1] - heartbeats[hb_idx][0],
                'S1S2_interval':   cti.get('S1S2'),
                'QT_interval':     cti.get('QT'),
                'QS2_interval':    cti.get('QS2'),
                'QS1_interval':    cti.get('QS1'),
                'PR_interval':     cti.get('PR'),
                'num_detected_events': num_detected,
                'num_associated_events': num_associated,
                **{f'has_{k}': (association[k] is not None)
                   for k in ['Q','R','P','T','S1','S2']}
            })

    print(f"\nDone. Extracted CTIs from {len(all_sequence_results)} heartbeats.")
    return all_sequence_results


def aggregate_cti_per_recording(cti_results):
    """
    Aggregate CTI results from per-heartbeat to per-recording level.
    
    Args:
        cti_results: List of dictionaries with CTI results
        
    Returns:
        pandas.DataFrame: Aggregated results per recording
    """
    # Convert results to DataFrame
    results_df = pd.DataFrame(cti_results)
    
    # Calculate average CTIs and event rates PER RECORDING (sequence)
    recording_summary_df = results_df.groupby('sequence_id').agg(
        num_heartbeats=('heartbeat_id', 'size'),
        avg_S1S2_interval=('S1S2_interval', lambda x: x.mean(skipna=True)),
        avg_QT_interval=('QT_interval', lambda x: x.mean(skipna=True)),
        avg_QS2_interval=('QS2_interval', lambda x: x.mean(skipna=True)),
        avg_QS1_interval=('QS1_interval', lambda x: x.mean(skipna=True)),
        avg_PR_interval=('PR_interval', lambda x: x.mean(skipna=True)),
    ).reset_index()
    
    return recording_summary_df

def process_median_cti_extraction(all_events, rr_intervals=None, ecg_fs=50, pcg_fs=50):
    """
    Extract CTI (Cardio-Temporal Intervals) from median heartbeat template events.
    
    Args:
        all_events: List of event dictionaries for each sequence.
        rr_intervals: List of median RR intervals in seconds for each corresponding sequence.
        ecg_fs: ECG sampling frequency.
        pcg_fs: PCG sampling frequency.
    
    Returns:
        List of dictionaries containing CTI analysis results for each sequence.
    """
    all_sequence_results = []
    
    # Ensure we have a matching number of rr_intervals for events
    if rr_intervals is None or len(rr_intervals) != len(all_events):
        print("Warning: Mismatch between number of events and rr_intervals. Using fallback.")
        # Create a fallback list of default RR intervals
        rr_intervals = [0.8] * len(all_events)

    for seq_idx, event_dict in enumerate(all_events):
        print(f"Processing sequence {seq_idx + 1}/{len(all_events)}")
        
        # ... (try-except block for convert_events_to_time_based remains the same) ...
        try:
            this_time_dict = convert_events_to_time_based(
                [event_dict],
                ecg_fs=ecg_fs,
                pcg_fs=pcg_fs
            )[0]
        except (ValueError, IndexError) as e:
            print(f"  Warning: Failed to convert events for sequence {seq_idx}: {e}")
            continue
        
        this_time_dict['R'] = [(0.39, 0.41, 0.40)]
        
        print(f"  Converted {(this_time_dict)} events to time-based format.")

        # 2) Detect heartbeat window using the SPECIFIC RR interval for THIS sequence
        # We pass a single value, not the whole list.
        # The value is wrapped in a list because the function expects an iterable.
        heartbeats = detect_median_heartbeat(rr_intervals=[rr_intervals[seq_idx]])
        
        if not heartbeats:
            print(f"  Warning: No heartbeat detected for sequence {seq_idx}")
            continue
            
        print(f"  Found median heartbeat window: {heartbeats[0][0]:.3f} to {heartbeats[0][1]:.3f}s")
            
        # ... (The rest of the function remains the same) ...
        # 3) Assign events
        heartbeat_events = assign_events_to_heartbeats(this_time_dict, heartbeats)

        # 4) Process the single heartbeat and compute CTI
        if heartbeat_events and heartbeat_events[0]:
            hb_event_dict = heartbeat_events[0]
            
            # Find the best physiologically-ordered association of events
            association = associate_events_in_heartbeat(hb_event_dict)
            
            # Calculate CTI intervals
            cti = calculate_cti(association)
            
            # Count how many individual event-tuples showed up in this heartbeat
            num_events = sum(len(event_list) for event_list in hb_event_dict.values())
            
            # Count how many events were successfully associated
            num_associated = sum(1 for event in association.values() if event is not None)
            
            result = {
                'sequence_id': seq_idx,
                'heartbeat_id': 0,  # Always 0 for median heartbeat
                'heartbeat_start': heartbeats[0][0],
                'heartbeat_end': heartbeats[0][1],
                'heartbeat_duration': heartbeats[0][1] - heartbeats[0][0],
                'S1S2_interval': cti.get('S1S2'),
                'QT_interval': cti.get('QT'), 
                'QS2_interval': cti.get('QS2'),
                'QS1_interval': cti.get('QS1'),
                'PR_interval': cti.get('PR'),
                'num_detected_events': num_events,
                'num_associated_events': num_associated,
                'has_P': association['P'] is not None,
                'has_R': association['R'] is not None,
                'has_Q': association['Q'] is not None,
                'has_T': association['T'] is not None,
                'has_S1': association['S1'] is not None,
                'has_S2': association['S2'] is not None
            }
            
            all_sequence_results.append(result)
        else:
            print(f"  Warning: No events found in heartbeat window for sequence {seq_idx}")

    print(f"\nProcessing complete. Total results: {len(all_sequence_results)}")
    
    return all_sequence_results



def detect_median_heartbeat(rr_intervals: list[float] = None, typical_rr: float = 0.8, 
                              r_peak_position: float = 0.4) -> list[tuple[float, float]]:
    """
    Detect median heartbeat window for template-based analysis.
    
    Args:
        rr_intervals: List containing the single median RR interval in seconds.
        typical_rr: Typical RR interval in seconds (fallback).
        r_peak_position: Assumed position of the R-peak within the template window (seconds).
        
    Returns:
        List containing a single (start_time, end_time) tuple for the heartbeat window.
    """
    
    # Use the provided median RR interval, otherwise use the typical fallback
    if rr_intervals and len(rr_intervals) > 0:
        # Since we pass a list with one item, its median is the item itself.
        median_rr = np.median(rr_intervals) 
    else:
        median_rr = typical_rr
    
    # Heartbeat window is defined as R_peak_position ± (0.5 * median_RR)
    half_rr = median_rr * 0.5
    start_time = r_peak_position - half_rr
    end_time = r_peak_position + half_rr
    
    return [(start_time, end_time)]