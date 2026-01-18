import numpy as np
import librosa

def get_syllable_intervals(filename, top_db=25, min_silence_duration=0.1, padding=0.15):
    """
    Robust syllable segmentation using adaptive energy thresholds.
    
    Args:
        filename (str): Path to audio file
        top_db (int): The threshold (in decibels) below reference to consider as silence.
                      LOWER number = stricter (cuts more). HIGHER number = looser (keeps more noise).
                      Default 25 is good for clear speech.
        min_silence_duration (float): Minimum silence length (seconds) required to split two words.
        padding (float): Time (seconds) to add to start/end of each syllable to catch 'fade outs'.
    
    Returns:
        intervals (list): List of (start_time, end_time) tuples
    """
    
    # 1. Load Audio
    y, sr = librosa.load(filename, sr=None)
    
    # 2. Split non-silent chunks
    # This uses an adaptive threshold relative to the max volume of the file.
    # ref=np.max means "25dB below the loudest moment in THIS file"
    non_silent_intervals = librosa.effects.split(y, top_db=top_db, frame_length=2048, hop_length=512)
    
    # Convert samples to seconds
    intervals_sec = librosa.samples_to_time(non_silent_intervals, sr=sr)
    
    # 3. Post-Processing: Merge and Pad
    final_intervals = []
    
    if len(intervals_sec) == 0:
        return [], y, sr

    # Add padding and check for merges
    current_start = max(0, intervals_sec[0][0] - padding)
    current_end = intervals_sec[0][1] + padding
    
    for next_start, next_end in intervals_sec[1:]:
        # Add padding to the next interval
        next_start_padded = max(0, next_start - padding)
        next_end_padded = next_end + padding
        
        # If the padded end of the current one overlaps (or is close to) the start of the next...
        if current_end >= next_start_padded - min_silence_duration:
            # MERGE THEM (Fixes "Expected 3, got 4" where one word splits)
            current_end = next_end_padded
        else:
            # SEAL THE CURRENT ONE (Fixes "Rhythm Mismatch" by keeping distinct words separate)
            final_intervals.append((current_start, current_end))
            current_start = next_start_padded
            current_end = next_end_padded
            
    # Append the last one
    final_intervals.append((current_start, current_end))
    
    return final_intervals, y, sr
