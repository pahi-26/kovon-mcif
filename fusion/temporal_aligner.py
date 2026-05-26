import numpy as np
from core.schemas import (
    TranscriptionOutput, KinesicOutput, VocalDynamics,
    CommunicativeDescriptors, VerbalPacing, KinesicDynamics
)

class TemporalAligner:
    """
    Synchronizes multi-rate, asynchronous temporal signals (16kHz audio features,
    15fps video coordinates, and token boundaries) into uniform sliding time bins.
    """

    def __init__(self, config: dict = None):
        self.config = config or {}
        f_cfg = self.config.get("fusion", {}).get("temporal_alignment", {})
        self.window_step_ms = f_cfg.get("window_step_ms", 500)

    def compute_communicative_descriptors(
        self, 
        transcript: TranscriptionOutput, 
        kinesics: KinesicOutput, 
        vocal: VocalDynamics
    ) -> CommunicativeDescriptors:
        """
        Groups words and spatiotemporal landmarks into discrete window bins,
        calculates dynamic verbal pacing metrics, and fuses them with 
        vocal and kinesic aggregates.
        """
        duration = max(transcript.duration_seconds, 1.0)
        
        # 1. Verbal Pacing Calculations via Time Binning
        # Create sliding windows of size window_step_ms (e.g., 500ms = 0.5s)
        step_sec = self.window_step_ms / 1000.0
        num_bins = int(np.ceil(duration / step_sec))
        
        word_counts_per_bin = np.zeros(num_bins)
        active_speech_bins = 0

        for word in transcript.words:
            # Map start/end times of words to respective sliding bins
            start_bin = int(max(0, min(num_bins - 1, word.start // step_sec)))
            end_bin = int(max(0, min(num_bins - 1, word.end // step_sec)))
            
            # Divide word weight equally if it overlaps multiple bins
            num_span = max(1, end_bin - start_bin + 1)
            weight = 1.0 / num_span
            
            for b in range(start_bin, end_bin + 1):
                word_counts_per_bin[b] += weight

        # Words Per Minute (WPM) across windows:
        # A bin of 0.5s with W words translates to: W * (60 / 0.5) = W * 120 WPM
        wpm_scaling = 60.0 / step_sec
        wpm_per_bin = word_counts_per_bin * wpm_scaling
        
        # Articulation Rate: Speed excluding silent intervals (bins where WPM > 0)
        active_wpm = wpm_per_bin[wpm_per_bin > 0]
        active_speech_bins = len(active_wpm)
        
        mean_wpm = float(np.mean(wpm_per_bin)) if len(wpm_per_bin) > 0 else 0.0
        pacing_var = float(np.std(wpm_per_bin)) if len(wpm_per_bin) > 0 else 0.0
        artic_rate = float(np.mean(active_wpm)) if active_speech_bins > 0 else mean_wpm

        verbal = VerbalPacing(
            mean_words_per_minute=round(mean_wpm, 1),
            pacing_variance=round(pacing_var, 2),
            articulation_rate=round(artic_rate, 1)
        )

        # 2. Compile Kinesic Summaries
        kinesic_desc = KinesicDynamics(
            postural_shifts=kinesics.postural_shifts_count,
            gesture_energy_index=kinesics.mean_gesture_energy,
            gaze_stability_ratio=kinesics.mean_gaze_stability
        )

        return CommunicativeDescriptors(
            verbal_pacing=verbal,
            vocal_dynamics=vocal,
            kinesic_dynamics=kinesic_desc
        )
