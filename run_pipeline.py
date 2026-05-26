#!/usr/bin/env python3
import os
import sys
import yaml
import argparse
import hashlib
from datetime import datetime, timezone

# Import framework schemas and interfaces
from core.schemas import (
    CandidateOperatingProfile, AnalysisMetadata,
    CommunicativeDescriptors, CVOutput
)
from cv.pdf_parser import LocalPDFParser
from audio.local_whisper import LocalWhisperTranscriber
from audio.api_whisper import APIWhisperTranscriber
from audio.prosody import ProsodyAnalyzer
from video.mediapipe_tracker import MediaPipeKinesicTracker
from fusion.temporal_aligner import TemporalAligner
from fusion.semantic_analyzer import UnifiedSemanticAnalyzer
from fusion.static_dynamic import StaticDynamicCorrelationEngine

class MCIFPipelineOrchestrator:
    """
    Main execution engine for the Multimodal Candidate Intelligence Framework (MCIF).
    Ingests input files, manages configuration-driven dependency injection,
    enforces content-addressable caching, and exports validated COPs.
    """

    def __init__(self, config_path: str = "config.yaml"):
        # 1. Load config yaml
        if os.path.exists(config_path):
            with open(config_path, 'r') as f:
                self.config = yaml.safe_load(f) or {}
        else:
            print(f"[Orchestrator] Warning: Config '{config_path}' not found. Using default configurations.")
            self.config = {}

        # 2. Extract pipeline paths
        p_cfg = self.config.get("pipeline", {})
        self.output_dir = p_cfg.get("output_dir", "./output")
        self.cache_dir = p_cfg.get("cache_dir", "./.mcif_cache")
        self.enable_caching = p_cfg.get("enable_caching", True)

        os.makedirs(self.output_dir, exist_ok=True)
        os.makedirs(self.cache_dir, exist_ok=True)

        # 3. Instantiate injected components based on configuration switches
        self._initialize_pipeline_components()

    def _initialize_pipeline_components(self):
        """Resolves config switches and instantiates concrete class instances."""
        print("[Orchestrator] Wiring pipeline filters via config.yaml...")
        
        # CV Parser
        self.cv_parser = LocalPDFParser(self.config)

        # Audio Transcriber (Local vs API Switch)
        audio_cfg = self.config.get("audio", {}).get("transcription", {})
        provider = audio_cfg.get("provider", "local")
        if provider == "api":
            self.transcriber = APIWhisperTranscriber(self.config)
        else:
            self.transcriber = LocalWhisperTranscriber(self.config)

        # Vocal Prosody & Kinesics Trackers
        self.prosody_analyzer = ProsodyAnalyzer(self.config)
        self.video_tracker = MediaPipeKinesicTracker(self.config)

        # Fusion & Alignment Modules
        self.temporal_aligner = TemporalAligner(self.config)
        self.semantic_analyzer = UnifiedSemanticAnalyzer(self.config)
        self.correlation_engine = StaticDynamicCorrelationEngine(self.config)

    def run(self, video_path: str, cv_path: str, candidate_id: str) -> CandidateOperatingProfile:
        """
        Executes the modular pipeline, aligning static CV layers with dynamic AV trajectories.
        Uses SHA-256 content hashing to bypass redundant computations.
        """
        start_time = datetime.now()
        
        # 1. Enforce Content-Addressable Caching
        cache_key = self._generate_cache_key(video_path, cv_path)
        cache_file = os.path.join(self.cache_dir, f"{candidate_id}_{cache_key}.json")
        
        if self.enable_caching and os.path.exists(cache_file):
            print(f"[Orchestrator] Content cache hit! Ingesting pre-computed profile from: {cache_file}")
            try:
                with open(cache_file, 'r') as f:
                    cached_data = f.read()
                # Parse and validate cached JSON back to Pydantic object
                return CandidateOperatingProfile.model_validate_json(cached_data)
            except Exception as e:
                print(f"[Orchestrator] Error parsing cache: {e}. Executing fresh pipeline run.")

        print(f"\n[Orchestrator] STARTING PIPELINE EXECUTION FOR CANDIDATE: {candidate_id}")
        print("-" * 65)

        # 2. Execute Static Pipeline (CV Parser)
        print("[Orchestrator] Ingesting Static Credentials Layer (CV)...")
        cv_profile: CVOutput = self.cv_parser.parse_cv(cv_path)

        # 3. Execute Dynamic Pipelines (Audio/Video Trackers)
        print("[Orchestrator] Ingesting Dynamic Speech Layer (ASR)...")
        transcript = self.transcriber.transcribe(video_path)

        print("[Orchestrator] Extracting Spectral-Prosodic Inflections...")
        vocal_dynamics = self.prosody_analyzer.extract_vocal_dynamics(video_path)

        print("[Orchestrator] Tracking Spatiotemporal Visual Landmarks...")
        kinesics = self.video_tracker.extract_kinesics(video_path)

        # 4. Execute Multi-scale Coupling & Fusion
        print("[Orchestrator] Aligning multi-rate asynchronous timelines...")
        descriptors = self.temporal_aligner.compute_communicative_descriptors(
            transcript, kinesics, vocal_dynamics
        )

        print("[Orchestrator] Running semantic transcription segmentations...")
        semantic_profiles = self.semantic_analyzer.extract_semantic_profiles(transcript)
        behavioral_context = self.semantic_analyzer.extract_behavioral_context(transcript)

        print("[Orchestrator] Evaluating Static-Dynamic Coherence alignments...")
        static_dynamic_correlation = self.correlation_engine.correlate(
            cv_profile, transcript, descriptors
        )

        # 5. Compile and Validate Final Candidate Operating Profile (COP)
        duration_sec = (datetime.now() - start_time).total_seconds()
        
        cop = CandidateOperatingProfile(
            candidate_id=candidate_id,
            analysis_metadata=AnalysisMetadata(
                timestamp=datetime.now(timezone.utc),
                pipeline_version="0.1.0",
                duration_seconds=round(duration_sec, 2)
            ),
            static_profile=cv_profile,
            communicative_descriptors=descriptors,
            semantic_profiles=semantic_profiles,
            static_dynamic_correlation=static_dynamic_correlation,
            behavioral_context=behavioral_context
        )

        # 6. Write cache and export verified output JSON-LD
        cop_json = cop.model_dump_json(indent=2)
        
        if self.enable_caching:
            with open(cache_file, 'w') as f:
                f.write(cop_json)
                
        output_file = os.path.join(self.output_dir, f"candidate_{candidate_id}_profile.json")
        with open(output_file, 'w') as f:
            f.write(cop_json)

        print("-" * 65)
        print(f"[Orchestrator] PIPELINE COMPLETE. Structured COP written to: {output_file}\n")
        return cop

    def _generate_cache_key(self, video_path: str, cv_path: str) -> str:
        """Computes a SHA-256 hash of raw file assets to define unique state keys."""
        sha256 = hashlib.sha256()
        for path in (video_path, cv_path):
            if path and os.path.exists(path):
                # Hash file content in chunks
                with open(path, 'rb') as f:
                    while chunk := f.read(8192):
                        sha256.update(chunk)
            else:
                # Add path name as fallback string if file is mock/absent
                sha256.update(str(path).encode('utf-8'))
        return sha256.hexdigest()[:16]

    def render_dashboard(self, cop: CandidateOperatingProfile):
        """Prints a highly premium, systems-oriented ASCII telemetry dashboard of the COP."""
        print("=" * 80)
        print(f"      MCIF CANDIDATE INTELLIGENCE PROFILE: {cop.candidate_id}")
        print("=" * 80)
        
        print("\n[I] STATIC GROUND STATE PROFILE (CV Credentials)")
        print(f"  • Cumulative Tenure : {cop.static_profile.career_topology.total_tenure_months} months ({cop.static_profile.career_topology.number_of_roles} roles)")
        print(f"  • Avg Role Duration : {cop.static_profile.career_topology.mean_role_duration_months} months")
        print(f"  • Metric Density     : {cop.static_profile.accomplishment_metric_density * 100:.2f}% (quantitative descriptors)")
        print("  • Declared Skills    :")
        for skill in cop.static_profile.declared_skills:
            print(f"    - {skill.skill_name:<28} (Est. Exp: {skill.years_of_experience or 1.0:>3.1f} yrs)")

        print("\n[II] DYNAMIC SPEECH & COMMUNICATIVE DESCRIPTORS")
        desc = cop.communicative_descriptors
        print(f"  • Pacing (WPM)       : Mean: {desc.verbal_pacing.mean_words_per_minute:.1f} WPM | Var: {desc.verbal_pacing.pacing_variance:.2f}")
        print(f"  • Articulation Rate  : {desc.verbal_pacing.articulation_rate:.1f} words/minute (excluding silent pauses)")
        print(f"  • Vocal Dynamics     : Pitch Var: {desc.vocal_dynamics.f0_std_dev_hz:.2f} Hz | Pause Ratio: {desc.vocal_dynamics.unfilled_pause_ratio*100:.2f}%")
        print(f"  • Kinesic Stability  : Gaze Stability: {desc.kinesic_dynamics.gaze_stability_ratio*100:.1f}% | Postural Shifts: {desc.kinesic_dynamics.postural_shifts}")

        print("\n[III] STATIC-DYNAMIC VERIFICATION (Credential Match)")
        corr = cop.static_dynamic_correlation
        print(f"  • Cognitive Stress   : {corr.cognitive_load_anomalies_detected} anomalies detected (High pacing fluctuations during credential discussion)")
        print("  • Articulation Confidence Mapping:")
        for align in corr.credential_articulation_alignment:
            status = " [UNVERIFIED]" if align.dynamic_articulation_confidence == 0 else f" [VERIFIED: {align.dynamic_articulation_confidence * 100:.0f}% Confidence]"
            print(f"    - {align.skill_name:<28} : Density: {align.semantic_density_score:>5.2f}% {status}")

        print("\n[IV] BEHAVIORAL CONTEXT & COGNITIVE THEMES")
        print(f"  • Narrative Style    : {cop.behavioral_context.structural_narrative_style}")
        print("  • Behavioral Cues    :")
        for cue in cop.behavioral_context.adaptability_markers:
            print(f"    - {cue}")
            
        print("\n[V] PIPELINE TELEMETRY")
        print(f"  • Processed At       : {cop.analysis_metadata.timestamp.strftime('%Y-%m-%d %H:%M:%S')} UTC")
        print(f"  • Execution Time     : {cop.analysis_metadata.duration_seconds:.2f} seconds | Version: {cop.analysis_metadata.pipeline_version}")
        print("=" * 80)
        print("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multimodal Candidate Intelligence Framework (MCIF) CLI Runner")
    parser.add_argument("--video", type=str, default="", help="Path to raw candidate video MP4 file")
    parser.add_argument("--cv", type=str, default="", help="Path to candidate resume PDF/Text file")
    parser.add_argument("--id", type=str, default="KOVON_ALPHA_01", help="Target unique candidate ID identifier")
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config.yaml switches")
    
    args = parser.parse_args()
    
    try:
        orchestrator = MCIFPipelineOrchestrator(args.config)
        cop_profile = orchestrator.run(args.video, args.cv, args.id)
        orchestrator.render_dashboard(cop_profile)
    except Exception as e:
        print(f"[Orchestrator CLI] Critical execution error: {e}")
        sys.exit(1)
