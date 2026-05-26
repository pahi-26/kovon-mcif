from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime

# ==========================================
# 1. Base / Audio schemas
# ==========================================

class WordToken(BaseModel):
    word: str = Field(..., description="The spoken word token")
    start: float = Field(..., description="Start timestamp of the word in seconds")
    end: float = Field(..., description="End timestamp of the word in seconds")
    confidence: float = Field(..., description="Model confidence score (0.0 to 1.0)")

class TranscriptionOutput(BaseModel):
    text: str = Field(..., description="Full transcribed text")
    language: str = Field(..., description="Detected language code")
    words: List[WordToken] = Field(default_factory=list, description="Word tokens with exact timestamps")
    duration_seconds: float = Field(..., description="Total duration of the audio clip")

# ==========================================
# 2. CV / Static schemas
# ==========================================

class CVSkill(BaseModel):
    skill_name: str = Field(..., description="Extracted skill identifier")
    ontology_uri: Optional[str] = Field(None, description="Linked ontology URI (e.g. ESCO/O*NET)")
    years_of_experience: Optional[float] = Field(None, description="Calculated years of experience for this skill")

class CareerRoleTransition(BaseModel):
    from_title: str = Field(..., description="Previous job title")
    to_title: str = Field(..., description="Succeeding job title")
    duration_months: int = Field(..., description="Duration spent in previous role in months")

class CareerTopology(BaseModel):
    total_tenure_months: int = Field(..., description="Total cumulative professional experience")
    number_of_roles: int = Field(..., description="Total number of distinct roles held")
    mean_role_duration_months: float = Field(..., description="Average tenure per role")
    role_transitions: List[CareerRoleTransition] = Field(default_factory=list, description="Chronological role transitions")

class CVOutput(BaseModel):
    declared_skills: List[CVSkill] = Field(default_factory=list, description="Extracted technical skill lists")
    career_topology: CareerTopology = Field(..., description="Parsed career journey parameters")
    accomplishment_metric_density: float = Field(..., description="Ratio of quantitative metrics to words in CV")

# ==========================================
# 3. Kinesic / Video schemas
# ==========================================

class FrameKinesicData(BaseModel):
    timestamp_ms: float = Field(..., description="Video timeline offset in milliseconds")
    gaze_stability: float = Field(..., description="Index of eye gaze focal stability (0.0 to 1.0)")
    head_pose_variance: float = Field(..., description="Angular velocity variance of head movement")
    gesture_motion_flux: float = Field(..., description="Optical flow motion flux of body/hands")

class KinesicOutput(BaseModel):
    frames: List[FrameKinesicData] = Field(default_factory=list, description="Time-series kinesic data points")
    mean_gaze_stability: float = Field(..., description="Average gaze stability index")
    postural_shifts_count: int = Field(..., description="Count of major skeletal alignments shifts")
    mean_gesture_energy: float = Field(..., description="Average optical flow gesture kinetic energy")

# ==========================================
# 4. Multi-modal / Fusion schemas
# ==========================================

class VerbalPacing(BaseModel):
    mean_words_per_minute: float = Field(..., description="Average speech speed in WPM")
    pacing_variance: float = Field(..., description="Standard deviation of WPM across blocks")
    articulation_rate: float = Field(..., description="Speech speed excluding pauses")

class VocalDynamics(BaseModel):
    f0_std_dev_hz: float = Field(..., description="Variance in voice pitch frequency contour")
    pause_frequency_per_minute: float = Field(..., description="Number of pauses per minute")
    unfilled_pause_ratio: float = Field(..., description="Ratio of silent pauses to total duration")

class KinesicDynamics(BaseModel):
    postural_shifts: int = Field(..., description="Count of skeletal alignment adjustments")
    gesture_energy_index: float = Field(..., description="Mean gestural acceleration index")
    gaze_stability_ratio: float = Field(..., description="Overall ratio of stable eye focus")

class CommunicativeDescriptors(BaseModel):
    verbal_pacing: VerbalPacing
    vocal_dynamics: VocalDynamics
    kinesic_dynamics: KinesicDynamics

class SemanticProfile(BaseModel):
    topic: str = Field(..., description="Main semantic topic domain of a discussion block")
    duration_spent: float = Field(..., description="Duration spent speaking on this topic in seconds")
    technical_density_index: float = Field(..., description="Proportion of technical tokens relative to block")
    structural_coherence_score: float = Field(..., description="Measures clarity and structural continuity of ideas")
    key_articulated_concepts: List[str] = Field(default_factory=list, description="List of key technical concepts named")

class CredentialArticulationAlignment(BaseModel):
    skill_name: str = Field(..., description="The CV skill being verified")
    dynamic_articulation_confidence: float = Field(..., description="Calculated matching confidence (0.0 to 1.0)")
    semantic_density_score: float = Field(..., description="Calculated technical richness index in interview")

class StaticDynamicCorrelation(BaseModel):
    credential_articulation_alignment: List[CredentialArticulationAlignment] = Field(default_factory=list)
    cognitive_load_anomalies_detected: int = Field(0, description="Count of dynamic acoustic/kinesic stress anomalies")

class BehavioralContext(BaseModel):
    adaptability_markers: List[str] = Field(default_factory=list, description="Identified dynamic speech and cue shifts")
    structural_narrative_style: str = Field(..., description="Primary speech pattern style e.g., STAR_Method")

# ==========================================
# 5. Core Unified COP schema
# ==========================================

class AnalysisMetadata(BaseModel):
    timestamp: datetime = Field(default_factory=datetime.utcnow, description="Time of pipeline completion")
    pipeline_version: str = Field("0.1.0", description="Framework software version")
    duration_seconds: float = Field(..., description="Total processing runtime duration")

class CandidateOperatingProfile(BaseModel):
    candidate_id: str = Field(..., description="Unique alphanumeric identifier of candidate")
    analysis_metadata: AnalysisMetadata
    static_profile: CVOutput = Field(..., description="Parsed historical resume credentials layer")
    communicative_descriptors: CommunicativeDescriptors = Field(..., description="Extracted dynamic behavioral descriptors")
    semantic_profiles: List[SemanticProfile] = Field(default_factory=list, description="Cognitive content summaries")
    static_dynamic_correlation: StaticDynamicCorrelation = Field(..., description="Fused verification correlation data")
    behavioral_context: BehavioralContext = Field(..., description="High-level narrative and context summary")
