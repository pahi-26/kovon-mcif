from abc import ABC, abstractmethod
from core.schemas import TranscriptionOutput, KinesicOutput, CVOutput, SemanticProfile, BehavioralContext

class AudioTranscriber(ABC):
    """
    Abstract interface for Speech-to-Text (ASR) engines.
    Swappable between local engines (Faster-Whisper) and cloud API wrappers (OpenAI).
    """
    @abstractmethod
    def transcribe(self, audio_path: str) -> TranscriptionOutput:
        """
        Transcribe an audio file into standard structured output containing 
        exact word-level timestamps and confidence metrics.
        """
        pass

class VideoDescriptorExtractor(ABC):
    """
    Abstract interface for visual spatiotemporal kinesics processing.
    Extracts geometric movement tracking (e.g. MediaPipe Mesh relative velocities).
    """
    @abstractmethod
    def extract_kinesics(self, video_path: str) -> KinesicOutput:
        """
        Processes video frames to track non-identifying landmarks, return normalized
        movement flux, head rotations, and gaze vectors over time.
        """
        pass

class CVParser(ABC):
    """
    Abstract interface for historical static resume credentials parsing.
    Splits, parses, standardizes skills, and generates career topologies.
    """
    @abstractmethod
    def parse_cv(self, cv_path: str) -> CVOutput:
        """
        Parses text structures from CV documents, mapping skill listings to ontologies
        and calculating career duration timelines.
        """
        pass

class SemanticAnalyzer(ABC):
    """
    Abstract interface for advanced text processing of transcripts.
    Faceted between local LLMs (Ollama Llama3) and cloud APIs (Gemini Flash).
    """
    @abstractmethod
    def extract_semantic_profiles(self, transcript: TranscriptionOutput) -> list[SemanticProfile]:
        """
        Segment the transcript into topic-based blocks and calculate 
        technical descriptor densities and structural coherence.
        """
        pass

    @abstractmethod
    def extract_behavioral_context(self, transcript: TranscriptionOutput) -> BehavioralContext:
        """
        Evaluate structural narrative style (e.g., STAR framework usage) and 
        contextual behavioral adaptability indicators.
        """
        pass
