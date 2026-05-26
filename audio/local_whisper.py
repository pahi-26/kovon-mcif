import os
from core.interfaces import AudioTranscriber
from core.schemas import TranscriptionOutput, WordToken

class LocalWhisperTranscriber(AudioTranscriber):
    """
    Concrete implementation of AudioTranscriber interface using faster-whisper.
    Performs localized, high-speed ASR on CPU/GPU, producing precise word-level
    timestamps and confidence metrics.
    """
    
    def __init__(self, config: dict = None):
        self.config = config or {}
        local_cfg = self.config.get("audio", {}).get("transcription", {}).get("local", {})
        
        self.model_size = local_cfg.get("model_size", "base")
        self.device = local_cfg.get("device", "cpu")
        self.compute_type = local_cfg.get("compute_type", "float32")
        self.model = None

    def _initialize_model(self):
        """Lazy load model to minimize startup overhead."""
        if self.model is None:
            try:
                from faster_whisper import WhisperModel
                print(f"[Whisper] Initializing local WhisperModel '{self.model_size}' on '{self.device}'...")
                self.model = WhisperModel(
                    self.model_size, 
                    device=self.device, 
                    compute_type=self.compute_type
                )
            except ImportError:
                print("[Whisper] Warning: 'faster-whisper' package not installed. Pipeline will use mock transcriber.")
                self.model = "mock"
            except Exception as e:
                print(f"[Whisper] Error loading model: {e}. Falling back to mock transcriber.")
                self.model = "mock"

    def transcribe(self, audio_path: str) -> TranscriptionOutput:
        """
        Transcribes target WAV/MP3 file. Automatically falls back to mock 
        transcription if file does not exist or if dependencies are missing.
        """
        self._initialize_model()

        if not audio_path or not os.path.exists(audio_path) or self.model == "mock":
            print(f"[Whisper] File '{audio_path}' not found or using mock mode. Generating mock transcript...")
            return self._generate_mock_transcription()

        try:
            segments, info = self.model.transcribe(audio_path, word_timestamps=True)
            
            full_text = ""
            word_tokens = []
            
            for segment in segments:
                full_text += segment.text + " "
                if segment.words:
                    for word in segment.words:
                        word_tokens.append(WordToken(
                            word=word.word.strip(),
                            start=round(word.start, 3),
                            end=round(word.end, 3),
                            confidence=round(word.probability, 3)
                        ))
            
            return TranscriptionOutput(
                text=full_text.strip(),
                language=info.language,
                words=word_tokens,
                duration_seconds=round(info.duration, 2)
            )
            
        except Exception as e:
            print(f"[Whisper] Error during local transcription: {e}. Falling back to mock data.")
            return self._generate_mock_transcription()

    def _generate_mock_transcription(self) -> TranscriptionOutput:
        """Generates realistic structured transcript for system testing."""
        mock_script = [
            ("Hello", 0.1, 0.5), ("and", 0.5, 0.7), ("thank", 0.7, 0.9), ("you", 0.9, 1.1),
            ("for", 1.1, 1.3), ("this", 1.3, 1.5), ("interview.", 1.5, 2.1),
            ("My", 2.5, 2.7), ("background", 2.7, 3.2), ("is", 3.2, 3.4), ("primarily", 3.4, 4.0),
            ("in", 4.0, 4.1), ("computational", 4.1, 4.8), ("materials", 4.8, 5.3), ("physics.", 5.3, 6.0),
            ("I", 6.8, 7.0), ("have", 7.0, 7.2), ("designed", 7.2, 7.6), ("QM/MM", 7.6, 8.2),
            ("simulation", 8.2, 8.8), ("pipelines", 8.8, 9.4), ("and", 9.4, 9.6), ("large-scale", 9.6, 10.2),
            ("HPC", 10.2, 10.6), ("workflow", 10.6, 11.2), ("orchestration", 11.2, 12.0),
            ("infrastructure", 12.0, 12.8), ("using", 12.8, 13.2), ("Kubernetes.", 13.2, 14.1),
            ("When", 15.0, 15.2), ("optimizing", 15.2, 15.8), ("reactive", 15.8, 16.3),
            ("molecular", 16.3, 16.8), ("dynamics", 16.8, 17.4), ("workloads,", 17.4, 18.0),
            ("we", 18.0, 18.2), ("achieved", 18.2, 18.7), ("a", 18.7, 18.8), ("three", 18.8, 19.1),
            ("point", 19.1, 19.4), ("five", 19.4, 19.7), ("times", 19.7, 20.0), ("speedup", 20.0, 20.6),
            ("by", 20.6, 20.8), ("structuring", 20.8, 21.4), ("custom", 21.4, 21.8), ("descriptors", 21.8, 22.4),
            ("to", 22.4, 22.6), ("validate", 22.6, 23.2), ("potential", 23.2, 23.8), ("fields.", 23.8, 24.5)
        ]
        
        words = [WordToken(word=w, start=s, end=e, confidence=0.98) for w, s, e in mock_script]
        full_text = " ".join([w.word for w in words])
        
        return TranscriptionOutput(
            text=full_text,
            language="en",
            words=words,
            duration_seconds=30.0
        )
