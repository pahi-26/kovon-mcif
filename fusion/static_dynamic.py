import re
from core.schemas import (
    CVOutput, TranscriptionOutput, CommunicativeDescriptors,
    StaticDynamicCorrelation, CredentialArticulationAlignment
)

class StaticDynamicCorrelationEngine:
    """
    Core cross-scale coupling engine. Correlates the static ground state (CV credentials)
    with the dynamic kinetic trajectory (real-time interview transcription and behaviors)
    to verify skills and detect high cognitive load anomalies.
    """

    def __init__(self, config: dict = None):
        self.config = config or {}
        # Define concept groups for CV skill verification matching
        self.skill_concepts = {
            "Python": [r"python", r"script", r"django", r"fastapi", r"numpy", r"pandas"],
            "C++": [r"c\+\+", r"cpp", r"cmake", r"pointers", r"template", r"memory management"],
            "Kubernetes": [r"kubernetes", r"k8s", r"pod", r"helm", r"deployment", r"cluster"],
            "Docker": [r"docker", r"container", r"dockerfile", r"compose", r"image"],
            "PyTorch": [r"pytorch", r"tensor", r"loss", r"gradient", r"backward", r"optimizer"],
            "High Performance Computing": [r"hpc", r"slurm", r"cluster", r"parallel", r"mpi", r"cuda"],
            "Workflow Orchestration": [r"workflow", r"orchestration", r"nextflow", r"snakemake", r"dag", r"pipeline"],
            "React": [r"react", r"component", r"hooks", r"jsx", r"state", r"props"],
            "Scientific Computing": [r"scientific", r"simulation", r"molecular dynamics", r"qm/mm", r"interatomic"]
        }

    def correlate(
        self, 
        cv_profile: CVOutput, 
        transcript: TranscriptionOutput,
        descriptors: CommunicativeDescriptors
    ) -> StaticDynamicCorrelation:
        """
        Cross-correlates static CV skills with spoken words in the transcript,
        calculates articulation alignment confidence, and identifies potential 
        cognitive load anomalies.
        """
        text_lower = transcript.text.lower()
        alignments = []
        anomalies_count = 0

        # 1. Credential Articulation Alignment
        for skill in cv_profile.declared_skills:
            skill_name = skill.skill_name
            concepts = self.skill_concepts.get(skill_name, [skill_name.lower()])
            
            # Count conceptual matches in the transcript text
            match_count = 0
            for concept_pattern in concepts:
                matches = re.findall(concept_pattern, text_lower)
                match_count += len(matches)
                
            # If they speak about the concepts matching their CV skill
            if match_count > 0:
                # Dynamic Articulation Confidence score combines CV years of experience 
                # and verbal articulation density of related concepts
                density = match_count / max(1, len(transcript.words))
                # Scale between 0.1 and 1.0
                confidence = min(0.3 + (density * 10) + (skill.years_of_experience or 1) * 0.05, 1.0)
                
                alignments.append(CredentialArticulationAlignment(
                    skill_name=skill_name,
                    dynamic_articulation_confidence=round(confidence, 2),
                    semantic_density_score=round(density * 100, 2)
                ))
            else:
                # Claimed but not spoken
                alignments.append(CredentialArticulationAlignment(
                    skill_name=skill_name,
                    dynamic_articulation_confidence=0.0,
                    semantic_density_score=0.0
                ))

        # 2. Cognitive Load Anomalies
        # Indicators of high cognitive loading:
        # High pacing variance (stuttering/burstiness) AND high unfilled pause ratio
        pacing_var = descriptors.verbal_pacing.pacing_variance
        pause_ratio = descriptors.vocal_dynamics.unfilled_pause_ratio
        gaze_stability = descriptors.kinesic_dynamics.gaze_stability_ratio
        
        # High-entropy communication signatures:
        if pacing_var > 30.0 and pause_ratio > 0.15:
            anomalies_count += 1
            
        # Add visual indicators: stable gaze drops combined with high pauses
        if gaze_stability < 0.85 and pause_ratio > 0.18:
            anomalies_count += 1

        return StaticDynamicCorrelation(
            credential_articulation_alignment=alignments,
            cognitive_load_anomalies_detected=anomalies_count
        )
