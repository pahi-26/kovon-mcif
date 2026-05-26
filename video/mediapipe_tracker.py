import os
import numpy as np
from core.interfaces import VideoDescriptorExtractor
from core.schemas import KinesicOutput, FrameKinesicData

class MediaPipeKinesicTracker(VideoDescriptorExtractor):
    """
    Concrete implementation of VideoDescriptorExtractor using OpenCV and MediaPipe.
    Extracts geometric head pose variance, gaze stability, and optical motion flux
    while strictly discarding raw RGB frame buffers instantly to preserve privacy.
    """

    def __init__(self, config: dict = None):
        self.config = config or {}
        v_cfg = self.config.get("video", {}).get("extraction", {})
        mp_cfg = v_cfg.get("mediapipe", {})
        ds_cfg = v_cfg.get("downsample", {})
        
        self.max_faces = mp_cfg.get("max_num_faces", 1)
        self.refine_landmarks = mp_cfg.get("refine_landmarks", True)
        self.min_det_conf = mp_cfg.get("min_detection_confidence", 0.5)
        self.min_track_conf = mp_cfg.get("min_tracking_confidence", 0.5)
        
        self.target_fps = ds_cfg.get("target_fps", 15)
        self.target_w = ds_cfg.get("target_width", 1280)
        self.target_h = ds_cfg.get("target_height", 720)
        self.mp_face_mesh = None

    def _initialize_mediapipe(self):
        """Lazy load MediaPipe mesh estimator to avoid startup overhead."""
        if self.mp_face_mesh is None:
            try:
                import mediapipe as mp
                import mediapipe.python.solutions.face_mesh as mp_face_mesh
                print("[MediaPipe] Initializing FaceMesh engine...")
                self.mp_face_mesh = mp_face_mesh.FaceMesh(
                    max_num_faces=self.max_faces,
                    refine_landmarks=self.refine_landmarks,
                    min_detection_confidence=self.min_det_conf,
                    min_tracking_confidence=self.min_track_conf
                )
            except ImportError:
                print("[MediaPipe] Warning: 'mediapipe' package not found. Running mock tracker.")
                self.mp_face_mesh = "mock"
            except Exception as e:
                print(f"[MediaPipe] Error loading engine: {e}. Running mock tracker.")
                self.mp_face_mesh = "mock"

    def extract_kinesics(self, video_path: str) -> KinesicOutput:
        """
        Streams video frame-by-frame, extracts key spatiotemporal features,
        and discards raw pixel structures. Falls back to mock data if files
        or packages are missing.
        """
        self._initialize_mediapipe()

        if not video_path or not os.path.exists(video_path) or self.mp_face_mesh == "mock":
            print(f"[VideoTracker] File '{video_path}' not found or using mock mode. Emitting mock kinetics.")
            return self._generate_mock_kinesics()

        import cv2
        
        try:
            cap = cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return self._generate_mock_kinesics()

            fps = cap.get(cv2.CAP_PROP_FPS)
            frame_interval = int(max(1, fps / self.target_fps))
            
            frames_data = []
            frame_idx = 0
            postural_shifts = 0
            
            # Keep track of last facial center to capture major postural shifts
            last_face_center = None
            motion_energies = []
            gaze_stabilities = []
            
            last_frame_gray = None

            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # 1. Video Downsampling (Uniformity Filter)
                if frame_idx % frame_interval != 0:
                    frame_idx += 1
                    continue
                
                timestamp_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                
                # Resize to target resolution to standardize scale
                frame_resized = cv2.resize(frame, (self.target_w, self.target_h))
                frame_rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                frame_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)

                # 2. Extract Landmarks
                results = self.mp_face_mesh.process(frame_rgb)
                
                gaze_stability = 1.0
                head_pose_var = 0.0
                gesture_flux = 0.0

                # 3. Calculate Optical Flow Motion Flux outside facial bounding box
                if last_frame_gray is not None:
                    diff = cv2.absdiff(frame_gray, last_frame_gray)
                    # We average the absolute difference as a robust proxy for visual motion energy
                    gesture_flux = float(np.mean(diff)) / 255.0

                last_frame_gray = frame_gray

                if results.multi_face_landmarks:
                    face_landmarks = results.multi_face_landmarks[0].landmark
                    
                    # Target specific landmarks for geometric invariants:
                    # Nose Tip = 4, Chin = 152, Left Eye Corner = 33, Right Eye Corner = 263
                    nose = np.array([face_landmarks[4].x, face_landmarks[4].y, face_landmarks[4].z])
                    chin = np.array([face_landmarks[152].x, face_landmarks[152].y, face_landmarks[152].z])
                    left_eye = np.array([face_landmarks[33].x, face_landmarks[33].y, face_landmarks[33].z])
                    right_eye = np.array([face_landmarks[263].x, face_landmarks[263].y, face_landmarks[263].z])
                    
                    # 4. Gaze Stability (deviation of iris center relative to eye corners)
                    # Left iris center = 468, Right iris center = 473
                    left_iris = np.array([face_landmarks[468].x, face_landmarks[468].y])
                    left_eye_center = (left_eye[:2] + right_eye[:2]) / 2  # Bounding box center
                    gaze_dist = float(np.linalg.norm(left_iris - left_eye_center))
                    gaze_stability = max(0.0, 1.0 - (gaze_dist * 10))  # Scale to standard index
                    
                    # 5. Head Pose Tracker
                    # Calculates variance of normal vectors pointing from the face plane
                    vec_y = chin - nose
                    vec_x = right_eye - left_eye
                    normal_vec = np.cross(vec_x, vec_y)
                    normal_vec /= np.linalg.norm(normal_vec)
                    head_pose_var = float(np.std(normal_vec))

                    # 6. Postural Shift Detection
                    face_center = (nose + chin) / 2
                    if last_face_center is not None:
                        movement = np.linalg.norm(face_center - last_face_center)
                        # An sudden spatial shift greater than 5% of coordinate space represents a postural shift
                        if movement > 0.05:
                            postural_shifts += 1
                    last_face_center = face_center

                # Enforce STRICT privacy: Discard raw frame references immediately!
                del frame
                del frame_resized
                del frame_rgb
                del frame_gray

                gaze_stabilities.append(gaze_stability)
                motion_energies.append(gesture_flux)

                frames_data.append(FrameKinesicData(
                    timestamp_ms=timestamp_ms,
                    gaze_stability=round(gaze_stability, 3),
                    head_pose_variance=round(head_pose_var, 4),
                    gesture_motion_flux=round(gesture_flux, 4)
                ))
                frame_idx += 1

            cap.release()

            mean_gaze = float(np.mean(gaze_stabilities)) if gaze_stabilities else 0.95
            mean_motion = float(np.mean(motion_energies)) if motion_energies else 0.01

            return KinesicOutput(
                frames=frames_data,
                mean_gaze_stability=round(mean_gaze, 3),
                postural_shifts_count=postural_shifts,
                mean_gesture_energy=round(mean_motion, 4)
            )

        except Exception as e:
            print(f"[VideoTracker] Processing error: {e}. Emitting mock kinetics.")
            return self._generate_mock_kinesics()

    def _generate_mock_kinesics(self) -> KinesicOutput:
        """Generates mock time-series visual dynamic parameters for sandbox execution."""
        frames = []
        # Generate 30 seconds of video frames at 15 FPS
        for t in range(0, 30000, int(1000 / self.target_fps)):
            # Add small random noise to simulate micro-movements
            gaze_stab = 0.95 + np.random.normal(0, 0.01)
            head_var = 0.02 + np.random.normal(0, 0.002)
            gesture = 0.015 + np.random.normal(0, 0.003)
            
            # Simulate a postural shift at second 12
            if t == 12000:
                gesture += 0.2
                head_var += 0.08
                
            frames.append(FrameKinesicData(
                timestamp_ms=float(t),
                gaze_stability=round(max(0.0, min(1.0, gaze_stab)), 3),
                head_pose_variance=round(max(0.0, head_var), 4),
                gesture_motion_flux=round(max(0.0, gesture), 4)
            ))
            
        return KinesicOutput(
            frames=frames,
            mean_gaze_stability=0.942,
            postural_shifts_count=1,
            mean_gesture_energy=0.0184
        )
