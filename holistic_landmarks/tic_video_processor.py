# English comments throughout. Preprocessing utility (not training): processes Tic videos with the
# MediaPipe Holistic API to extract frames and pose/face/hand landmarks, optional face blendshapes,
# cropped faces, and JSON output. Lives under ``utils/holistic_landmarks/``; place ``face_landmarker.task``
# next to this file if using blendshapes. Run from the repo root so relative paths to DATA/ resolve.
import cv2
import mediapipe as mp
import numpy as np
import os
import json
import argparse
from pathlib import Path
from tqdm import tqdm

class TicVideoProcessor:
    """
    A class to process Tic videos using MediaPipe Holistic API.
    Extracts frames and analyzes pose, face, and hand landmarks.
    """
    
    def __init__(self, config=None, blendshape_model_path=None):
        """Initialize the processor with MediaPipe Holistic configuration."""
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.mp_holistic = mp.solutions.holistic

        # MediaPipe Tasks for face blendshapes (optional)
        self.mp_tasks = getattr(mp, "tasks", None)

        # Default configuration
        self.config = {
            'static_image_mode': False,
            'model_complexity': 1,
            'smooth_landmarks': True,
            'enable_segmentation': False,
            'smooth_segmentation': True,
            'refine_face_landmarks': False,
            'min_detection_confidence': 0.5,
            'min_tracking_confidence': 0.5,
            # Optional: enable face blendshape extraction using a .task model file
            'enable_blendshapes': True,
        }

        if config:
            self.config.update(config)

        def _normalize_task_path(p: str) -> str:
            # MediaPipe Tasks on Windows is picky about asset paths.
            # Normalize to an absolute, forward-slash path.
            return str(Path(p).expanduser().resolve()).replace("\\", "/")

        # Optional: load .task as bytes to avoid Windows path-resolution issues.
        self.blendshape_model_buffer = None

        # Default .task model path: same folder as this file
        if blendshape_model_path is None:
            default_task_path = Path(__file__).with_name("face_landmarker.task")
            self.blendshape_model_path = _normalize_task_path(str(default_task_path)) if default_task_path.exists() else None
            if default_task_path.exists():
                with open(default_task_path, "rb") as f:
                    self.blendshape_model_buffer = f.read()
        else:
            self.blendshape_model_path = _normalize_task_path(str(blendshape_model_path))
            task_p = Path(blendshape_model_path)
            if task_p.exists():
                with open(task_p, "rb") as f:
                    self.blendshape_model_buffer = f.read()

    def _extract_face_crop(self, frame, face_landmarks, out_size=224, pad_ratio=0.2):
        """Crop face region from frame using face landmarks."""
        if face_landmarks is None or not face_landmarks.landmark:
            return None

        h, w = frame.shape[:2]
        xs = [lm.x for lm in face_landmarks.landmark]
        ys = [lm.y for lm in face_landmarks.landmark]
        xmin, xmax = max(0.0, min(xs)), min(1.0, max(xs))
        ymin, ymax = max(0.0, min(ys)), min(1.0, max(ys))
        bw = xmax - xmin
        bh = ymax - ymin
        if bw <= 0 or bh <= 0:
            return None

        pad_x = bw * pad_ratio
        pad_y = bh * pad_ratio
        x0 = int(max(0, (xmin - pad_x) * w))
        y0 = int(max(0, (ymin - pad_y) * h))
        x1 = int(min(w, (xmax + pad_x) * w))
        y1 = int(min(h, (ymax + pad_y) * h))
        if x1 <= x0 or y1 <= y0:
            return None

        crop = frame[y0:y1, x0:x1]
        if crop.size == 0:
            return None
        return cv2.resize(crop, (out_size, out_size))
    
    def extract_frames(self, video_path, output_dir=None, frame_interval=1):
        """
        Extract frames from video at specified intervals.
        
        Args:
            video_path: Path to the video file
            output_dir: Directory to save frames (optional)
            frame_interval: Extract every nth frame (1 = every frame)
            
        Returns:
            List of extracted frames as numpy arrays
        """
        cap = cv2.VideoCapture(video_path)
        frames = []
        frame_count = 0
        extracted_count = 0
        
        if not cap.isOpened():
            raise ValueError(f"Cannot open video file: {video_path}")
        
        # Create output directory if specified
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        while True:
            success, frame = cap.read()
            if not success:
                break
            
            if frame_count % frame_interval == 0:
                frames.append(frame.copy())
                
                # Save frame if output directory specified
                if output_dir:
                    frame_filename = f"frame_{extracted_count:06d}.jpg"
                    cv2.imwrite(os.path.join(output_dir, frame_filename), frame)
                
                extracted_count += 1
            
            frame_count += 1
        
        cap.release()
        print(f"Extracted {len(frames)} frames from {video_path}")
        return frames
    
    def _serialize_blendshapes(self, face_blendshapes):
        """Serialize first face's blendshapes to a simple {name: score} dict."""
        if not face_blendshapes or len(face_blendshapes) == 0:
            return None

        first = face_blendshapes[0]
        categories = getattr(first, "categories", first)
        blend_map = {}
        for category in categories:
            blend_map[category.category_name] = float(category.score)
        return blend_map if blend_map else None

    def process_frame(self, frame, holistic_model, face_blendshape_detector=None):
        """
        Process a single frame with MediaPipe Holistic.
        
        Args:
            frame: Input frame as numpy array
            holistic_model: MediaPipe Holistic model instance
            
        Returns:
            Dictionary containing landmarks and processed frame
        """
        # Convert BGR to RGB
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Process the frame with Holistic
        results = holistic_model.process(rgb_frame)

        # Extract landmarks
        landmarks_data = {
            'pose_landmarks': self._extract_landmarks(results.pose_landmarks),
            'pose_world_landmarks': self._extract_world_landmarks(results.pose_world_landmarks),
            'face_landmarks': self._extract_landmarks(results.face_landmarks),
            'left_hand_landmarks': self._extract_landmarks(results.left_hand_landmarks),
            'right_hand_landmarks': self._extract_landmarks(results.right_hand_landmarks)
        }

        # Optional: extract face blendshapes using MediaPipe Tasks FaceLandmarker.
        # Prefer running on a face crop from Holistic landmarks; fallback to full frame.
        blendshape_data = None
        if face_blendshape_detector is not None and self.mp_tasks is not None:
            detection_result = None
            if results.face_landmarks is not None:
                face_crop_bgr = self._extract_face_crop(frame, results.face_landmarks, out_size=256, pad_ratio=0.25)
                if face_crop_bgr is not None:
                    crop_rgb = cv2.cvtColor(face_crop_bgr, cv2.COLOR_BGR2RGB)
                    crop_image = mp.Image(
                        image_format=mp.ImageFormat.SRGB,
                        data=crop_rgb,
                    )
                    detection_result = face_blendshape_detector.detect(crop_image)

            # Fallback: run on full frame if crop path gave no blendshapes.
            if (
                detection_result is None
                or detection_result.face_blendshapes is None
                or len(detection_result.face_blendshapes) == 0
            ):
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )
                detection_result = face_blendshape_detector.detect(mp_image)

            blendshape_data = self._serialize_blendshapes(detection_result.face_blendshapes)

        # Draw annotations on frame
        annotated_frame = self._draw_annotations(frame.copy(), results)

        return {
            'landmarks': landmarks_data,
            'annotated_frame': annotated_frame,
            'segmentation_mask': results.segmentation_mask if self.config['enable_segmentation'] else None,
            'face_blendshapes': blendshape_data,
            'face_landmarks_obj': results.face_landmarks,
        }
    
    def _extract_landmarks(self, landmarks):
        """Extract landmark coordinates to list format."""
        if landmarks is None:
            return None
        
        return [
            {
                'x': landmark.x,
                'y': landmark.y,
                'z': landmark.z,
            }
            for landmark in landmarks.landmark
        ]
    
    def _extract_world_landmarks(self, world_landmarks):
        """Extract world landmark coordinates to list format."""
        if world_landmarks is None:
            return None
        
        return [
            {
                'x': landmark.x,
                'y': landmark.y,
                'z': landmark.z,
            }
            for landmark in world_landmarks.landmark
        ]
    
    def _draw_annotations(self, frame, results):
        """Draw MediaPipe annotations on the frame."""
        # Draw face landmarks
        if results.face_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                results.face_landmarks,
                self.mp_holistic.FACEMESH_CONTOURS,
                landmark_drawing_spec=None,
                connection_drawing_spec=self.mp_drawing_styles.get_default_face_mesh_contours_style()
            )
        
        # Draw pose landmarks
        if results.pose_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                results.pose_landmarks,
                self.mp_holistic.POSE_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_pose_landmarks_style()
            )
        
        # Draw hand landmarks
        if results.left_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                results.left_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_hand_landmarks_style()
            )
        
        if results.right_hand_landmarks:
            self.mp_drawing.draw_landmarks(
                frame,
                results.right_hand_landmarks,
                self.mp_holistic.HAND_CONNECTIONS,
                landmark_drawing_spec=self.mp_drawing_styles.get_default_hand_landmarks_style()
            )
        
        return frame
    
    def process_video(
        self,
        video_path,
        output_dir=None,
        frame_interval=1,
        save_frames=False,
        save_landmarks=True,
        save_cropped_faces=False,
        face_crop_size=224,
        landmarks_filename=None,
    ):
        """
        Process entire video with MediaPipe Holistic.
        
        Args:
            video_path: Path to the video file
            output_dir: Directory to save results
            frame_interval: Process every nth frame
            save_frames: Whether to save annotated frames
            save_landmarks: Whether to save landmark data
            
        Returns:
            List of processing results for each frame
        """
        # Create output directory
        if output_dir:
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            frames_dir = os.path.join(output_dir, 'frames')
            annotated_dir = os.path.join(output_dir, 'annotated')
            cropped_faces_dir = os.path.join(output_dir, 'cropped_faces')
            
            if save_frames:
                Path(frames_dir).mkdir(parents=True, exist_ok=True)
                Path(annotated_dir).mkdir(parents=True, exist_ok=True)
            if save_cropped_faces:
                Path(cropped_faces_dir).mkdir(parents=True, exist_ok=True)
        
        # Extract frames
        frames = self.extract_frames(video_path, frames_dir if save_frames else None, frame_interval)
        
        # Prepare optional face blendshape detector (MediaPipe Tasks FaceLandmarker)
        face_blendshape_detector = None
        if (
            self.config.get('enable_blendshapes', False)
            and self.mp_tasks is not None
            and (self.blendshape_model_buffer is not None or self.blendshape_model_path is not None)
        ):
            if self.blendshape_model_buffer is not None:
                base_options = self.mp_tasks.BaseOptions(model_asset_buffer=self.blendshape_model_buffer)
            else:
                base_options = self.mp_tasks.BaseOptions(model_asset_path=self.blendshape_model_path)
            options = self.mp_tasks.vision.FaceLandmarkerOptions(
                base_options=base_options,
                min_face_detection_confidence=0.5,
                min_face_presence_confidence=0.5,
                output_face_blendshapes=True,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                running_mode=self.mp_tasks.vision.RunningMode.IMAGE,
            )
            face_blendshape_detector = self.mp_tasks.vision.FaceLandmarker.create_from_options(options)
        elif self.config.get('enable_blendshapes', False):
            # Simple diagnostics to help understand why blendshapes might be null
            if self.blendshape_model_path is None:
                print("Warning: enable_blendshapes=True but no face_landmarker.task model was found.")
            if self.mp_tasks is None:
                print("Warning: enable_blendshapes=True but this MediaPipe version has no 'tasks' module.")

        # Process frames with MediaPipe Holistic
        results_list = []

        # Holistic does not know about our custom config keys (e.g. enable_blendshapes),
        # so filter them out before constructing the model.
        holistic_config = {
            k: v
            for k, v in self.config.items()
            if k not in ('enable_blendshapes',)
        }

        face_landmark_frames = 0
        blendshape_frames = 0
        with self.mp_holistic.Holistic(**holistic_config) as holistic:
            pbar = tqdm(enumerate(frames), total=len(frames), desc=f"Frames: {Path(video_path).name}")
            for i, frame in pbar:

                result = self.process_frame(frame, holistic, face_blendshape_detector)
                # Frame index here matches the "extracted/cut frames" order (0-based)
                # and is also used for cropped_faces naming: cropped_faces/face_{i:06d}.jpg
                result["frame_index"] = i
                results_list.append(result)
                if result.get('face_landmarks_obj') is not None:
                    face_landmark_frames += 1
                if result.get('face_blendshapes') is not None:
                    blendshape_frames += 1

                # Save annotated frame if requested
                if save_frames and output_dir:
                    annotated_filename = f"annotated_frame_{i:06d}.jpg"
                    cv2.imwrite(
                        os.path.join(annotated_dir, annotated_filename),
                        result['annotated_frame']
                    )
                if save_cropped_faces and output_dir:
                    face_crop = self._extract_face_crop(
                        frame,
                        result.get('face_landmarks_obj'),
                        out_size=face_crop_size
                    )
                    if face_crop is not None:
                        crop_filename = f"face_{i:06d}.jpg"
                        cv2.imwrite(os.path.join(cropped_faces_dir, crop_filename), face_crop)

        # Save landmarks + optional blendshapes data
        if save_landmarks and output_dir:
            landmarks_name = landmarks_filename if landmarks_filename else 'landmarks.json'
            landmarks_file = os.path.join(output_dir, landmarks_name)
            with open(landmarks_file, 'w') as f:
                export_items = []
                for result in results_list:
                    # Flatten: keep pose/face/hand landmarks together with face_blendshapes
                    item = dict(result['landmarks'])
                    item["frame_index"] = result.get("frame_index")
                    item['face_blendshapes'] = result.get('face_blendshapes')
                    export_items.append(item)
                json.dump(export_items, f, indent=2)
            print(f"Landmarks (with optional blendshapes) saved to {landmarks_file}")
        
        print(f"Processing completed. {len(results_list)} frames processed.")
        if face_blendshape_detector is not None:
            print(
                f"Blendshape stats: face_landmarks={face_landmark_frames}/{len(results_list)}, "
                f"face_blendshapes={blendshape_frames}/{len(results_list)}"
            )
        return results_list


def infer_ids_from_video_path(video_path: Path):
    """Infer participant_id and video_id from a video path.

    Assumes layout like .../<participant_id>/<video_filename>.mp4
    and uses the full filename stem as video_id to avoid duplicating
    the participant_id in the path.
    """
    participant_id = video_path.parent.name if video_path.parent else "unknown_participant"
    video_id = video_path.stem
    return participant_id, video_id


def collect_videos(data_root: Path, participant_id=None, video_id=None):
    if not data_root.exists():
        raise FileNotFoundError(f"Data root not found: {data_root}")

    videos = sorted(data_root.rglob("*.mp4"))
    if participant_id:
        videos = [v for v in videos if v.parent.name == participant_id]
    if video_id:
        videos = [v for v in videos if video_id in v.stem]
    return videos

def main():
    """Main function to run the Tic video processor from command line."""
    parser = argparse.ArgumentParser(description='Process Tic videos with MediaPipe Holistic')
    parser.add_argument('video_path', nargs='?', default=None, help='Path to one video file (single-video mode)')
    parser.add_argument('--data_root', default=None, help='Root directory containing participant video folders (batch mode)')
    parser.add_argument('--output_root', '-o', required=True, help='Root output directory')
    parser.add_argument('--participant_id', default=None, help='Process only this participant ID')
    parser.add_argument('--video_id', default=None, help='Process only videos whose stem contains this ID')
    parser.add_argument('--frame_interval', '-f', type=int, default=1, help='Process every nth frame')
    parser.add_argument('--model_complexity', '-m', type=int, default=1, choices=[0, 1, 2], help='Model complexity (0-2)')
    parser.add_argument('--enable_segmentation', '-s', action='store_true', help='Enable segmentation')
    parser.add_argument('--refine_face', '-r', action='store_true', help='Refine face landmarks')
    parser.add_argument('--save_frames', action='store_true', help='Save extracted raw frames and annotated frames')
    parser.add_argument('--save_cropped_faces', action='store_true', help='Save cropped face images')
    parser.add_argument('--face_crop_size', type=int, default=224, help='Face crop output size')
    parser.add_argument('--min_detection_confidence', type=float, default=0.5, help='Minimum detection confidence')
    parser.add_argument('--min_tracking_confidence', type=float, default=0.5, help='Minimum tracking confidence')
    
    args = parser.parse_args()
    
    # Create configuration
    config = {
        'model_complexity': args.model_complexity,
        'enable_segmentation': args.enable_segmentation,
        'refine_face_landmarks': args.refine_face,
        'min_detection_confidence': args.min_detection_confidence,
        'min_tracking_confidence': args.min_tracking_confidence
    }
    
    # Initialize processor
    processor = TicVideoProcessor(config)
    
    # Process video
    try:
        output_root = Path(args.output_root)
        output_root.mkdir(parents=True, exist_ok=True)

        if args.video_path:
            videos = [Path(args.video_path)]
        else:
            if args.data_root is None:
                raise ValueError("When video_path is not provided, --data_root is required.")
            videos = collect_videos(Path(args.data_root), args.participant_id, args.video_id)

        if len(videos) == 0:
            raise ValueError("No videos found for current selection.")

        for video in tqdm(videos, desc="Videos"):
            participant_id, vid = infer_ids_from_video_path(video)
            out_dir = output_root / participant_id / vid
            out_dir.mkdir(parents=True, exist_ok=True)
            landmarks_filename = f"{participant_id}_{vid}_landmarks.json"
            processor.process_video(
                str(video),
                str(out_dir),
                args.frame_interval,
                args.save_frames,
                True,
                args.save_cropped_faces,
                args.face_crop_size,
                landmarks_filename,
            )
        print("Video processing completed successfully!")
        
    except Exception as e:
        print(f"Error processing video: {e}")

if __name__ == "__main__":
    main()