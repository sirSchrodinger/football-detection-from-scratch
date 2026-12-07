"""Online multi-object tracking of players (tracking by detection).

    boxes.py          box formats and (buffered) IoU
    kalman.py         constant-velocity Kalman filter on the box, batched over tracks
    tracker.py        v0: ByteTrack-style two-stage association and the track life cycle, in image pixels
    ground.py         image boxes onto the pitch plane and back through a camera model
    pitch_kalman.py   constant-velocity Kalman filter on the pitch, metres and seconds
    pitch_tracker.py  v1: the same life cycle on the pitch plane, Mahalanobis + score association
    motion.py         players' velocities from the decoder's motion vectors, between detections

Evaluation lives in tracking.eval (independent of this package).
"""
from tracking.track.pitch_tracker import PitchTracker, PitchTrackerConfig, track_sequence_pitch
from tracking.track.tracker import ByteTracker, TrackerConfig, track_sequence

__all__ = ["ByteTracker", "TrackerConfig", "track_sequence", "PitchTracker", "PitchTrackerConfig",
           "track_sequence_pitch"]
