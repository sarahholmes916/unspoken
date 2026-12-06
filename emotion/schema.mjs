// Shared contract; tests enforce equality with schema.json.
export const SCHEMA = {
  "version": 1,
  "format": "unspoken.emotion_dataset",
  "classes": [
    "Neutral",
    "Confused",
    "Pleased",
    "Surprised",
    "Frustrated"
  ],
  "native": [
    "_neutral",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeLookDownLeft",
    "eyeLookDownRight",
    "eyeLookInLeft",
    "eyeLookInRight",
    "eyeLookOutLeft",
    "eyeLookOutRight",
    "eyeLookUpLeft",
    "eyeLookUpRight",
    "eyeSquintLeft",
    "eyeSquintRight",
    "eyeWideLeft",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawOpen",
    "jawRight",
    "mouthClose",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthFunnel",
    "mouthLeft",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthPucker",
    "mouthRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "noseSneerLeft",
    "noseSneerRight"
  ],
  "engineered": [
    "brow_furrow",
    "raised_eyebrows",
    "smile",
    "squint",
    "mouth_opening"
  ],
  "statistics": [
    "mean",
    "max",
    "std",
    "baseline_delta",
    "duration_s",
    "onset_velocity"
  ],
  "features": {
    "stable_start_ms": 2000,
    "stable_end_ms": 4000,
    "max_gap_ms": 200,
    "smooth_window_ms": 100,
    "sigma_multiplier": 3,
    "std_floor": 0.01,
    "min_stable_frames": 20,
    "min_full_frames": 50,
    "min_valid_fraction": 0.8,
    "min_stable_coverage_ms": 1600
  },
  "blocks": 6,
  "per_class_per_block": 10,
  "trial_ms": 5000,
  "split": {
    "train": [
      1,
      2,
      3,
      4
    ],
    "validation": [
      5
    ],
    "test": [
      6
    ]
  }
};
