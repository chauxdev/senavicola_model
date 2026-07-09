import cv2
import json
from seven_segment_detector import SevenSegmentDetector, PreprocessConfig, DetectionConfig

frame = cv2.imread('captura_1780579398.png')
cfg = {}
try:
    with open('calibration.json', 'r') as f:
        cfg = json.load(f)
except FileNotFoundError:
    pass

detector = SevenSegmentDetector(
    pre_cfg=PreprocessConfig(
        use_adaptive=cfg.get("use_adaptive", True),
        adaptive_block=cfg.get("adaptive_block", 11) | 1,
        adaptive_c=cfg.get("adaptive_c", 2),
        morph_kernel=cfg.get("morph_kernel", 3),
        use_clahe=bool(cfg.get("clahe_clip", 2.0) > 0.0),
        clahe_clip=cfg.get("clahe_clip", 2.0),
        dark_digits=True
    ),
    det_cfg=DetectionConfig(
        segment_threshold=cfg.get("segment_threshold", 0.15),
        min_display_area=cfg.get("min_display_area", 0.01),
        max_display_area=cfg.get("max_display_area", 0.90),
        min_aspect_ratio=cfg.get("min_aspect_ratio", 1.5),
        max_aspect_ratio=cfg.get("max_aspect_ratio", 10.0),
        use_manual_roi=bool(cfg.get("use_manual_roi", False)),
        manual_roi_x_pct=cfg.get("manual_roi_x", 10) / 100.0,
        manual_roi_y_pct=cfg.get("manual_roi_y", 10) / 100.0,
        manual_roi_w_pct=cfg.get("manual_roi_w", 80) / 100.0,
        manual_roi_h_pct=cfg.get("manual_roi_h", 80) / 100.0,
        digit_min_width=5,
        digit_min_height=10
    )
)

result = detector.process_frame(frame)
print("Display rect:", result["display_rect"])
for i, d in enumerate(result["digits"]):
    print(f"Digit {i}: {d['digit']} - BBox: {d['bbox']} - Segments: {d['segments']}")
