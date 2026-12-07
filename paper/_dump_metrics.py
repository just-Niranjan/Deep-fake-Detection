import json
from pathlib import Path

order = [
    "clean", "jpeg_70", "jpeg_40", "jpeg_15", "blur_0.5", "blur_1", "blur_2",
    "noise_3", "noise_8", "noise_15", "down_0.75", "down_0.5", "down_0.25",
    "mixed_mild", "mixed_medium", "mixed_severe", "webp_30", "motion_9",
    "shot_30", "color_shift",
]
root = Path(__file__).resolve().parents[1]
data = {}
for name in ("f1_cls", "f2_mac"):
    data[name] = json.loads((root / "runs" / "eval" / name / "metrics.json").read_text(encoding="utf-8"))
print("cond f2_auc f1_auc delta f2_rec f1_rec n ece_f2 ece_f1")
for c in order:
    a = data["f2_mac"]["conditions"][c]
    b = data["f1_cls"]["conditions"][c]
    print(
        f"{c} {a['roc_auc']:.5f} {b['roc_auc']:.5f} {a['roc_auc']-b['roc_auc']:+.5f} "
        f"{a['recall']:.4f} {b['recall']:.4f} {a['n']} {a.get('ece')} {b.get('ece')}"
    )
