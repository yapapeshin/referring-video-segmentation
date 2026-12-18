import os, sys, json
import cv2
import numpy as np
import pandas as pd
from utils import set_seed, load_frames, load_gt, IMG_DIR
from metrics import sequence_scores
from baseline import baseline_segment
from model import ReferringVOS

def save_overlay(video, obj_id, frames, pred, gt, out_dir="out"):
    os.makedirs(out_dir, exist_ok=True)
    for t in [0, len(frames) // 2, len(frames) - 1]:
        img = frames[t].copy()
        for m, color in [(gt[t], (0, 255, 0)), (pred[t], (0, 0, 255))]:  # GT зелёный, pred красный
            cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(img, cnts, -1, color, 2)
        cv2.putText(img, f"{video} t={t}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imwrite(f"{out_dir}/{video}_obj{obj_id}_t{t}.jpg", img)

def main():
    set_seed()
    expr = json.load(open("expressions.json"))
    only_video = sys.argv[1] if len(sys.argv) > 1 else None
    model = ReferringVOS()
    rows = []
    for video, items in expr.items():
        if only_video and video != only_video: continue
        paths = load_frames(video)
        frames = [cv2.imread(p) for p in paths]
        for it in items:
            gt = load_gt(video, it["obj_id"])
            if gt.sum() == 0:
                print(f"[skip] {video}: obj {it['obj_id']} отсутствует в GT"); continue
            jb, fb = sequence_scores(baseline_segment(frames, it["text"]), gt)
            pm = model.segment(os.path.join(IMG_DIR, video), it["text"])
            jm, fm = sequence_scores(pm, gt)
            rows.append(dict(video=video, obj=it["obj_id"], text=it["text"],
                             J_base=jb, F_base=fb, JF_base=(jb + fb) / 2,
                             J_model=jm, F_model=fm, JF_model=(jm + fm) / 2))
            save_overlay(video, it["obj_id"], frames, pm, gt)
            print(f"{video}: baseline J&F={(jb+fb)/2:.3f} | model J&F={(jm+fm)/2:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv("results.csv", index=False)
    print("\n", df.round(3).to_string(index=False))
    print("\nMEAN:\n", df[["J_base","F_base","JF_base","J_model","F_model","JF_model"]].mean().round(3))

if __name__ == "__main__":
    main()