import re
import cv2
import numpy as np

COLOR_HSV = {
    "black":  [((0, 0, 0), (180, 255, 60))],
    "white":  [((0, 0, 180), (180, 40, 255))],
    "red":    [((0, 100, 60), (10, 255, 255)), ((170, 100, 60), (180, 255, 255))],
    "orange": [((10, 100, 60), (25, 255, 255))],
    "yellow": [((25, 100, 60), (35, 255, 255))],
    "green":  [((35, 60, 40), (85, 255, 255))],
    "blue":   [((90, 60, 40), (130, 255, 255))],
    "brown":  [((10, 80, 20), (25, 255, 150))],
    "gray":   [((0, 0, 60), (180, 50, 180))],
}

def clean(mask, k=5):
    ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, ker)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, ker)
    return m > 0

def largest_component(mask):
    n, lab, stats, cents = cv2.connectedComponentsWithStats(mask.astype(np.uint8), 8)
    if n <= 1: return mask
    H, W = mask.shape
    best, best_score = 1, -1
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area < 50: continue
        cx, cy = cents[i]
        d = np.hypot((cx - W / 2) / W, (cy - H / 2) / H)
        score = area * (1 - 0.3 * d)          # площадь + близость к центру
        if score > best_score: best_score, best = score, i
    return lab == best

def grabcut_center(img):
    H, W = img.shape[:2]
    rect = (int(0.25 * W), int(0.2 * H), int(0.5 * W), int(0.6 * H))
    m = np.zeros((H, W), np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img, m, rect, bgd, fgd, 3, cv2.GC_INIT_WITH_RECT)
    return (m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD)

def baseline_segment(frames_bgr, text):
    ranges = []
    for w in re.findall(r"[a-z]+", text.lower()):
        ranges += COLOR_HSV.get(w, [])
    masks, prev_gray, prev_mask, prev_pts = [], None, None, None
    for i, img in enumerate(frames_bgr):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        det  = clean(sum((cv2.inRange(hsv, np.array(lo), np.array(hi)) for lo, hi in ranges),
                         np.zeros(hsv.shape[:2], np.uint8)) > 0) if ranges else None
        if i == 0 or prev_pts is None or len(prev_pts) < 8:
            m = det if det is not None and det.sum() > 100 else grabcut_center(img)
            m = largest_component(clean(m))
        else:
            nxt, st, _ = cv2.calcOpticalFlowPyrLK(
                prev_gray, gray, prev_pts, None, winSize=(21, 21), maxLevel=3,
                criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            ok = st.ravel() == 1
            if ok.sum() >= 6:
                M, _ = cv2.estimateAffinePartial2D(prev_pts[ok], nxt[ok], method=cv2.RANSAC)
                if M is None:
                    dx, dy = np.median(nxt[ok] - prev_pts[ok], axis=0)
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                warped = cv2.warpAffine(prev_mask.astype(np.uint8), M,
                                        (img.shape[1], img.shape[0])) > 0
                if det is not None and det.sum() > 100:
                    comb = warped & det
                    m = largest_component(comb) if comb.sum() > 100 else warped
                else:
                    m = warped
            else:
                m = largest_component(clean(det if det is not None and det.sum() > 100 else prev_mask))
        m = clean(m)
        masks.append(m)
        prev_pts = cv2.goodFeaturesToTrack(gray, 200, 0.01, 5, mask=m.astype(np.uint8) * 255)
        prev_gray, prev_mask = gray, m
    return np.stack(masks)