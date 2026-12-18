import os
import numpy as np
import torch
from PIL import Image
from transformers import Owlv2Processor, Owlv2ForObjectDetection
from sam2.build_sam import build_sam2_video_predictor
from huggingface_hub import hf_hub_download

class ReferringVOS:
    def __init__(self, device=None):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        name = "google/owlv2-base-patch16-ensemble"
        self.processor = Owlv2Processor.from_pretrained(name)
        self.det = Owlv2ForObjectDetection.from_pretrained(name).to(self.device).eval()
        ckpt = hf_hub_download("facebook/sam2.1-hiera-small", filename="sam2.1_hiera_small.pt")
        self.sam = build_sam2_video_predictor("configs/sam2.1/sam2.1_hiera_s.yaml",
                                              ckpt, device=self.device)

    @torch.inference_mode()
    def detect_box(self, image_pil, text, threshold):
        inputs = self.processor(text=[[text]], images=image_pil,
                                return_tensors="pt").to(self.device)
        out = self.det(**inputs)
        # сырые выходы: logits (1, num_queries, num_texts), pred_boxes (1, num_queries, 4)
        scores = out.logits[0].sigmoid().max(dim=-1).values      # уверенность по каждому боксу
        i = int(scores.argmax())
        if float(scores[i]) < threshold:
            return None
        cx, cy, w, h = out.pred_boxes[0][i].tolist()             # нормированные cx, cy, w, h
        W, H = image_pil.size
        box = np.array([(cx - w / 2) * W, (cy - h / 2) * H,
                        (cx + w / 2) * W, (cy + h / 2) * H], dtype=np.float32)
        box[0::2] = np.clip(box[0::2], 0, W)
        box[1::2] = np.clip(box[1::2], 0, H)
        return box

    @torch.inference_mode()
    def segment(self, frame_dir, text, det_threshold=0.1, max_det_frames=5):
        files = sorted(f for f in os.listdir(frame_dir) if f.endswith(".jpg"))
        state = self.sam.init_state(video_path=frame_dir, offload_video_to_cpu=True)
        H, W = state["video_height"], state["video_width"]
        masks = np.zeros((len(files), H, W), bool)
        start = None
        for idx in range(min(max_det_frames, len(files))):
            img = Image.open(os.path.join(frame_dir, files[idx])).convert("RGB")
            box = self.detect_box(img, text, det_threshold)
            if box is not None:
                start = idx
                self.sam.add_new_points_or_box(state, frame_idx=idx, obj_id=1, box=box)
                break
        if start is None:
            return masks
        for f_idx, _, logits in self.sam.propagate_in_video(state, start_frame_idx=start):
            masks[f_idx] = (logits[0, 0] > 0).cpu().numpy()
        if start > 0:
            for f_idx, _, logits in self.sam.propagate_in_video(state, start_frame_idx=start, reverse=True):
                masks[f_idx] = (logits[0, 0] > 0).cpu().numpy()
        self.sam.reset_state(state)
        return masks