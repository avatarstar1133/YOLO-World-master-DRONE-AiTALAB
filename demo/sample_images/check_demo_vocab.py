import argparse
import cv2
import torch
import time
import os
import json
import numpy as np
import threading
import queue
import supervision as sv
from mmengine.dataset import Compose
from mmdet.apis import init_detector
from transformers import BlipProcessor, BlipForConditionalGeneration
from PIL import Image
from sklearn.metrics.pairwise import cosine_similarity

# --- CẤU HÌNH HỆ THỐNG ---
KNOWLEDGE_DIR = 'knowledge_base'
CROPS_DIR = os.path.join(KNOWLEDGE_DIR, 'crops')
REGISTRY_PATH = os.path.join(KNOWLEDGE_DIR, 'registry.json')

COCO_CLASSES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]

# --- QUẢN LÝ TRI THỨC (PERSISTENCE) ---
def init_storage():
    if not os.path.exists(CROPS_DIR): os.makedirs(CROPS_DIR)
    if not os.path.exists(REGISTRY_PATH):
        with open(REGISTRY_PATH, 'w', encoding='utf-8') as f:
            json.dump({"learned_objects": []}, f, indent=4)

def load_registry():
    with open(REGISTRY_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_image_feature(image_np):
    """Tạo vector đặc trưng cơ bản để so khớp (Clustering)"""
    resized = cv2.resize(image_np, (64, 64))
    return resized.flatten().reshape(1, -1)

# --- LUỒNG XỬ LÝ "THẦY GIÁO" (BACKGROUND TEACHER) ---
learning_queue = queue.Queue()
update_event = threading.Event()
newly_learned_label = None

def teacher_worker(device):
    global newly_learned_label
    print("--- Đang nạp Teacher Model (BLIP)... ---")
    processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
    teacher_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
    print("--- Teacher đã sẵn sàng! ---")

    while True:
        # Lấy dữ liệu từ hàng chờ
        item = learning_queue.get()
        if item is None: break
        
        crop_img, tid, existing_knowledge = item
        current_feat = get_image_feature(crop_img)
        
        # 1. BƯỚC GÔM CỤM (CLUSTERING) - So sánh với những gì đã học
        matched_label = None
        for obj in existing_knowledge["learned_objects"]:
            feat_stored = np.array(obj['feature']).reshape(1, -1)
            sim = cosine_similarity(current_feat, feat_stored)[0][0]
            if sim > 0.90: # Độ tương đồng > 90%
                matched_label = obj['label']
                break
        
        if matched_label:
            print(f"--- [Clustering] Vật thể #{tid} giống với '{matched_label}' đã học ---")
            newly_learned_label = matched_label
        else:
            # 2. HỌC MỚI (CHƯA CÓ TRONG BỘ NHỚ)
            print(f"--- [Teacher] Đang phân tích vật thể lạ #{tid}... ---")
            raw_img = Image.fromarray(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))
            inputs = processor(raw_img, return_tensors="pt").to(device)
            out = teacher_model.generate(**inputs, max_new_tokens=20)
            name = processor.decode(out[0], skip_special_tokens=True)
            
            # Lưu ảnh và registry
            img_path = os.path.join(CROPS_DIR, f"id_{tid}_{int(time.time())}.jpg")
            cv2.imwrite(img_path, crop_img)
            
            with open(REGISTRY_PATH, 'r+', encoding='utf-8') as f:
                data = json.load(f)
                data["learned_objects"].append({
                    "label": name, "image_path": img_path,
                    "feature": current_feat.tolist()[0],
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
                })
                f.seek(0); json.dump(data, f, indent=4); f.truncate()
            
            newly_learned_label = name
            print(f"--- [Learned] Đã nhớ vật thể mới: '{name}' ---")
            
        update_event.set() # Phát tín hiệu cập nhật cho main thread
        learning_queue.task_done()

# --- CHƯƠNG TRÌNH CHÍNH ---
def main():
    init_storage()
    parser = argparse.ArgumentParser()
    parser.add_argument('config'); parser.add_argument('checkpoint')
    parser.add_argument('video'); parser.add_argument('text')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--score-thr', default=0.25, type=float)
    args = parser.parse_args()

    # Khởi tạo mô hình Detection
    model = init_detector(args.config, args.checkpoint, device=args.device)
    model = model.half()
    model.cfg.test_dataloader.dataset.pipeline[0].type = 'mmdet.LoadImageFromNDArray'
    test_pipeline = Compose(model.cfg.test_dataloader.dataset.pipeline)

    # Nạp tri thức cũ
    registry_data = load_registry()
    learned_labels = list(set([obj['label'] for obj in registry_data['learned_objects']]))
    user_prompts = [t.strip() for t in args.text.split(',')]
    
    def update_vocab():
        v = user_prompts + learned_labels + COCO_CLASSES + ["object"]
        model.reparameterize([[t] for t in v] + [[' ']])
        return v

    all_classes = update_vocab()
    
    # Chạy luồng Teacher
    threading.Thread(target=teacher_worker, args=(args.device,), daemon=True).start()

    tracker = sv.ByteTrack(lost_track_buffer=90)
    box_annotator = sv.BoxAnnotator(); label_annotator = sv.LabelAnnotator()
    
    unknown_memory = {}; being_learned = set()
    cap = cv2.VideoCapture(int(args.video) if args.video.isdigit() else args.video)

    print(f"--- Hệ thống sẵn sàng. Đã nạp {len(learned_labels)} vật thể từ trí nhớ dài hạn ---")

    while True:
        ret, frame = cap.read()
        if not ret: break
        start_time = time.time()
        annotated_frame = frame.copy()

        # Kiểm tra cập nhật từ Teacher Thread
        global newly_learned_label
        if update_event.is_set():
            if newly_learned_label not in learned_labels:
                learned_labels.append(newly_learned_label)
                all_classes = update_vocab()
                registry_data = load_registry() # Tải lại bộ nhớ để clustering chính xác
            update_event.clear()

        # INFERENCE & MANUAL CONVERSION
        data_info = dict(img_id=0, img=frame, texts=[[t] for t in all_classes] + [[' ']])
        data_info = test_pipeline(data_info)
        data_batch = dict(inputs=data_info['inputs'].unsqueeze(0), data_samples=[data_info['data_samples']])
        with torch.no_grad(): output = model.test_step(data_batch)[0]

        pred_instances = output.pred_instances
        mask_thr = pred_instances.scores.cpu().numpy() > args.score_thr
        detections = sv.Detections(
            xyxy=pred_instances.bboxes.cpu().numpy()[mask_thr],
            confidence=pred_instances.scores.cpu().numpy()[mask_thr],
            class_id=pred_instances.labels.cpu().numpy()[mask_thr].astype(int)
        )

        if len(detections) > 0:
            detections = tracker.update_with_detections(detections)
        else:
            detections.tracker_id = np.array([], dtype=int)

        # LOGIC PHÂN LOẠI & HỌC
        display_labels = []; final_mask = []
        for i in range(len(detections)):
            cid = detections.class_id[i]; tid = detections.tracker_id[i]
            conf = detections.confidence[i]; name = all_classes[cid]
            show = False; label = ""

            if name in user_prompts or name in learned_labels:
                label = f"#{tid} {name}"; show = True
            elif name in COCO_CLASSES:
                show = False # Nhận diện ngầm
            elif name == "object":
                if tid not in being_learned:
                    unknown_memory[tid] = unknown_memory.get(tid, 0) + 1
                    if unknown_memory[tid] == 30:
                        x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                        crop = frame[max(0,y1):y2, max(0,x1):x2]
                        if crop.size > 0:
                            learning_queue.put((crop, tid, registry_data))
                            being_learned.add(tid)
                label = f"Analyzing #{tid}..."; show = True
            
            final_mask.append(show); display_labels.append(label)

        # VẼ KẾT QUẢ
        final_mask = np.array(final_mask)
        if len(detections) > 0 and any(final_mask):
            annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections[final_mask])
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections[final_mask], labels=[l for l, m in zip(display_labels, final_mask) if m])

        fps = 1 / (time.time() - start_time)
        cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow('Autonomous Knowledge System [Level 3]', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release(); cv2.destroyAllWindows()

if __name__ == '__main__': main()