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

# --- CẤU HÌNH HỆ THỐNG TRI THỨC ---
KNOWLEDGE_DIR = 'knowledge_base'
CROPS_DIR = os.path.join(KNOWLEDGE_DIR, 'crops')
REGISTRY_PATH = os.path.join(KNOWLEDGE_DIR, 'registry.json')

COCO_CLASSES = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]

def init_storage():
    if not os.path.exists(CROPS_DIR): os.makedirs(CROPS_DIR)
    if not os.path.exists(REGISTRY_PATH) or os.path.getsize(REGISTRY_PATH) == 0:
        with open(REGISTRY_PATH, 'w', encoding='utf-8') as f:
            json.dump({"learned_objects": []}, f, indent=4)

def load_registry():
    init_storage()
    try:
        with open(REGISTRY_PATH, 'r', encoding='utf-8') as f: return json.load(f)
    except (json.JSONDecodeError, FileNotFoundError):
        return {"learned_objects": []}

def get_image_feature(image_np):
    if image_np is None or image_np.size == 0: return np.zeros((1, 64 * 64 * 3))
    return cv2.resize(image_np, (64, 64)).flatten().reshape(1, -1)

# --- LUỒNG XỬ LÝ BACKGROUND TEACHER (CHỈ CHẠY KHI ĐƯỢC CLICK CHUỘT) ---
learning_queue = queue.Queue()
result_queue = queue.Queue() 

def teacher_worker(device):
    print("--- Đang nạp Teacher Model (BLIP)... ---")
    try:
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        teacher_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base").to(device)
        print("--- Teacher đã sẵn sàng! ---")
    except Exception as e:
        print(f"--- Lỗi nạp Teacher: {e} ---"); return

    while True:
        item = learning_queue.get()
        if item is None: break
        
        crop_img = item['crop']
        tid = item['id']
        existing_knowledge = item['registry']
        
        current_feat = get_image_feature(crop_img)
        matched_label = None
        
        if "learned_objects" in existing_knowledge:
            for obj in existing_knowledge["learned_objects"]:
                if 'feature' in obj and obj['feature']:
                    sim = cosine_similarity(current_feat, np.array(obj['feature']).reshape(1, -1))[0][0]
                    if sim > 0.92:
                        matched_label = obj['label']; break
        
        if matched_label:
            result_queue.put({'id': tid, 'name': matched_label})
        else:
            print(f"--- [Teacher] Đang phân tích mục tiêu được CHỈ ĐIỂM #{tid}... ---")
            try:
                raw_img = Image.fromarray(cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB))
                prefix = "a photo of a "
                inputs = processor(raw_img, text=prefix, return_tensors="pt").to(device)
                out = teacher_model.generate(**inputs, max_new_tokens=10)
                
                raw_name = processor.decode(out[0], skip_special_tokens=True)
                name = raw_name.replace("a photo of a", "").strip()
                if not name: name = "target_part"
                
                img_path = os.path.join(CROPS_DIR, f"id_{tid}_{int(time.time())}.jpg")
                cv2.imwrite(img_path, crop_img)
                
                with open(REGISTRY_PATH, 'r+', encoding='utf-8') as f:
                    data = json.load(f)
                    data["learned_objects"].append({"label": name, "image_path": img_path, "feature": current_feat.tolist()[0]})
                    f.seek(0); json.dump(data, f, indent=4); f.truncate()
                
                print(f"--- [Learned] Đã học thành công: '{name}' ---")
                result_queue.put({'id': tid, 'name': name})
            except Exception: pass
            
        learning_queue.task_done()

# Biến toàn cục hứng tọa độ Click Chuột
mouse_click_pos = None
def mouse_callback(event, x, y, flags, param):
    global mouse_click_pos
    if event == cv2.EVENT_LBUTTONDOWN:
        mouse_click_pos = (x, y)

def parse_args():
    parser = argparse.ArgumentParser(description='Super Fast Point & Shoot System')
    parser.add_argument('config'); parser.add_argument('checkpoint'); parser.add_argument('video'); parser.add_argument('text')
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--score-thr', default=0.05, type=float) 
    return parser.parse_args()

def main():
    global mouse_click_pos
    init_storage()
    args = parse_args()

    model = init_detector(args.config, args.checkpoint, device=args.device)
    model.cfg.test_dataloader.dataset.pipeline[0].type = 'mmdet.LoadImageFromNDArray'
    test_pipeline = Compose(model.cfg.test_dataloader.dataset.pipeline)

    registry_data = load_registry()
    learned_labels = list(set([obj['label'] for obj in registry_data.get('learned_objects', [])]))
    user_prompts = [t.strip() for t in args.text.split(',')]
    
    all_classes = user_prompts + learned_labels + COCO_CLASSES + ["unknown", "forced_learning"]
    unknown_id = len(all_classes) - 2
    forced_id = len(all_classes) - 1
    
    threading.Thread(target=teacher_worker, args=(args.device,), daemon=True).start()

    tracker = sv.ByteTrack(lost_track_buffer=90)
    forced_injectors = {} 
    
    cap = cv2.VideoCapture(int(args.video) if args.video.isdigit() else args.video)
    cv2.namedWindow('Autonomous Knowledge System')
    cv2.setMouseCallback('Autonomous Knowledge System', mouse_callback)

    print("--- Sẵn sàng! Hệ thống ĐÃ GIẢI PHÓNG GPU - Tốc độ cực mượt ---")

    while True:
        ret, frame = cap.read()
        if not ret: break
        start_time = time.time()
        annotated_frame = frame.copy()
        h_img, w_img, _ = frame.shape

        # Cập nhật từ vựng nếu Teacher học xong
        vocab_updated = False
        while not result_queue.empty():
            res = result_queue.get_nowait()
            new_name = res['name']
            tid_res = res['id']
            if tid_res in forced_injectors:
                forced_injectors[tid_res]['name'] = new_name
            if new_name not in learned_labels:
                learned_labels.append(new_name)
                vocab_updated = True
            result_queue.task_done()
            
        if vocab_updated:
            all_classes = user_prompts + learned_labels + COCO_CLASSES + ["unknown", "forced_learning"]
            unknown_id = len(all_classes) - 2
            forced_id = len(all_classes) - 1
            registry_data = load_registry()

        # === LUỒNG YOLO ĐỊNH VỊ CHUNG ===
        current_texts = [[t] for t in all_classes] + [[' ']]
        data_info = test_pipeline(dict(img_id=0, img=frame, texts=current_texts))
        
        with torch.no_grad(): 
            output = model.test_step(dict(inputs=data_info['inputs'].unsqueeze(0), data_samples=[data_info['data_samples']]))[0]

        pred_instances = output.pred_instances
        scores = pred_instances.scores.cpu().numpy()
        mask_thr = scores > args.score_thr
        
        bboxes = pred_instances.bboxes.cpu().numpy()[mask_thr]
        confidences = scores[mask_thr]
        class_ids = pred_instances.labels.cpu().numpy()[mask_thr].astype(int)

        # Đóng mác đồ lạ (unknown)
        for i in range(len(class_ids)):
            cid = class_ids[i]
            conf = confidences[i]
            raw_name = all_classes[cid] if cid < len(all_classes) else "unknown"
            if conf < 0.25 and raw_name not in user_prompts and raw_name not in learned_labels:
                class_ids[i] = unknown_id

        # === KIỂM TRA CLICK CHUỘT (CHỈ HỌC KHI CÓ LỆNH) ===
        if mouse_click_pos is not None:
            mx, my = mouse_click_pos
            best_idx = -1
            min_area = float('inf')
            
            # Tìm Box nhỏ nhất mà user click trúng
            for i, box in enumerate(bboxes):
                x1, y1, x2, y2 = box
                if x1 <= mx <= x2 and y1 <= my <= y2:
                    area = (x2-x1)*(y2-y1)
                    if area < min_area:
                        min_area = area
                        best_idx = i
            
            if best_idx != -1:
                x1, y1, x2, y2 = map(int, bboxes[best_idx])
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_img, x2), min(h_img, y2)
                crop = frame[y1:y2, x1:x2]
                
                if crop.size > 0:
                    tid = int(time.time())
                    # CHỈ KHI NÀY MỚI GỬI ẢNH CHO BLIP HỌC!
                    learning_queue.put({'crop': crop, 'id': tid, 'registry': registry_data})
                    try:
                        csrt = cv2.TrackerCSRT_create()
                        csrt.init(frame, (x1, y1, x2-x1, y2-y1))
                        forced_injectors[tid] = {'tracker': csrt, 'name': 'forced_learning'}
                        cv2.rectangle(annotated_frame, (0,0), (w_img, h_img), (255, 0, 255), 10)
                    except Exception as e: print(e)
            mouse_click_pos = None

        # === TIÊM BOX MỤC TIÊU CƯỠNG CHẾ VÀO LUỒNG ===
        injectors_to_delete = []
        for fid, f_data in forced_injectors.items():
            ok, box = f_data['tracker'].update(frame)
            if ok:
                x, y, w, h = [int(v) for v in box]
                inj_bbox = [x, y, x + w, y + h]
                name = f_data['name']
                cid = all_classes.index(name) if name in all_classes else forced_id
                
                if len(bboxes) == 0:
                    bboxes = np.array([inj_bbox]); confidences = np.array([1.0]); class_ids = np.array([cid])
                else:
                    bboxes = np.vstack((bboxes, [inj_bbox]))
                    confidences = np.append(confidences, 1.0) 
                    class_ids = np.append(class_ids, cid)
            else:
                injectors_to_delete.append(fid)
                
        for fid in injectors_to_delete: del forced_injectors[fid]

        # === BYTETRACK 
        detections = sv.Detections(xyxy=bboxes, confidence=confidences, class_id=class_ids)

        if len(detections) > 0:
            detections = tracker.update_with_detections(detections)
            
        if len(detections) > 0:
            areas = detections.area
            sort_idx = np.argsort(areas)[::-1] 
            detections = detections[sort_idx]
            
        if len(detections) == 0 or not hasattr(detections, 'tracker_id') or detections.tracker_id is None:
            tracker_ids = np.array([], dtype=int)
        else:
            tracker_ids = detections.tracker_id

        # === VẼ MÀN HÌNH ===
        display_labels = []
        final_mask = []
        
        for i in range(len(detections)):
            cid = detections.class_id[i]
            conf = detections.confidence[i]
            name = all_classes[cid] if cid < len(all_classes) else "unknown"
            tid = tracker_ids[i] if i < len(tracker_ids) else -1
            
            show = False
            label = ""

            # Nhánh 1: Mục tiêu được chỉ điểm bằng chuột
            if name == "forced_learning":
                label = f"#{tid} LEARNING TARGET..."
                color = (255, 0, 255) 
                show = True
            # Nhánh 2: Đồ vật User tìm hoặc đã học xong
            elif name in user_prompts or name in learned_labels:
                label = f"#{tid} {name} {conf:.2f}"
                color = (0, 255, 0)
                show = True
            # Nhánh 3: Đồ lạ rác (Chỉ hiển thị mờ, KHÔNG TỰ HỌC NỮA)
            elif name == "unknown":
                label = f"(unknown)"
                color = (0, 0, 255)
                show = True
            else:
                show = False
            
            final_mask.append(show)
            display_labels.append(label)
            
            if show:
                x1, y1, x2, y2 = detections.xyxy[i].astype(int)
                # Chỉ vẽ khung mỏng cho rác để màn hình gọn gàng
                thickness = 1 if name == "unknown" else 2
                cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, thickness)
                if name != "unknown": # Bỏ luôn text của rác cho đỡ rối mắt
                    cv2.putText(annotated_frame, label, (x1, max(0, y1 - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        fps = 1 / (time.time() - start_time)
        cv2.putText(annotated_frame, f"FPS: {fps:.1f} | FAST POINT & SHOOT", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
        cv2.imshow('Autonomous Knowledge System', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()