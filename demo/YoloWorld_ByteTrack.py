import argparse
import cv2
import torch
import time
import numpy as np
import supervision as sv
from mmengine.dataset import Compose
from mmdet.apis import init_detector

def parse_args():
    parser = argparse.ArgumentParser(description='YOLO-World + ByteTrack Baseline')
    parser.add_argument('config', help='Config file')
    parser.add_argument('checkpoint', help='Checkpoint file')
    parser.add_argument('video', help='Video source (0 for webcam)')
    parser.add_argument('text', help='Text prompts separated by comma')
    parser.add_argument('--device', default='cuda:0', help='Device used for inference')
    parser.add_argument('--score-thr', default=0.25, type=float, help='Bbox score threshold')
    return parser.parse_args()

def main():
    args = parse_args()

    # 1. Khởi tạo Mô hình YOLO-World
    print("--- Đang nạp mô hình YOLO-World Baseline ---")
    model = init_detector(args.config, args.checkpoint, device=args.device)
    model.cfg.test_dataloader.dataset.pipeline[0].type = 'mmdet.LoadImageFromNDArray'
    test_pipeline = Compose(model.cfg.test_dataloader.dataset.pipeline)

    # 2. Xử lý Text Prompt
    user_prompts = [t.strip() for t in args.text.split(',')]
    texts = [[t] for t in user_prompts] + [[' ']]

    # 3. Khởi tạo Tracker và Công cụ vẽ
    tracker = sv.ByteTrack(lost_track_buffer=30)
    box_annotator = sv.BoxAnnotator()
    label_annotator = sv.LabelAnnotator()

    cap = cv2.VideoCapture(int(args.video) if args.video.isdigit() else args.video)
    print(f"--- Sẵn sàng! Đang tìm kiếm: {user_prompts} ---")

    while True:
        ret, frame = cap.read()
        if not ret: break
        start_time = time.time()

        # Tiền xử lý dữ liệu cho YOLO
        data_info = dict(img_id=0, img=frame, texts=texts)
        data_info = test_pipeline(data_info)
        data_batch = dict(inputs=data_info['inputs'].unsqueeze(0), data_samples=[data_info['data_samples']])
        
        # Chạy Suy luận (Inference)
        with torch.no_grad(): 
            output = model.test_step(data_batch)[0]

        pred_instances = output.pred_instances
        scores = pred_instances.scores.cpu().numpy()
        
        # Lọc ngưỡng Threshold
        mask_thr = scores > args.score_thr
        bboxes = pred_instances.bboxes.cpu().numpy()[mask_thr]
        confidences = scores[mask_thr]
        class_ids = pred_instances.labels.cpu().numpy()[mask_thr].astype(int)

        # Định dạng dữ liệu cho ByteTrack
        detections = sv.Detections(
            xyxy=bboxes,
            confidence=confidences,
            class_id=class_ids
        )

        # Cập nhật ByteTrack
        if len(detections) > 0:
            detections = tracker.update_with_detections(detections)

        # Vẽ kết quả lên hình
        labels = []
        for i in range(len(detections)):
            cid = detections.class_id[i]
            conf = detections.confidence[i]
            tid = detections.tracker_id[i] if detections.tracker_id is not None else -1
            name = user_prompts[cid] if cid < len(user_prompts) else "object"
            labels.append(f"#{tid} {name} {conf:.2f}")

        annotated_frame = frame.copy()
        if len(detections) > 0:
            annotated_frame = box_annotator.annotate(scene=annotated_frame, detections=detections)
            annotated_frame = label_annotator.annotate(scene=annotated_frame, detections=detections, labels=labels)

        # Hiển thị FPS
        fps = 1 / (time.time() - start_time)
        cv2.putText(annotated_frame, f"FPS: {fps:.1f} | BASELINE", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        
        cv2.imshow('YOLO-World Baseline', annotated_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == '__main__':
    main()