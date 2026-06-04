
import os
import argparse
import torch
import torch.nn as nn
import torch.distributed as dist

# from modeling import models
from BiggerGait import BiggerGait__DINOv2
from utils import config_loader, get_ddp_module, init_seeds, params_count, get_msg_mgr
import cv2
import torchvision.transforms as transforms
from ultralytics import YOLO
import numpy as np
import torch.nn.functional as F
import time
import onnxruntime as ort
import numpy as np
import torch
from PIL import Image
import sys
sys.path.append("./")

class GAIT_ONNX(nn.Module):
    def __init__(self):
        super().__init__()        
        providers = ['CUDAExecutionProvider']
        self.sess_block1 = ort.InferenceSession("weights/gait_backbone.onnx", providers=providers)
        self.sess_test1 = ort.InferenceSession("weights/gait_net_test1.onnx", providers=providers)
        self.sess_test2 = ort.InferenceSession("weights/gait_net_test2.onnx", providers=providers)

def cosine_similarity_numpy(v1, v2):
    v1 = np.array(v1).flatten()
    v2 = np.array(v2).flatten()
    dot_product = np.dot(v1, v2)
    norm_v1 = np.linalg.norm(v1)
    norm_v2 = np.linalg.norm(v2)
    if norm_v1 == 0 or norm_v2 == 0:
        return 0.0
    similarity = dot_product / (norm_v1 * norm_v2)
    return float(similarity)

def opengait_cosine_similarity(vec1, vec2):
    if isinstance(vec1, np.ndarray):
        vec1 = torch.from_numpy(vec1)
        vec2 = torch.from_numpy(vec2)
    cos_sim_parts = F.cosine_similarity(vec1, vec2, dim=1)
    final_score = torch.mean(cos_sim_parts).item()      
    return final_score

parser = argparse.ArgumentParser(description='Main program for opengait.')
parser.add_argument('--local_rank', type=int, default=0,
                    help="passed by torch.distributed.launch module")
parser.add_argument('--local-rank', type=int, default=0,
                    help="passed by torch.distributed.launch module, for pytorch >=2.0")
parser.add_argument('--cfgs', type=str,
                    default='config/default.yaml', help="path of config file")
parser.add_argument('--phase', default='train',
                    choices=['train', 'test'], help="choose train or test phase")
parser.add_argument('--log_to_file', action='store_true',
                    help="log to file, default path is: output/<dataset>/<model>/<save_name>/<logs>/<Datetime>.txt")
parser.add_argument('--iter', default=0, help="iter to restore")
opt = parser.parse_args()


def initialization(cfgs, training):
    msg_mgr = get_msg_mgr()
    engine_cfg = cfgs['trainer_cfg'] if training else cfgs['evaluator_cfg']
    output_path = os.path.join('output/', cfgs['data_cfg']['dataset_name'],
                               cfgs['model_cfg']['model'], engine_cfg['save_name'])
    if training:
        msg_mgr.init_manager(output_path, opt.log_to_file, engine_cfg['log_iter'],
                             engine_cfg['restore_hint'] if isinstance(engine_cfg['restore_hint'], (int)) else 0)
    else:
        msg_mgr.init_logger(output_path, opt.log_to_file)

    msg_mgr.log_info(engine_cfg)

    seed = 0 #torch.distributed.get_rank()
    init_seeds(seed)


def get_dino_transform():
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                             std=[0.229, 0.224, 0.225])
    ])

def export_to_torchscript(model, dummy_input, seq_len):
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print("Converting to TorchScript using Trace method...")

    try:
        traced_model = torch.jit.trace(model, (dummy_input, seq_len))
        
        save_path = "weights/gait_model_torchscript.pt"
        traced_model.save(save_path)
        print(f"Convert successfully! Model saved at: {save_path}")
        
    except Exception as e:
        print(f"Error during trace: {e}")

def extract_person_tracks(video_path, yolo_model, image_size, max_frames=64):
    """
    Return: Dictionary {track_id: [tensor_frame_1, tensor_frame_2, ...]}
    """
    cap = cv2.VideoCapture(video_path)
    transform = get_dino_transform()
    track_buffers = {}
    
    print(f"[Function 1] YOLO tracking on video: {video_path}")
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
            
        results = yolo_model.track(frame, persist=True, classes=[0], verbose=False)
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            track_ids = results[0].boxes.id.cpu().numpy().astype(int)
            
            for box, track_id in zip(boxes, track_ids):
                if track_id in track_buffers and len(track_buffers[track_id]) >= max_frames:
                    continue
                    
                x1, y1, x2, y2 = map(int, box)
                h_img, w_img = frame.shape[:2]
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w_img, x2), min(h_img, y2)
                
                crop_img = frame[y1:y2, x1:x2]
                if crop_img.size == 0:
                    continue
                    
                crop_rgb = cv2.cvtColor(crop_img, cv2.COLOR_BGR2RGB)
                crop_resized = cv2.resize(crop_rgb, (image_size, image_size*2))
                # tensor_img = transform(crop_resized) # Tensor nằm trên CPU để tiết kiệm VRAM
                
                if track_id not in track_buffers:
                    track_buffers[track_id] = []
                track_buffers[track_id].append(crop_resized)

    cap.release()
    print(f"[Function 1] Done! Collected {len(track_buffers)} IDs.")
    return track_buffers

def infer_gait_embeddings(track_buffers, gait_model, mode, min_frames=15):
    embeddings_dict = {}
    mode_lower = mode.lower()
    
    for track_id, frames_list in track_buffers.items():
        seq_len = len(frames_list)
        
        if seq_len < min_frames:
            print(f"  -> Skip ID {track_id} (Only {seq_len} frames, minimum threshold: {min_frames}).")
            continue
            
        print(f"  -> Inferring for ID {track_id} ({seq_len} frames)...")
        start_time = time.time()
        
        if mode_lower in ['torch', 'torchscript']:
            # Gom list tensor lại và đẩy lên GPU
            preprocess = transforms.Compose([
                transforms.Resize((448, 224)), 
                transforms.ToTensor(),                   
                transforms.Normalize(                    
                    mean=[0.485, 0.456, 0.406], 
                    std=[0.229, 0.224, 0.225]
                )
            ])
            # sequence_tensor = torch.stack(frames_list).unsqueeze(0).cuda() # Shape: [1, S, C, H, W]
            frames_list_tensor = []
            for frame in frames_list:
                pil_image = Image.fromarray(frame)
                tensor_frame = preprocess(pil_image)
                frames_list_tensor.append(tensor_frame)

            sequence_tensor = torch.stack(frames_list_tensor).unsqueeze(0).cuda()
            
            ipts = [sequence_tensor]
            labs = torch.tensor([track_id]).cuda() 
            ty = ["unknown"] 
            vi = ["unknown"] 
            seqL = [torch.tensor([seq_len]).cuda()]
            inputs = (ipts, labs, ty, vi, seqL)
            
            gait_model.eval()
            with torch.no_grad():
                if mode_lower == "torch":
                    tik = time.time()
                    for _ in range(200):
                        outputs = gait_model(inputs)
                    tok = time.time()
                    print(f"[Function 1] Inference time for ID {track_id}: {tok - tik} (total) : {(tok - tik)/200} (avg) {mode_lower}")
                    if isinstance(outputs, dict) and 'embeddings' in outputs:
                        emb = outputs['embeddings']
                    elif isinstance(outputs, tuple):
                        emb = outputs[0]
                    else:
                        emb = outputs
                else:
                    tik = time.time()
                    for _ in range(200):
                        emb = gait_model(sequence_tensor, seqL)
                    tok = time.time()
                    print(f"[Function 1] Inference time for ID {track_id}: {tok - tik} (total) : {(tok - tik)/200} (avg) {mode_lower}")
                    emb = emb.cpu().numpy()
                embeddings_dict[track_id] = emb

        elif mode_lower == 'onnx':
            frames_list = np.stack(frames_list) # Shape: [S, C, H, W]
            frames_list = frames_list[np.newaxis, ...].transpose(0, 1, 4, 2, 3) # Chuyển thành [1, C, S, H, W] để dễ xử lý hơn
            n, total_s, c, h, w = frames_list.shape

            # Logic bẻ nhỏ chuỗi video dài (Chunking) để tránh tràn bộ nhớ
            num_chunks = (total_s // 96) + 1
            rgb_chunks = np.array_split(frames_list, num_chunks, axis=1)
            dino_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3, 1, 1)
            dino_std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3, 1, 1)

            tik = time.time()
            for _ in range(200):
                all_outs = []
                # tik = time.time()
                for rgb_img in rgb_chunks:
                    n_c, s_c, c_c, h_c, w_c = rgb_img.shape

                    rgb_float = rgb_img.astype(np.float32)
                    if rgb_float.max() > 1.0:
                        rgb_float = rgb_float / 255.0
                    # tik = time.time()
                    rgb_normalized = (rgb_float - dino_mean) / dino_std
                    masked_fpn = sess_block1.run(
                        ["masked_fpn_features"], 
                        {"rgb_frames": rgb_normalized}
                    )[0]
                    # tok = time.time()
                    # print("backbone time:", tok - tik)

                    # tik = time.time()
                    out_test1 = sess_test1.run(
                        ["outs_test1"], 
                        {"masked_fpn_features": masked_fpn}
                    )[0]
                    # tok = time.time()
                    # print("test1 time:", tok - tik)
                    # gait_net_test1.cuda()
                    # out_test1 = gait_net_test1(masked_fpn) #.detach().cpu().numpy()
                    all_outs.append(out_test1)

                concat_outs = np.concatenate(all_outs, axis=2)
                # concat_outs = torch.cat(all_outs, dim=2)


                # tik = time.time()
                final_embeds, _ = sess_test2.run(
                    ["final_embeds", "final_logits"],
                    {"concat_outs": concat_outs}
                )
                # tok = time.time()
                # print("test2 time:", tok - tik)

                embeddings_dict[track_id] = final_embeds

            tok = time.time()
            print(f"[Function 1] Inference time for ID {track_id}: {(tok - tik)} (total) : {(tok - tik)/200} (avg) {mode_lower}")
        
        elif mode_lower == "trt":
            frames_list = np.stack(frames_list) # Shape: [S, C, H, W]
            frames_list = frames_list[np.newaxis, ...].transpose(0, 1, 4, 2, 3) #[1, C, S, H, W]
            n, total_s, c, h, w = frames_list.shape
            num_chunks = (total_s // 96) + 1
            rgb_chunks = np.array_split(frames_list, num_chunks, axis=1)
            dino_mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 3, 1, 1)
            dino_std  = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 3, 1, 1)
            all_outs = []
            tik = time.time()
            for rgb_img in rgb_chunks:
                embeddings_dict[track_id] = gait_trt_model.get_embedding(rgb_img)
            
        else:
            raise ValueError(f"Mode [{mode}] not supported. Please choose 'torch' or 'onnx'.")
        
        end_time = time.time()
        print(f"  -> Inference time for ID {track_id}: {end_time - start_time:.4f} seconds")
        
    print(f"[Function 1] Done! Extracted for {len(embeddings_dict)} valid IDs.")
    return embeddings_dict

def infer_model(cfgs, training, video_path, yolo_model):
    msg_mgr = get_msg_mgr()
    model_cfg = cfgs['model_cfg']
    model = BiggerGait__DINOv2(cfgs, training)
    if training and cfgs['trainer_cfg']['sync_BN']:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    if cfgs['trainer_cfg']['fix_BN']:
        model.fix_BN()
    msg_mgr.log_info("Model Initialization Finished!")

    tracked_data = extract_person_tracks(
        video_path=video_path,
        yolo_model=yolo_model,
        image_size=224,
        max_frames=20
    )
    embedding_onnx = {}

    final_embeddings = infer_gait_embeddings(
        track_buffers=tracked_data,
        gait_model=model,
        mode="torch",
        min_frames=15
    )

    embedding_onnx = infer_gait_embeddings(
        track_buffers=tracked_data,
        gait_model=gait_onnx_model,
        mode="onnx",
        min_frames=15
    )

    # embedding_onnx = infer_gait_embeddings(
    #     track_buffers=tracked_data,
    #     gait_model=model_script,
    #     mode="torchscript",
    #     min_frames=15
    # )

    # final_embeddings = infer_gait_embeddings(
    #     track_buffers=tracked_data,
    #     gait_model=gait_trt_model,
    #     mode="trt",
    #     min_frames=15
    # )

    return final_embeddings, embedding_onnx

def compare_tensors(name, torch_tensor, numpy_array):
    max_diff = np.max(np.abs(torch_tensor.numpy() - numpy_array))
    mse = np.mean((torch_tensor.numpy() - numpy_array) ** 2)
    status = "GOOD" if max_diff < 1e-4 else "WARNING"
    print(f"[{status}] {name:<20}: {max_diff:.10f}")
    print(f"  - Mean Squared Error: {mse:.10f}")

class GaitEmbeddingTRT():
    def __init__(self, 
                input_shape = (64, 3, 448, 224),
                max_batch_size = 1,
                backbone_trt_model_path = 'weights/gait_backbone.onnx.engine',
                test1_trt_model_path = 'weights/gait_net_test1.onnx.engine',
                test2_trt_model_path = 'weights/gait_net_test2.onnx.engine',
                engine = 'TRT'):

        self.input_shape = input_shape
        self.max_batch_size = max_batch_size
        self.engine = engine

        if self.engine == 'TRT':
            from backend.trt_backend import TrtModel 
            self.backbone_engine = TrtModel(backbone_trt_model_path, max_batch_size)
            self.test1_engine = TrtModel(test1_trt_model_path, max_batch_size)
            self.test2_engine = TrtModel(test2_trt_model_path, max_batch_size)   
        else:
            raise NotImplementedError("Current support only TRITON gRPC engine")

    def get_embedding(self, batch_data, feat_dim = (256, 384), return_norm = False):
        n_img       = len(batch_data)
        if n_img == 0:
            if return_norm:
                return [], []
            else:
                return []
        n_batch = n_img//self.max_batch_size if n_img % self.max_batch_size == 0 else  n_img//self.max_batch_size + 1
        feats_batch = np.zeros((n_img, feat_dim[0], feat_dim[1]), dtype = np.float32)

        # Preprocess
        # aligned             = np.transpose(np.array(batch_data).astype("float32"), (0, 3, 1, 2))
        aligned = np.array(batch_data).astype("float32")
        # aligned             = ((aligned / 255.0) - 0.5)/0.5

        for i in range(n_batch):
            lower = i*self.max_batch_size
            higher = min((i+1)*self.max_batch_size, n_img)
            if self.engine in ['TRITON']:
                feats_batch[lower:higher] = self.model.run([aligned[lower:higher]])[0]   
            elif self.engine == 'TRT':
                feats_batch[lower:higher] = self.backbone_engine.run(aligned[lower:higher])[0]
            else:
                ort_inputs = {self.model.get_inputs()[0].name: aligned[lower:higher]}
                feats_batch[lower:higher] = np.squeeze(self.model.run(None, ort_inputs)[0])    # First output
        # Normalize
        return feats_batch[: n_img]


if __name__ == '__main__':
    cfgs = config_loader(opt.cfgs)
    if opt.iter != 0:
        cfgs['evaluator_cfg']['restore_hint'] = int(opt.iter)
        cfgs['trainer_cfg']['restore_hint'] = int(opt.iter)

    training = (opt.phase == 'train')
    yolo_model = YOLO("yolo12n.pt")

    gait_onnx_model = GAIT_ONNX()
    sess_block1 = gait_onnx_model.sess_block1
    sess_test1  = gait_onnx_model.sess_test1
    sess_test2  = gait_onnx_model.sess_test2

    print("[INFO] Init Gait ONNX model finished!")
    # device = torch.device('cuda')
    # model_script = torch.jit.load("weights/gait_model_torchscript.pt", map_location=device)
    # model_script.eval()
    # seq_len = 20
    # test_1 = torch.randn(1, seq_len, 3, 448, 224).cuda()
    # for _ in range(2):
    #     out_1 = model_script(test_1, [torch.tensor([seq_len]).cuda()])
    initialization(cfgs, training)
    
    # gait_trt_model = GaitEmbeddingTRT()
    
    emb1, emb2 = infer_model(cfgs, training, "19_1_SG.mp4", yolo_model)

    for track_id, emb in emb1.items():
        print(f' - ID {track_id} | Vector Shape: {emb["inference_feat"]["embeddings"].shape}')
        # print(emb["inference_feat"]["embeddings"])
        # print(emb)
        
        for track_id_2, emb_2 in emb2.items():
            print("*"*50)
            # print(emb_2)
            print(f' - ID {track_id_2} | Vector Shape: {emb_2.shape}')
            print("NumPy Cosine:", opengait_cosine_similarity(emb["inference_feat"]["embeddings"].cpu().numpy(), 
                                                            emb_2))
            print("Custom Cosine:", cosine_similarity_numpy(emb["inference_feat"]["embeddings"].cpu().numpy().flatten(), 
                                                            emb_2.flatten()))
            compare_tensors("embeddings", emb["inference_feat"]["embeddings"].cpu(), emb_2)

