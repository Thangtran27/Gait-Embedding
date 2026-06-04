from asyncio import base_subprocess
import torch
import torch.nn as nn
import torch.nn.functional as F
from functools import partial
from einops import rearrange
from models.base_pipeline import Baseline_Share
from transformers import Dinov2Config, Dinov2Model
import yaml
import os

class ResizeToHW(torch.nn.Module):
    def __init__(self, target_size):
        super().__init__()
        self.target_size = target_size

    def forward(self, x):
        out = F.interpolate(x, size=self.target_size, mode='bilinear', align_corners=False)
        B = out.shape[0] 
        C = x.shape[1] 
        H, W = self.target_size
        out = out.view(B, C, H, W)
        return out

class infoDistillation(nn.Module):
    def __init__(self, source_dim=384, target_dim=2, p=0.1):
        super(infoDistillation, self).__init__()
        self.dropout = nn.Dropout(p=p)
        self.bn_s = nn.BatchNorm1d(source_dim, affine=False)
        self.down_sampling = nn.Linear(source_dim, target_dim)

    def forward(self, x):
        d_x = self.dropout(x)
        mean = self.bn_s.running_mean
        var = self.bn_s.running_var
        eps = self.bn_s.eps
        d_x = (d_x - mean) / torch.sqrt(var + eps)
        d_x = self.down_sampling(d_x)
        d_x = F.softmax(d_x, dim=1)
        return d_x

class GaitBlock1_ONNX(nn.Module):
    def __init__(self, Backbone, Mask_Branch, model_cfg):
        super().__init__()
        self.Backbone = Backbone
        self.Mask_Branch = Mask_Branch

        # set input size
        self.image_size = model_cfg["image_size"]
        self.sils_size = model_cfg["sils_size"]

        # set feature dim
        self.f4_dim = model_cfg['source_dim']
        self.num_unknown = model_cfg["num_unknown"]

        # set layer / group / gait_head number
        self.total_layer_num = model_cfg["total_layer_num"] # total layer number is 12
        self.group_layer_num = model_cfg["group_layer_num"] # each group have 2 layers
        self.head_num = model_cfg["head_num"] # 2 gait heads
        assert self.total_layer_num % self.group_layer_num == 0
        assert (self.total_layer_num // self.group_layer_num) % self.head_num == 0
        self.num_FPN = self.total_layer_num // self.group_layer_num

        self.init_human_space_conv(model_cfg, "output/CCPG/BiggerGait__DINOv2/BiggerGait__Dinov2/checkpoints/BiggerGait__Dinov2-30000.pt")

    def init_human_space_conv(self, model_cfg, weight_path="BiggerGait__Dinov2-30000.pt"):
        self.HumanSpace_Conv = nn.ModuleList([ 
                nn.Sequential(
                    nn.BatchNorm2d(self.f4_dim*self.group_layer_num, affine=False),
                    nn.Conv2d(self.f4_dim*self.group_layer_num, self.f4_dim//2, kernel_size=1),
                    nn.BatchNorm2d(self.f4_dim//2, affine=False),
                    nn.GELU(),
                    nn.Conv2d(self.f4_dim//2, self.num_unknown, kernel_size=1),
                    ResizeToHW((self.sils_size*2, self.sils_size)),
                    nn.BatchNorm2d(self.num_unknown, affine=False),
                    nn.Sigmoid()
                ) for _ in range(self.num_FPN)
            ])

        Gait_Net = Baseline_Share(model_cfg)

        checkpoint = torch.load(weight_path, map_location=torch.device("cpu"))
        model_state_dict = checkpoint['model']

        Gait_Net.load_state_dict(model_state_dict, strict=False)

        filtered_state_dict = {}
        for key, value in model_state_dict.items():
            clean_key = key.replace("module.", "", 1) 
            
            if clean_key.startswith("HumanSpace_Conv."):
                exact_key = clean_key.replace("HumanSpace_Conv.", "", 1)
                filtered_state_dict[exact_key] = value

        missing_keys, unexpected_keys = self.HumanSpace_Conv.load_state_dict(filtered_state_dict, strict=False)
        print("missing_keys", missing_keys)
        print("unexpected_keys", unexpected_keys)
        self.HumanSpace_Conv.eval()
        # self.HumanSpace_Conv = self.HumanSpace_Conv.to("cuda")

    def preprocess(self, sils, image_size, mode='bilinear'):
        # shape: [nxs,c,h,w] / [nxs,c,224,112]
        return F.interpolate(sils, (image_size*2, image_size), mode=mode, align_corners=False)

    def forward(self, rgb_img):
        n_origin,s_origin,c_origin,h_origin,w_origin = rgb_img.size()
        rgb_img = rgb_img.view(n_origin*s_origin,c_origin,h_origin,w_origin)
        B, C, H, W = rgb_img.size()
        outs_pre = self.preprocess(rgb_img, self.image_size)
        outs = self.Backbone(outs_pre, output_hidden_states=True).hidden_states[1:] 
        last_out = outs[-1] # Shape: [B, 513, 384]
        
        mask_hidden = F.layer_norm(last_out, normalized_shape=[self.f4_dim], eps=1e-6)[:, 1:].contiguous()
        
        mean = self.Mask_Branch.bn_s.running_mean.view(1, 1, self.f4_dim)
        var = self.Mask_Branch.bn_s.running_var.view(1, 1, self.f4_dim)
        eps = self.Mask_Branch.bn_s.eps
        mask_hidden = (mask_hidden - mean) / torch.sqrt(var + eps)
        # print(mask_hidden.shape) #[64, 512, 384]
        B, L, C = mask_hidden.shape
        assert C == self.f4_dim, f"Shape mismatch: {mask_hidden.shape} vs {self.f4_dim}"
        mask_hidden = mask_hidden.view(B * L, self.f4_dim)
        mask_hidden = self.Mask_Branch.down_sampling(mask_hidden)
        mask_probs = F.softmax(mask_hidden, dim=1)  # check
        foreground_probs = mask_probs[:, 1]
        human_mask_bin = (foreground_probs > 0.5).float()
        mask_probs = human_mask_bin.view(B, self.image_size//7, self.image_size//14, 1)
        mask_probs = mask_probs.permute(0, 3, 1, 2).contiguous()
        mask_probs = self.preprocess(mask_probs, self.sils_size)
        concat_outs = torch.cat(outs, dim=-1)
        
        norm_dim = self.f4_dim * len(outs)
        intermediates = F.layer_norm(concat_outs, normalized_shape=[norm_dim], eps=1e-6)[:, 1:]
        
        intermediates = intermediates.view(B, self.image_size//7, self.image_size//14, norm_dim)
        intermediates = intermediates.permute(0, 3, 1, 2).contiguous()
        inter_list = list(torch.chunk(intermediates, self.total_layer_num, dim=1))

        fpn_inputs = []
        expected_channels = self.f4_dim * self.group_layer_num  
        
        for i in range(0, self.total_layer_num, self.group_layer_num):
            group_tensor = torch.cat(inter_list[i:i+self.group_layer_num], dim=1).contiguous()
            H_curr = group_tensor.shape[2]
            W_curr = group_tensor.shape[3]
            
            group_tensor = group_tensor.view(B, expected_channels, H_curr, W_curr)
            
            fpn_inputs.append(group_tensor)
        
        fpn_outputs = []
        # print(fpn_inputs[0].shape) #[64, 384, 32, 16]
        # print(fpn_inputs[-1])
        for i in range(self.num_FPN):
            out = self.HumanSpace_Conv[i](fpn_inputs[i])
            fpn_outputs.append(out)
            
        final_intermediates = torch.cat(fpn_outputs, dim=1) # Shape: [B, 192, 64, 32]
        
        final_intermediates = final_intermediates * (mask_probs > 0.5)
        B_final, C_final, H_final, W_final = final_intermediates.shape
        final_intermediates = rearrange(final_intermediates.view(B, -1, self.sils_size*2, self.sils_size), 'B c h w -> B c h w').contiguous()
        mask_bin = (mask_probs > 0.5).type_as(final_intermediates)
        final_intermediates = final_intermediates * mask_bin
        
        final_intermediates = final_intermediates.view(n_origin,s_origin,C_final,H_final,W_final)
        final_intermediates = final_intermediates.permute(0, 2, 1, 3, 4).contiguous()
        return final_intermediates


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/biggergait/biggergait__DINOv2_CCPG.yaml', help='config file')
    parser.add_argument('--checkpoint', type=str, default='pretrained_LVMs/MaskBranch_vits14.pt', help='checkpoint file')
    parser.add_argument('--dinov2_path', type=str, default='pretrained_LVMs/dinov2-small', help='dinov2 path')
    parser.add_argument('--output', type=str, default='weights', help='output directory')
    args = parser.parse_args()
    with open(args.config, 'r') as f:
        model_cfg = yaml.safe_load(f)["model_cfg"]

    config = Dinov2Config.from_pretrained(
        os.path.join(args.dinov2_path, "config.json"), 
        output_hidden_states=True 
    )
    Backbone = Dinov2Model.from_pretrained(
        args.dinov2_path, 
        config=config,
    )
    Backbone.eval()
    Backbone.requires_grad_(False)
    # Backbone = Backbone.to("cuda")
    # ===================================
    Mask_Branch = infoDistillation()
    load_dict = torch.load(args.checkpoint, map_location=torch.device("cpu"))['model']
    Mask_Branch.load_state_dict(load_dict, strict=False)
    # Mask_Branch = Mask_Branch.to("cuda")

    # ======================================
    onnx_block1 = GaitBlock1_ONNX(Backbone, Mask_Branch, model_cfg)
    onnx_block1.eval() 

    batch = 2
    seq_len = 10
    SEED = 42
    torch.manual_seed(SEED)
    dummy_rgb = torch.randn(batch, seq_len, 3, 448, 224)
    # dummy_rgb = dummy_rgb.cuda()

    with torch.no_grad():
        for _ in range(2):
            output = onnx_block1(dummy_rgb) # [1, 192, 64, 64, 32]
            print(output)

    onnx_file_path = os.path.join(args.output, "gait_backbone.onnx")

    torch.onnx.export(
        onnx_block1,
        (dummy_rgb,),
        onnx_file_path,
        export_params=True,
        opset_version=18,  
        do_constant_folding=True,
        input_names=['rgb_frames'],
        output_names=['masked_fpn_features'],
        
        dynamic_axes={
            'rgb_frames': {0: 'batch_size', 1: 'seq_len'},
            'masked_fpn_features': {0: 'batch_size', 2: 'seq_len'}
        }
    )

    print(f"Save file: {onnx_file_path}")

