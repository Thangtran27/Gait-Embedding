import torch
import torch.nn as nn
import sys
import os
import os.path as osp
from torch.nn import functional as F
from models.base_pipeline import Baseline_Share
import yaml

def resume_ckpt(self, restore_hint):
    if isinstance(restore_hint, int):
        save_name = self.engine_cfg['save_name']
        save_name = osp.join(
            self.save_path, 'checkpoints/{}-{:0>5}.pt'.format(save_name, restore_hint))
        self.iteration = restore_hint
    elif isinstance(restore_hint, str):
        save_name = restore_hint
        self.iteration = 0
    else:
        raise ValueError(
            "Error type for -Restore_Hint-, supported: int or string.")
    self._load_ckpt(save_name)

class GaitNet_Test1_ONNX(nn.Module):
    def __init__(self, original_gait_net):
        super().__init__()
        self.Gait_Net = original_gait_net

    def forward(self, x):
        # x shape: [n, c, s, h, w] -> Ví dụ từ code bạn: [1, 192, 64, 64, 32]
        return self.Gait_Net.test_1(x)

class GaitNet_Test2_ONNX(nn.Module):
    def __init__(self, original_gait_net):
        super().__init__()
        self.Gait_Net = original_gait_net

    def forward(self, concat_outs, seqL):
        # concat_outs shape: [n, c, total_s, h, w] -> [1, 6144, S, 32, 16]
        # seqL shape: [n]
        embed_list, log_list = self.Gait_Net.test_2(concat_outs, seqL)
        final_embeds = torch.cat(embed_list, dim=-1)
        final_logits = torch.cat(log_list, dim=-1)
        return final_embeds, final_logits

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

class HumanSpaceConv_ONNX(nn.Module):
    def __init__(self, model_cfg):
        super().__init__()
        self.pretrained_lvm = model_cfg["pretrained_lvm"]
        self.pretrained_mask_branch = model_cfg["pretrained_mask_branch"]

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

    def forward(self, *intermediates):
        outputs = []
        for i in range(self.num_FPN):
            out = self.HumanSpace_Conv[i](intermediates[i])
            outputs.append(out)
            
        return tuple(outputs)

if __name__ == '__main__':
    from argparse import ArgumentParser
    parser = ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/biggergait/biggergait__DINOv2_CCPG.yaml', help='config file')
    parser.add_argument('--checkpoint', type=str, default='output/CCPG/BiggerGait__DINOv2/BiggerGait__Dinov2/checkpoints/BiggerGait__Dinov2-30000.pt', help='checkpoint file')
    parser.add_argument('--output', type=str, default='weights', help='output directory')
    args = parser.parse_args()
    with open(args.config, 'r') as f:
        model_cfg = yaml.safe_load(f)["model_cfg"]
    Gait_Net = Baseline_Share(model_cfg)
    checkpoint = torch.load(args.checkpoint, 
                map_location=torch.device("cuda"))
    model_state_dict = checkpoint['model']
    new_state_dict = {}

    ratio = model_cfg['total_layer_num'] // model_cfg['head_num']

    for key, value in model_state_dict.items():
        if key.startswith('Gait_Net.'):
            clean_key = key.replace('Gait_Net.', '', 1)
            
            if clean_key.startswith('Gait_List.'):
                parts = clean_key.split('.')
                gait_list_idx = int(parts[1])
                real_gait_idx = gait_list_idx // ratio
                parts[0] = 'real_gait'
                parts[1] = str(real_gait_idx)
                mapped_key = '.'.join(parts)
                
                if mapped_key not in new_state_dict:
                    new_state_dict[mapped_key] = value
            else:
                new_state_dict[clean_key] = value

    missing_keys, unexpected_keys = Gait_Net.load_state_dict(new_state_dict, strict=False)
    print("missing_keys", missing_keys)
    print("unexpected_keys", unexpected_keys)

    gait_net_test1 = GaitNet_Test1_ONNX(Gait_Net)
    gait_net_test1.eval()
    SEED = 42
    torch.manual_seed(SEED)
    dummy_input_t1 = torch.randn(1, 192, 64, 64, 32)
    for _ in range(2):
        output = gait_net_test1(dummy_input_t1) # [1, 6144, 64, 32, 16]
        print(output[0][-1])

    torch.onnx.export(
        gait_net_test1,
        (dummy_input_t1,),
        os.path.join(args.output, "gait_net_test1.onnx"),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=['masked_fpn_features'],
        output_names=['outs_test1'],
        dynamic_axes={
            'masked_fpn_features': {0: 'batch_size', 2: 'seq_len'},
            'outs_test1': {0: 'batch_size', 2: 'seq_len'}
        }
    )
    print("Export gait_net_test1.onnx", os.path.join(args.output, "gait_net_test1.onnx"))

    # -----------------Test 2 ----------------

    gait_net_test2 = GaitNet_Test2_ONNX(Gait_Net)
    gait_net_test2.eval()
    dummy_seqL = [torch.tensor([120], dtype=torch.long)]

    dummy_concat_outs = torch.randn(1, 6144, 120, 32, 16)
    for _ in range(2):
        output = gait_net_test2(dummy_concat_outs, dummy_seqL) # [1, 6144, 64, 32, 16]
        # print(output[0][-1])
        # print(output[1].shape)


    # output = gait_net_test2(dummy_concat_outs, dummy_seqL)
    # print(output[0].shape) # [1, 256, 384]
    # print(output[1].shape) # [1, 100, 384]
    # print("embed_list", torch.concat(output[0], dim=-1).shape)

    torch.onnx.export(
        gait_net_test2,
        (dummy_concat_outs, dummy_seqL),
        os.path.join(args.output, "gait_net_test2.onnx"),
        export_params=True,
        opset_version=18,
        do_constant_folding=True,
        input_names=['concat_outs', 'seq_len'],
        output_names=['final_embeds', 'final_logits'],
        dynamic_axes={
            'concat_outs': {0: 'batch_size', 2: 'temporal_dim'},
            'seq_len': {0: 'batch_size'},
            'final_embeds': {0: 'batch_size'},
            'final_logits': {0: 'batch_size'}
        }
    )
    print("Export", os.path.join(args.output, "gait_net_test2.onnx"))
