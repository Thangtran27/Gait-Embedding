from antlr4.atn import ATNConfigSet
from antlr4.atn import ATNConfigSet
from antlr4.atn import ATNConfigSet
from antlr4.atn import ATNConfigSet
import torch
import torch.nn as nn
from BiggerGait import BiggerGait__DINOv2

class OpenGaitInferenceWrapper(nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.model = original_model

    def forward(self, rgb, seqL):
        outputs = self.model.inference(rgb, seqL)  
        return outputs

def export_to_torchscript(model, dummy_input, seq_len, output_path="weights/gait_model_torchscript.pt"):
    model.eval()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = model.to(device)
    
    print("Converting to TorchScript using Trace method...")

    try:
        traced_model = torch.jit.trace(model, (dummy_input, seq_len))
        traced_model.save(output_path)
        print(f"Convert successfully! Model saved at: {output_path}")
        
    except Exception as e:
        print(f"Error during trace: {e}")

if __name__ == "__main__":
    from argparse import ArgumentParser
    from utils import config_loader

    parser = ArgumentParser()
    parser.add_argument('--config', type=str, required=True, help='Path to the config file.')
    parser.add_argument('--checkpoint', type=str, required=True, help='Path to the checkpoint file.')
    parser.add_argument('--output', type=str, default="weights/gait_model_torchscript.pt", help='Path to the output file.')
    args = parser.parse_args()
    cfgs = config_loader(args.config)
    
    model_cfg = cfgs['model_cfg']
    model = BiggerGait__DINOv2(cfgs)
    if cfgs['trainer_cfg']['fix_BN']:
        model.fix_BN()
    model_wrapped = OpenGaitInferenceWrapper(model)
    model_wrapped.eval()

    seq_len = 20
    test_1 = torch.randn(1, seq_len, 3, 448, 224).cuda()
    inputs = [(test_1, [torch.tensor([seq_len])])]

    export_to_torchscript(model_wrapped, test_1, [torch.tensor([seq_len]).cuda()], args.output)
    model_script = torch.jit.load(args.output)
    model_script.eval()
    
    out_1 = model_script(test_1, [torch.tensor([seq_len]).cuda()])

    seq_len = 64
    test_2 = torch.randn(1, seq_len, 3, 448, 224).cuda()
    inputs = [(test_2, [torch.tensor([seq_len])])]
    out_2 = model_script(test_2, [torch.tensor([seq_len]).cuda()])
