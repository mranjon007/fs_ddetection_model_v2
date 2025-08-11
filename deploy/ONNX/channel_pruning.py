#!/usr/bin/env python3
# -*- coding:utf-8 -*-
import argparse
from logging import Logger
import os
import warnings
warnings.filterwarnings("ignore")
import yaml
import os.path as osp
from pathlib import Path
import torch
import torch.distributed as dist
import sys
import datetime

ROOT = os.getcwd()
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from yolov6.utils.config import Config
from yolov6.utils.events import LOGGER, save_yaml, load_yaml
from yolov6.utils.envs import get_envs, select_device, set_random_seed
from yolov6.utils.general import increment_name, find_latest_checkpoint, check_img_size
from yolov6.models.yolo import build_model
from yolov6.utils.checkpoint import load_state_dict
from yolov6.models.yolo import *


def get_args_parser(add_help=True):
    parser = argparse.ArgumentParser(description='YOLOv6 PyTorch Training', add_help=add_help)
    parser.add_argument('--data-path', default='./data/coco.yaml', type=str, help='path of dataset')
    parser.add_argument('--conf-file', default='./configs/yolov6s.py', type=str, help='experiments description file')
    parser.add_argument('--img-size', default=640, type=int, help='train, val image size (pixels)')
    parser.add_argument('--rect', action='store_true', help='whether to use rectangular training, default is False')
    parser.add_argument('--batch-size', default=32, type=int, help='total batch size for all GPUs')
    parser.add_argument('--epochs', default=400, type=int, help='number of total epochs to run')
    parser.add_argument('--workers', default=8, type=int, help='number of data loading workers (default: 8)')
    parser.add_argument('--device', default='0', type=str, help='cuda device, i.e. 0 or 0,1,2,3 or cpu')
    parser.add_argument('--eval-interval', default=2, type=int, help='evaluate at every interval epochs')
    parser.add_argument('--eval-final-only', action='store_true', help='only evaluate at the final epoch')
    parser.add_argument('--heavy-eval-range', default=50, type=int,
                        help='evaluating every epoch for last such epochs (can be jointly used with --eval-interval)')
    parser.add_argument('--check-images', action='store_true', help='check images when initializing datasets')
    parser.add_argument('--check-labels', action='store_true', help='check label files when initializing datasets')
    parser.add_argument('--output-dir', default='./runs/train', type=str, help='path to save outputs')
    parser.add_argument('--name', default='exp', type=str, help='experiment name, saved to output_dir/name')
    parser.add_argument('--dist_url', default='env://', type=str, help='url used to set up distributed training')
    parser.add_argument('--gpu_count', type=int, default=0)
    parser.add_argument('--local_rank', type=int, default=-1, help='DDP parameter')
    parser.add_argument('--resume', nargs='?', const=True, default=False, help='resume the most recent training')
    parser.add_argument('--write_trainbatch_tb', action='store_true', help='write train_batch image to tensorboard once an epoch, may slightly slower train speed if open')
    parser.add_argument('--stop_aug_last_n_epoch', default=15, type=int, help='stop strong aug at last n epoch, neg value not stop, default 15')
    parser.add_argument('--save_ckpt_on_last_n_epoch', default=-1, type=int, help='save last n epoch even not best or last, neg value not save')
    parser.add_argument('--distill', action='store_true', help='distill or not')
    parser.add_argument('--distill_feat', action='store_true', help='distill featmap or not')
    parser.add_argument('--lp_clhead', action='store_true', help='lp_clhead or not')
    parser.add_argument('--quant', action='store_true', help='quant or not')
    parser.add_argument('--calib', action='store_true', help='run ptq')
    parser.add_argument('--teacher_model_path', type=str, default=None, help='teacher model path')
    parser.add_argument('--temperature', type=int, default=20, help='distill temperature')
    parser.add_argument('--fuse_ab', action='store_true', help='fuse ab branch in training process or not')
    parser.add_argument('--bs_per_gpu', default=32, type=int, help='batch size per GPU for auto-rescale learning rate, set to 16 for P6 models')
    parser.add_argument('--specific-shape', action='store_true', help='rectangular training')
    parser.add_argument('--height', type=int, default=None, help='image height of model input')
    parser.add_argument('--width', type=int, default=None, help='image width of model input')
    parser.add_argument('--cache-ram', action='store_true', help='whether to cache images into RAM to speed up training')
    parser.add_argument('--simplify', action='store_true', help='simplify onnx model')
    return parser


def get_model(args, cfg, nc, device):
        
    model = build_model(cfg, nc, device, fuse_ab=args.fuse_ab, distill_ns=False, lp_clhead=args.lp_clhead)
    # weights = cfg.model.pretrained
    weights = None
    if weights:  # finetune if pretrained model is set

        LOGGER.info(f'Loading state_dict from {weights} for fine-tuning...')
        model = load_state_dict(weights, model, map_location=device)

    # LOGGER.info('Model: {}'.format(model))
    return model

def check_and_init(args):
    '''check config files and device.'''
    # check files
    master_process = args.rank == 0 if args.world_size > 1 else args.rank == -1
    # if args.resume:
    if 0:
        # args.resume can be a checkpoint file path or a boolean value.
        checkpoint_path = args.resume if isinstance(args.resume, str) else find_latest_checkpoint()
        assert os.path.isfile(checkpoint_path), f'the checkpoint path is not exist: {checkpoint_path}'
        LOGGER.info(f'Resume training from the checkpoint file :{checkpoint_path}')
        resume_opt_file_path = Path(checkpoint_path).parent.parent / 'args.yaml'
        if osp.exists(resume_opt_file_path):
            with open(resume_opt_file_path) as f:
                args = argparse.Namespace(**yaml.safe_load(f))  # load args value from args.yaml
        else:
            LOGGER.warning(f'We can not find the path of {Path(checkpoint_path).parent.parent / "args.yaml"},'\
                           f' we will save exp log to {Path(checkpoint_path).parent.parent}')
            LOGGER.warning(f'In this case, make sure to provide configuration, such as data, batch size.')
            args.save_dir = str(Path(checkpoint_path).parent.parent)
        args.resume = checkpoint_path  # set the args.resume to checkpoint path.
    else:
        args.save_dir = str(increment_name(osp.join(args.output_dir, args.name)))
        if master_process:
            os.makedirs(args.save_dir)

    # check specific shape
    if args.specific_shape:
        if args.rect:
            LOGGER.warning('You set specific shape, and rect to True is needless. YOLOv6 will use the specific shape to train.')
        args.height = check_img_size(args.height, 32, floor=256)  # verify imgsz is gs-multiple
        args.width = check_img_size(args.width, 32, floor=256)
    else:
        args.img_size = check_img_size(args.img_size, 32, floor=256)
    # print("args.conf_file is {}".format(args.conf_file))
    
    cfg = Config.fromfile(args.conf_file)
    # print("cfg is {}".format(cfg.model.type))
    if not hasattr(cfg, 'training_mode'):
        setattr(cfg, 'training_mode', 'repvgg')
    # check device
    device = select_device(args.device)
    # set random seed
    set_random_seed(1+args.rank, deterministic=(args.rank == -1))
    # save args
    if master_process:
        save_yaml(vars(args), osp.join(args.save_dir, 'args.yaml'))

    return cfg, device, args


def fuse_bn(conv, bn):
    with torch.no_grad():
        # 배치 정규화 파라미터 계산
        scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
        conv.weight.data.mul_(scale[:, None, None, None])

        if conv.bias is None:
            bias = -bn.running_mean * scale + bn.bias
            conv.bias = nn.Parameter(bias)
        else:
            bias = conv.bias.data * scale - bn.running_mean * scale + bn.bias
            conv.bias = nn.Parameter(bias)
    return conv

def fuse_bn_in_head(heads):
    """
    heads: nn.ModuleList containing multiple nn.Sequential modules
    """
    for head_idx, head in enumerate(heads):
        new_modules = []
        skip = False
        modules = list(head.children())
        i = 0
        while i < len(modules):
            if skip:
                skip = False
                i += 1
                continue
            module = modules[i]
            if isinstance(module, nn.Conv2d):
                if i + 1 < len(modules) and isinstance(modules[i + 1], nn.BatchNorm2d):
                    bn = modules[i + 1]
                    conv = module
                    # 채널 수 일치 확인
                    if conv.out_channels != bn.num_features:
                        raise ValueError(f"Conv2d out_channels ({conv.out_channels}) "
                                         f"does not match BatchNorm2d num_features ({bn.num_features})")
                    # BatchNorm 병합
                    fused_conv = fuse_bn(conv, bn)
                    new_modules.append(fused_conv)
                    new_modules.append(nn.Identity())  # BatchNorm 제거
                    skip = True
                else:
                    new_modules.append(module)
            else:
                new_modules.append(module)
            i += 1
        # 수정된 모듈들을 새로운 Sequential로 대체
        fused_head = nn.Sequential(*new_modules)
        heads[head_idx] = fused_head
    # 인플레이스 수정이므로 반환할 필요 없음
    return heads  # 선택적으로 반환할 수 있음

# ────────────────── helper: BN‑γ dead mask ──────────
THRESH = 1e-8  # |γ|<THRESH → dead

def find_dead_conv_channels(model, eps=1e-12):
    """
    {conv_module: [dead_out_idx, ...]} 반환.
    완전히 0이거나 |W|<eps 인 out-channel 을 죽은 것으로 간주.
    """
    dead = {}
    for m in model.modules():
        if isinstance(m, torch.nn.Conv2d):
            
            w = m.weight.detach()
            
            dead_idx = (w.abs().amax(dim=(1, 2, 3)) < eps).nonzero(as_tuple=False).view(-1)
            if dead_idx.numel():
                dead[m] = dead_idx.tolist()
    return dead


def find_dead_bn_channels(model):
    """Return {bn_module: [channel_idx, ...]} for γ≈0."""
    dead = {}
    for m in model.modules():
        if isinstance(m, torch.nn.BatchNorm2d):
            mask = (m.weight.abs() < THRESH).nonzero(as_tuple=False).view(-1)
            if mask.numel():
                dead[m] = mask.tolist()
    return dead

def main(args):
    print("main function of training{}".format(args))
    '''main function of training'''
    # Setup
    args.local_rank, args.rank, args.world_size = get_envs()
    simplify = args.simplify
    # print(f" args conf {args.conf_file}")
    cfg, device, args = check_and_init(args)
    # reload envs because args was chagned in check_and_init(args)
    args.local_rank, args.rank, args.world_size = get_envs()
    LOGGER.info(f'training args are: {args}\n')
    if args.local_rank != -1: # if DDP mode
        torch.cuda.set_device(args.local_rank)
        device = torch.device('cuda', args.local_rank)
        LOGGER.info('Initializing process group... ')
        dist.init_process_group(backend="nccl" if dist.is_nccl_available() else "gloo", \
                init_method=args.dist_url, rank=args.local_rank, world_size=args.world_size,timeout=datetime.timedelta(seconds=7200))

    # # Start
    args.lp_clhead = True
    
    args = args
    cfg = cfg
    device = device
    print(f"args is {vars(args)}")
    # get data loader
    data_dict = load_yaml(args.data_path)
    num_classes = data_dict['nc']
    # get model and optimizer
    args.lp_clhead = True
    
    print(f"######cfg.model.type is {cfg.model.type}")
    model = get_model(args, cfg, num_classes, device)
    
    print("get model {}".format(model))
    
    model.load_state_dict(torch.load(args.resume , map_location=torch.device('cpu')), strict=False)
    from yolov6.utils.torch_utils import fuse_model
    model= fuse_model(model)
    for layer in model.modules():
        if isinstance(layer, RepVGGBlock):
            print(f"layer {layer} is RepVGGBlock")
            layer.switch_to_deploy()
        elif isinstance(layer, nn.Upsample) and not hasattr(layer, 'recompute_scale_factor'):
            layer.recompute_scale_factor = None  # torch 1.11.0 compatibility
    
    model.detect.heads = fuse_bn_in_head(model.detect.heads)
    model.eval()
    print("===================")
    print(model)
    print("===================")
    
    
    
    
    # ─ Pruning ─
    LOGGER.info('Scanning dead CONVs channels…')
    # dead = find_dead_bn_channels(model)
    dead = find_dead_conv_channels(model)
    LOGGER.info(f'Found {sum(len(v) for v in dead.values())} dead channels in {len(dead)} CONV layers.')
    
    if dead:
        import torch_pruning as tp
        example = torch.randn(1, 1, 224, 224, device=device)
        DG = tp.DependencyGraph()
        DG.build_dependency(model, example_inputs=(example,))

        # dead conv 재계산 (DG 이후!)
        dead = find_dead_conv_channels(model)
        LOGGER.info(f'Found {sum(len(v) for v in dead.values())} '
            f'dead **CONV** channels in {len(dead)} Conv layers.')
        total_cnt =0
        for conv, idxs in dead.items():
            total_cnt += 1
            node = DG.module2node.get(conv)
            if node is None:
                print("###### node None case #########")
                continue                      # 그래프에 없는 모듈 → 이미 skip
            # depthwise & group conv 처리
            if conv.groups != 1:
                grp = DG.get_pruning_group(conv,
                                        tp.prune_conv_out_channels,
                                        idxs=idxs,
                                        dim=0)             # out-ch pruning
                grp2 = DG.get_pruning_group(conv,
                                            tp.prune_conv_in_channels,
                                            idxs=idxs,
                                            dim=1)             # in-ch 맞추기
                for g in (grp, grp2):
                    if DG.check_pruning_group(g):
                        g.prune()
            else:
                grp = DG.get_pruning_group(conv,
                                        tp.prune_conv_out_channels,
                                        idxs=idxs)
                if DG.check_pruning_group(grp):
                    grp.prune()
        
        print(f"total of CONV layer {total_cnt}")
        dead = find_dead_conv_channels(model)
        print(f"after prun dead {len(dead)}")
    '''
    if dead:
        # ────────────────── pruning deps ────────────────────
        try:
            import torch_pruning as tp
        except ImportError:
            raise SystemExit("Please `pip install torch-pruning` before running this script.")
        example = torch.randn(1, 1, 224, 224).to(device)
        # DG = tp.DependencyGraph().build_dependency(model, example_inputs=example)
        # DG = tp.DependencyGraph(model, example_inputs=example)
        DG = tp.DependencyGraph()
        DG.build_dependency(model, example_inputs=example)
        for bn, idxs in dead.items():
            plan = DG.get_pruning_group(bn, tp.prune_batchnorm_out_channels, idxs)
            plan.exec()
        LOGGER.info('Pruning complete.')
    else:
        LOGGER.info('No dead channels – pruning skipped.')
    '''
    
    dummy_input = torch.randn(1, 1, 224, 224, device=device)
    onnx_model_path = args.resume.replace('.pth', '.onnx')
    out = model(dummy_input)
    print(out[0].shape)
    print(out[0].max(), out[0].min())
    
    torch.onnx.export(
        model, dummy_input,
        onnx_model_path,
        opset_version=18, 
        verbose=False, 
        input_names=['input_1'],
        output_names=['output'],
        export_params=True,
        do_constant_folding=False,
        # dynamic_axes={
        #     'input_1': {0: 'batch_size'},
        #     'output': {0: 'batch_size', 2: 'height', 3: 'width'}  # 출력의 height와 width를 동적으로 설정
        # }
        # do_constant_folding=True
        )

    print(f"Model has been converted to ONNX and saved at {onnx_model_path}")
    
    if simplify:
        import onnxsim
        import onnx
        from onnx import helper, numpy_helper
        model = onnx.load(onnx_model_path)
        model.ir_version = 3
        
        initializer_names = {init.name for init in model.graph.initializer}
        graph_input_names = {input.name for input in model.graph.input}
        
        missing_inputs = initializer_names - graph_input_names
        for name in missing_inputs:
            init_tensor = next(init for init in model.graph.initializer if init.name == name)
            init_array = numpy_helper.to_array(init_tensor)
            input_tensor = helper.make_tensor_value_info(name, init_tensor.data_type, init_array.shape)
            model.graph.input.append(input_tensor)
            
        model, check = onnxsim.simplify(model)

        if check:
            save_simplified_path = onnx_model_path.replace('.onnx', '_simplified.onnx')
            onnx.save(model, save_simplified_path)
            print("ONNX 모델이 성공적으로 단순화되었습니다. {}".format(save_simplified_path))
        else:
            print("ONNX 모델 단순화에 실패했습니다.")
        
if __name__ == '__main__':
    args = get_args_parser().parse_args()
    
    
    main(args)