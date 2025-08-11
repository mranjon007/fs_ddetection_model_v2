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
    
from torch.utils.tensorboard import SummaryWriter
from yolov6.utils.config import Config
from yolov6.utils.events import LOGGER, save_yaml, load_yaml
from yolov6.utils.envs import get_envs, select_device, set_random_seed
from yolov6.utils.general import increment_name, find_latest_checkpoint, check_img_size
from yolov6.models.yolo import build_model
from yolov6.utils.checkpoint import load_state_dict, save_checkpoint, strip_optimizer
from data.fs_lpr_data.fs_lpr_dataset import get_dataloader

def get_args_parser(add_help=True):
    parser = argparse.ArgumentParser(description='YOLOv6 PyTorch Training', add_help=add_help)
    parser.add_argument('--data-path', default='./data/coco.yaml', type=str, help='path of dataset')
    parser.add_argument('--conf-file', default='./configs/yolov6n.py', type=str, help='experiments description file')
    parser.add_argument('--img-size', default=320, type=int, help='train, val image size (pixels)')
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
    parser.add_argument('--lpr_resume', nargs='?', const=True, default=False, help='resume the most recent training')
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
    return parser


def check_and_init(args):
    '''check config files and device.'''
    # check files
    master_process = args.rank == 0 if args.world_size > 1 else args.rank == -1
    if args.resume:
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

    cfg = Config.fromfile(args.conf_file)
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



def get_model(args, cfg, nc, device):
        
        model = build_model(cfg, nc, device, fuse_ab=args.fuse_ab, distill_ns=False, lp_clhead=args.lp_clhead)
        weights = cfg.model.pretrained
        if weights:  # finetune if pretrained model is set

            LOGGER.info(f'Loading state_dict from {weights} for fine-tuning...')
            model = load_state_dict(weights, model, map_location=device)

        return model
    
    


PRINT_FREQ = 40
SAVE_FREQ = PRINT_FREQ*20

OPTIMIZER = 'sgd'

import torch
import torch.nn as nn
import torch.optim as optim

# 평가 함수 수정
def evaluate_model(model, dataloader, class_len=10, num_classes=74, device='cpu'):
    model.eval()
    total = 0
    correct = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            
            outputs = model(images)[0]
            batch_size = outputs.size(0)
            outputs = outputs.view(batch_size, class_len, num_classes)
            outputs = outputs.reshape(-1, num_classes)
            labels = labels.reshape(-1)
            
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
    
    accuracy = 100. * correct / total
    print(f'Validation Accuracy: {accuracy:.2f}%')
    model = model.train()
    return accuracy

import torch.nn.functional as F
class FocalLoss(nn.Module):

    def __init__(self, gamma=2.0, alpha=1.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha
        self.reduction = reduction

    def forward(self, inputs, targets):
        log_probs = F.log_softmax(inputs, dim=-1)
        probs = log_probs.exp()

        log_pt = torch.gather(log_probs, dim=-1, index=targets.unsqueeze(1)).squeeze(1)
        pt = torch.gather(probs, dim=-1, index=targets.unsqueeze(1)).squeeze(1)

        focal_loss = -self.alpha * (1 - pt) ** self.gamma * log_pt
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def train_model(model, dataloader, eval_dataloader, 
                criterion, optimizer, num_epochs=10, class_len = 10, num_classes=74, device='cpu', ddp_mode=False):
    
    max_accuracy = 0.0  # 최고 정확도를 추적하기 위한 변수
    total_iterations = 0  # 총 배치 수를 추적하기 위한 변수
    
    # for L2 regularization Loss
    l2_lambda = 1e-4
    for epoch in range(num_epochs):
        running_loss = 0.0
        total = 0
        correct = 0

        for batch_idx, (images, labels) in enumerate(dataloader):
            optimizer.zero_grad()

            images = images.to(device)
            labels = labels.to(device)
            # apply_weight_standardization(model)
            outputs = model(images)[0]

            batch_size = outputs.size(0)
            outputs = outputs.view(batch_size, class_len, num_classes)
            outputs = outputs.reshape(-1, num_classes)
            labels = labels.reshape(-1)

            loss = criterion(outputs, labels)
        
            l2_norm = sum(param.pow(2.0).sum() for param in model.parameters())
            loss = loss + l2_lambda * l2_norm
            
            loss.backward()
            # torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            # clip_weights(model, -1.0, 1.0)
            
            running_loss += loss.item() * images.size(0)

            _, predicted = outputs.max(1)
            mask = labels != 0
            total += mask.sum().item()
            correct += (predicted.eq(labels) & mask).sum().item()

            total_iterations += 1  # 배치마다 증가
            
            # 정확도 계산
            current_acc = 100. * correct / total
            current_loss = running_loss / ((batch_idx + 1) * batch_size)  # 현재 배치까지의 평균 손실

            print(f"\r {batch_idx}, curr_loss {current_loss:.2f}, curr_acc {current_acc:.2f}% ", end='', flush=True)
            
            # 1. 100회마다 모델 저장
            if total_iterations % PRINT_FREQ == 0:
                print(' ')
                epoch_acc = evaluate_model(model, eval_dataloader, class_len=class_len, device=device)
                if total_iterations % (SAVE_FREQ) == 0:
                    # epoch_acc = 100. * correct / total
                    # print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')
                    # print("save model{}".format(model))
                    save_path = f'ckpts/yolov6n_iter_{total_iterations}_eval_acc_{epoch_acc:.2f}_loss_{current_loss:.4f}.pth'
                    
                    if ddp_mode:
                        print('save model with ddp mode')
                        torch.save(model.module.state_dict(), save_path)
                    else:
                    
                        torch.save(model.state_dict(), save_path)
                    print(f'Iteration {total_iterations}: 모델을 {save_path}에 저장했습니다. [Accuracy: {epoch_acc:.2f}%, Loss: {current_loss:.4f}]')
                else:
                    print(f'Iteration {total_iterations}: [Accuracy: {epoch_acc:.2f}%, Loss: {current_loss:.4f}]')
                # 가중치 및 편향 기록
                for name, param in model.named_parameters():
                    writer.add_histogram(name, param, epoch)  # 가중치 기록
                    writer.add_histogram(f'{name}.grad', param.grad, epoch)  # 기울기 기록
                writer.add_scalar('Loss/train', current_loss, epoch)
                writer.add_scalar('Accuracy/val', epoch_acc, epoch)
                writer.flush()

        epoch_loss = running_loss / len(dataloader.dataset)
        # epoch_acc = 100. * correct / total
        epoch_acc = evaluate_model(model, eval_dataloader, class_len=class_len, device=device)

        print(f'Epoch [{epoch+1}/{num_epochs}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%')

        # 2. 최고 정확도 갱신 시 모델 저장
        if epoch_acc > max_accuracy:
            max_accuracy = epoch_acc
            save_path = f'ckpts/best_{epoch+1}_yolov6n_{OPTIMIZER}_eval_acc_{epoch_acc:.2f}_loss_{epoch_loss:.4f}.pth'
            
            if ddp_mode:
                print('save model with ddp mode')
                torch.save(model.module.state_dict(), save_path)
            else:
            
                torch.save(model.state_dict(), save_path)
            print(f'새로운 최고 정확도 {epoch_acc:.2f}% 달성! 모델을 {save_path}에 저장했습니다.')
    
    return model


def main(args):
    '''main function of training'''
    # Setup
    args.local_rank, args.rank, args.world_size = get_envs()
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
    max_epoch = args.epochs

    save_dir = args.save_dir
    # get data loader
    data_dict = load_yaml(args.data_path)
    num_classes = data_dict['nc']
    # get model and optimizer
    
    model = get_model(args, cfg, num_classes, device)
    if args.lpr_resume:
        print(f"########### load model from {args.lpr_resume}")
        state_dict = torch.load(args.lpr_resume, map_location=torch.device('cpu'))
        model_state_dict = model.state_dict()

        # 필요한 키만 필터링 (레이어 이름과 shape 모두 확인)
        filtered_state_dict = {
            k: v for k, v in state_dict.items()
            if k in model_state_dict and v.shape == model_state_dict[k].shape
        }
        print(f'filtered_state_dict: {filtered_state_dict.keys()}')
        model.load_state_dict(filtered_state_dict, strict=False)

    # print(model)
    ddp_mode = 0
    if args.local_rank != -1:
        ddp_mode = 1
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.local_rank], output_device=args.local_rank, find_unused_parameters=True)
    
    
    train_loader, val_loader = get_dataloader(data_dict['train'], data_dict['val'], args.batch_size, args.local_rank, args.world_size, args.workers)
    # criterion = nn.CrossEntropyLoss()
    criterion = FocalLoss(gamma=1.5, alpha=0.8, reduction='mean')
    learning_rate = 1e-4
    if OPTIMIZER == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        # optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0.0)
    elif OPTIMIZER == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)
    else :
        raise ValueError('the optimizer is not supported')

    
    train_model(model, train_loader, val_loader, criterion, 
                        optimizer, num_epochs=args.epochs, device=device, ddp_mode=ddp_mode)
    
    
if __name__ == '__main__':
    args = get_args_parser().parse_args()

    # SummaryWriter 생성
    writer = SummaryWriter(log_dir='./logs')
    main(args)