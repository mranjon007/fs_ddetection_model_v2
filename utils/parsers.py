import argparse

def str2bool(v):
    return v.lower() in ("yes", "true", "t", "1")


def train_parser(args_input):
    parser = argparse.ArgumentParser(description='Single Shot MultiBox Detector Training With Pytorch')
    # train_set = parser.add_mutually_exclusive_group()
    parser.add_argument('--dataset', default='VOC', choices=['VOC', 'COCO', 'IMAGENET', 'PGSOD'], type=str, help='VOC or COCO or IMAGENET')
    parser.add_argument('--dataset_root', default='./', help='Dataset root directory path')

    # parser.add_argument('--dataset_root', default='C:/Users/GBK/Downloads/imagenet_500/',help='Dataset root directory path')
    parser.add_argument('--model', default='vgg', help='model architecture of the base network')
    parser.add_argument('--basenet', default=None, help='Pretrained base model')
    parser.add_argument('--batch_size', default=24, type=int, help='Batch size for training')
    parser.add_argument('--resume', default=None, type=str, help='Checkpoint state_dict file to resume training from')
    
    parser.add_argument('--start_iter', default=0, type=int, help='Resume training at this iter')
    parser.add_argument('--start_epoch', default=0, type=int, help='Resume training at this epoch')
    parser.add_argument('--num_workers', default=0, type=int, help='Number of workers used in dataloading')
    parser.add_argument('--cuda', default=True, type=str2bool, help='Use CUDA to train model')
    parser.add_argument('--device', default='cuda', help='gpu type')
    parser.add_argument('--lr', '--learning-rate', default=1e-2, type=float, help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float, help='Momentum value for optim')
    parser.add_argument('--weight_decay', default=5e-4, type=float, help='Weight decay')
    parser.add_argument('--gamma', default=0.1, type=float, help='Gamma update')
    parser.add_argument('--save_folder', default='weights/new_weights', help='Directory for saving checkpoint models')
    parser.add_argument('--visual_threshold', default=0.6, type=float, help='Final confidence threshold')
    
    parser.add_argument('--test', default=True, type=str2bool, help='doing mAP test')
    parser.add_argument('--test_step', default=2, type=int, help='test per n epoch')
    # args = parser.parse_args(argv_server_imagenet)
    args = parser.parse_args(args_input)
    
    return args


def test_parser(args_input):
    parser = argparse.ArgumentParser(description='Single Shot MultiBox Detection')
    parser.add_argument('--model', default='vgg', help='model architecture of the base network')
    parser.add_argument('--trained_model', default='weights/ssd_300_VOC0712.pth', type=str, help='Trained state_dict file path to open')
    parser.add_argument('--save_folder', default='eval/', type=str, help='Dir to save results')
    parser.add_argument('--filename', default='eval/', type=str, help='Dir to save results')
    parser.add_argument('--visual_threshold', default=0.6, type=float, help='Final confidence threshold')
    parser.add_argument('--cuda', default=True, type=str2bool, help='Use cuda to train model')
    parser.add_argument('--dataset', default='VOC', choices=['VOC', 'COCO', 'IMAGENET', 'WIDER', 'PGSOD'], type=str, help='VOC or COCO or IMAGENET')
    parser.add_argument('--dataset_root', default='./', help='Dataset root directory path')
    parser.add_argument('--device', default='cuda', help='gpu type')
    parser.add_argument('-f', default=None, type=str, help="Dummy arg so we can load in Jupyter Notebooks")
    args = parser.parse_args(args_input)
    
    return args

def keypoints_parser(args_input):
    parser = argparse.ArgumentParser(description='Single Shot MultiBox Detector Training With Pytorch')

    parser.add_argument('--dataset', default='VOC', choices=['VOC', 'COCO', 'IMAGENET', 'PGSOD', 'KEYPOINTS'], type=str, help='VOC or COCO or IMAGENET')
    parser.add_argument('--dataset_root', default='./', help='Dataset root directory path')
    parser.add_argument('--model', default='vgg', help='model architecture of the base network')
    parser.add_argument('--basenet', default=None, help='Pretrained base model')
    parser.add_argument('--batch_size', default=24, type=int, help='Batch size for training')
    parser.add_argument('--resume', default=None, type=str, help='Checkpoint state_dict file to resume training from')
    parser.add_argument('--start_iter', default=0, type=int, help='Resume training at this iter')
    parser.add_argument('--start_epoch', default=0, type=int, help='Resume training at this epoch')
    parser.add_argument('--num_workers', default=0, type=int, help='Number of workers used in dataloading')
    parser.add_argument('--cuda', default=True, type=str2bool, help='Use CUDA to train model')
    parser.add_argument('--device', default='cuda', help='gpu type')
    parser.add_argument('--lr', '--learning-rate', default=1e-2, type=float, help='initial learning rate')
    parser.add_argument('--momentum', default=0.9, type=float, help='Momentum value for optim')
    parser.add_argument('--weight_decay', default=5e-4, type=float, help='Weight decay')
    parser.add_argument('--gamma', default=0.1, type=float, help='Gamma update')
    parser.add_argument('--save_folder', default='weights/new_weights', help='Directory for saving checkpoint models')
    parser.add_argument('--visual_threshold', default=0.6, type=float, help='Final confidence threshold')
    
    parser.add_argument('--test', default=True, type=str2bool, help='doing mAP test')
    parser.add_argument('--test_step', default=2, type=int, help='test per n epoch')
    
    args = parser.parse_args(args_input)
    
    return args