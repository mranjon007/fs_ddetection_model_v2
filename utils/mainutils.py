import os, sys
sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

from data import *
from data.scripts.imagenet import IMAGENETDetection
from data.scripts.voc0712 import VOCDetection, VOCAnnotationTransform
from data.scripts.pgs_yolo import PGSDetection, PGS_CLASSES, PGS_ROOT, PGS_ROOT_EVAL
from data import IMAGENET_ROOT, IMAGENET_CLS_500, IMAGENETDetection
# from test import test_net, test_net_imgnet
from utils.augmentations import SSDAugmentation, SSDAugmentationViewr, KeypointsAugmentation, KeypointsAugmentationViewr

from layers.modules import MultiBoxLoss
from models.ssd import build_ssd

import torch
from torch.autograd import Variable
import torch.nn as nn
import torch.optim as optim
import torch.backends.cudnn as cudnn


import torchsummary

from models.ssd import build_ssd


def make_datasets(args):
    if args.dataset == 'PGSOD':
        cfg = fspgs_cfg
        dataset = PGSDetection(PGS_ROOT, transform=SSDAugmentation(fspgs_cfg['min_dim'], MEANS))
        testset = PGSDetection(PGS_ROOT_EVAL, target_transform=True)
        
    return cfg, dataset, testset



def adjust_learning_rate(args_lr, optimizer, gamma, step):
    lr = args_lr * (gamma ** (step))
    
    print('adjust current lr : ', lr)
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


        
def model_viewer():
    torch.set_default_tensor_type('torch.FloatTensor')
    import torchsummary
    ssd_net = build_ssd('train', 'resnet' , 640, 5)
    torchsummary.summary(ssd_net, (3, 640, 640), device="cpu")

import torch._utils

def _set_obj_state(obj, state):
    if isinstance(state, tuple):
        if not len(state) == 2:
            raise RuntimeError(f"Invalid serialized state: {state}")
        dict_state = state[0]
        slots_state = state[1]
    else:
        dict_state = state
        slots_state = None

    for k, v in dict_state.items():
        setattr(obj, k, v)

    if slots_state:
        for k, v in slots_state.items():
            setattr(obj, k, v)
    return obj

def _rebuild_parameter_v2(data, requires_grad, backward_hooks, state):
    param = torch.nn.Parameter(data, requires_grad)
    # NB: This line exists only for backwards compatibility; the
    # general expectation is that backward_hooks is an empty
    # OrderedDict.  See Note [Don't serialize hooks]
    param._backward_hooks = backward_hooks

    # Restore state on Parameter like python attr.
    param = _set_obj_state(param, state)
    return param
 

def data_viewr(args):
    if args.dataset == 'VOC':
        cfg = voc
        dataset = VOCDetection(root=args.dataset_root, transform=SSDAugmentationViewr(cfg['min_dim'],MEANS),
                            #    transform=None
                               )
    
    if args.dataset == 'IMAGENET':
        # print('root', args.dataset_root)
        cfg = imagenet
        dataset = IMAGENETDetection(root=args.dataset_root, transform=SSDAugmentationViewr(cfg['min_dim'],
                                                              MEANS))
        
        print ('imagenet root ', args.dataset_root)
    iter_dataset = iter(dataset)
    for it_sample in range(3):
        img, lab = next(iter_dataset)
        
        img = img.numpy().transpose([1, 2, 0])
        # img = img/255.0
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        print(img, img.shape)
        
        print('lab :', lab, lab.shape)
        filepath = 'img_%d.jpg' % (it_sample)
        
        # -1~1 // 0~255
        # img = img *255.0
        img = img.astype(np.uint8)
        cv2.imwrite(filepath, img)
        waitKey = cv2.waitKey(0)
        if waitKey == ord('q'):
            break

if __name__ == '__main__':
    model_viewer()
    # data_viewr()
    
    