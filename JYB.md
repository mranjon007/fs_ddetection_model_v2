
### Commands

```shell
# nipa train current cmd
TORCH_USE_CUDA_DSA=1 CUDA_LAUNCH_BLOCKING=1 torchrun --nproc_per_node=3 tools/train.py --batch 64 --conf configs/yolov6n_finetune.py --data data/cfg/dataset_dlpr_nipa.yaml --device 0,1,2 --fuse_ab 2>&1 | tee "Log_$(date '+%Y%m%d_%H%M%S').txt"
# 1216 nipa train command with qat
TORCH_USE_CUDA_DSA=1 CUDA_LAUNCH_BLOCKING=1 torchrun --nproc_per_node=3 tools/train_lpr.py --batch 64 --conf configs/yolov6n_finetune.py --data data/cfg/dataset_dlpr_nipa.yaml --device 0,1,2 --fuse_ab --eval-interval 1 2>&1 | tee "Log_$(date '+%Y%m%d_%H%M%S').txt"


```
#### for single-gpu train
```shell
python tools/train.py --batch 64 --conf configs/yolov6n_finetune.py --data data/cfg/dataset_dlpr_nipa.yaml --fuse_ab 2>&1 | tee "Log_$(date '+%Y%m%d_%H%M%S').txt"
```

#### for LPR train
```shell
# before
TORCH_USE_CUDA_DSA=1 CUDA_LAUNCH_BLOCKING=1 torchrun --nproc_per_node=3 tools/train_lpr.py --batch 96 --conf configs/yolov6n_lpr_finetune.py --data data/cfg/dataset_lpr.yaml --device 0,1,2 --fuse_ab --eval-interval 1 2>&1 | tee "Log_$(date '+%Y%m%d_%H%M%S').txt"


# march 15 / 2025 yolov6s
TORCH_USE_CUDA_DSA=1 CUDA_LAUNCH_BLOCKING=1 torchrun --nproc_per_node=1 tools/train_lpr.py --batch 256 --conf configs/yolov6s_lpr_finetune.py --img-size 224 --data data/cfg/dataset_lpr.yaml --device 0 --lpr_resume ckpts/best_113_yolov6n_adam_eval_acc_87.48_loss_0.7400.pth 2>&1 | tee "Log_$(date '+%Y%m%d_%H%M%S').txt"

# march 15 / 2025 yolov6s lpr
TORCH_USE_CUDA_DSA=1 CUDA_LAUNCH_BLOCKING=1 torchrun --nproc_per_node=1 tools/train_lpr.py --batch 256 --conf configs/yolov6s_lpr_finetune.py --img-size 224 --data data/cfg/dataset_lpr.yaml --device 0 --lpr_resume ckpts/best_48_yolov6n_adam_eval_acc_88.44_loss_0.7343.pth 2>&1 | tee "logs/train_logs/Log_$(date '+%Y%m%d_%H%M%S').txt"


```
```shell
# deploy
python ./deploy/ONNX/export_onnx.py --weights runs/train/exp3/weights/last_ckpt.pt --img 640 --batch 1 --simplify --export

# lpr for nipa
python ./deploy/ONNX/export_onnx_lpr.py --batch 96 --conf configs/yolov6n_finetune.py --data data/cfg/dataset_lpr_nipa.yaml --device 0,1,2 --fuse_ab --resume ./ckpts/best_108_yolov6n_adam_eval_acc_86.95_loss_0.7341.pth --simplify 2>&1 | tee "./logs/deploy_Log_$(date '+%Y%m%d_%H%M%S').txt"

# lpr for apetech
python ./deploy/ONNX/export_onnx_lpr.py --batch 96 --conf configs/yolov6s_finetune.py --data data/cfg/dataset_lpr.yaml --device 0 --fuse_ab --resume ./ckpts/best_108_yolov6n_adam_eval_acc_86.95_loss_0.7341.pth --simplify 2>&1 | tee "./logs/deploy_Log_$(date '+%Y%m%d_%H%M%S').txt"
```

#### inference (only for OBJ Det)
```shell
python tools/infer.py --weights runs/train/exp11/weights/best_ckpt.pt --source /home/apetech2/Datasets/obj_detection_aicam/aicam_added/aihub_cctv_car/cvat/jyb_117_license_annotated --save-txt --yaml data/cfg/dataset_aicam.yaml
```



```shell
# 8th(lhs) yolov6s
python ./deploy/ONNX/export_onnx_lpr.py --batch 96 --conf configs/yolov6s_finetune.py --data data/cfg/dataset_lpr_nipa.yaml --device 0 --fuse_ab --resume ./ckpts/best_48_yolov6n_adam_eval_acc_88.44_loss_0.7343.pth --simplify 2>&1 | tee "./logs/deploy_logs/deploy_Log_$(date '+%Y%m%d_%H%M%S').txt"
```

```shell
# fssv5 antkr 25-06-16
TORCH_USE_CUDA_DSA=1 CUDA_LAUNCH_BLOCKING=1 torchrun --nproc_per_node=2 tools/train.py --batch 32 --conf configs/yolov6n_finetune.py --data data/cfg/dataset_antkr.yaml --fuse_ab --device 0,1 2>&1 | tee "Log$(date '+%Y%m%d_%H%M%S').txt"

```
### Todo 

**December/13/2024**
- add try/excetion in loss fucntion  
-- clamp target class  
-- clamp pred score, gt scores


- Date: 2025.02.25
- ONNX: ./ckpts/best_237_yolov6n_adam_eval_acc_81.50_loss_0.0787_simplified.onnx
- Validation Accuracy: 95.74%
- Date: 2025.02.28
- ONNX: ./ckpts/best_105_yolov6n_adam_eval_acc_93.59_loss_0.0994_simplified
- Validation Accuracy: 91.83%
- Date: 2025.03.01
- ONNX: ./ckpts/yolov6n_iter_40800_eval_acc_95.52_loss_0.1901_best.ONNX
- Validation Accuracy: 93.57%
- Date: 2025.03.01
- ONNX: ./ckpts/best_357_yolov6n_adam_eval_acc_95.32_loss_0.1895_simplified.onnx
- Validation Accruracy: 94.77%
- Date: 2025.03.02
- ONNX: best_128_yolov6n_adam_eval_acc_95.16_loss_0.2005_simplified.onnx
- Validation Accruracy: 93.70%