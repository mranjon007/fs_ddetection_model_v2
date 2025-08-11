### MAKE Model FOR NOVATEK 529x
🍎 It is based on **YOLOv6 3.0** from meituan  
🍎 Original Git : [https://github.com/meituan/YOLOv6](https://github.com/meituan/YOLOv6)

---

### TODO List
⬜️✅ Please copy this

✅ Grayscale Input Model Train for FINETREE-DLPR **(12/December/2024)**  
✅ Modify Detecte(Head) file for convert ONNX  **(15/December/2024)**  
✅ Add Evaluate code for ONNX (Grayscale Model) **(13/December/2024)**   
✅ License Plate Detection from vehicle image dataset modify **(16/December/2024)**   
✅ Make head for License Recognition (LR) **(15/December/2024)**  
✅ Make train code for LR   
✅ Evaluate LPR Model with onnx  

---

## Finetune on Custom Data

### Single GPU
```shell
# P5 models (distill)
python tools/train.py --batch 24 --conf configs/yolov6n_finetune.py --data data/dataset_dlpr.yaml --distill --device 0
# P5 models (fuse_ab)
python tools/train.py --batch 32 --conf configs/yolov6s_finetune.py --data data/dataset.yaml --fuse_ab --device 0
# P6 models
python tools/train.py --batch 32 --conf configs/yolov6s6_finetune.py --data data/dataset.yaml --img 1280 --device 0
```

### Multi GPUs (DDP mode recommended)

```shell
# P5 models
torchrun --nproc_per_node=3 tools/train.py --batch 64 --conf configs/yolov6n_finetune.py --data data/dataset.yaml --device 0,1,2 --distill
```
- fuse_ab: add anchor-based auxiliary branch and use Anchor Aided Training Mode (Not supported on P6 models currently)
- conf: select config file to specify network/optimizer/hyperparameters. We recommend to apply yolov6n/s/m/l_finetune.py when training on your custom dataset.
- data: prepare dataset and specify dataset paths in data.yaml ( [COCO](http://cocodataset.org), [YOLO format coco labels](https://github.com/meituan/YOLOv6/releases/download/0.1.0/coco2017labels.zip) )

---

## Deploy ONNX 

```shell
python ./deploy/ONNX/export_onnx.py --weights runs/train/exp3/weights/last_ckpt.pt --img 640 --batch 1 --simplify --export
#  
python ./deploy/ONNX/export_onnx.py --weights weights/yolov6n.pt --img 640 --batch 1 --simplify --export
```