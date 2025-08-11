import os,sys
import onnxruntime as ort
ort.set_default_logger_severity(3)
import torch
import cv2
from torch.utils.data import DataLoader
import numpy as np
from datetime import datetime
import csv

sys.path.append(os.path.dirname(os.path.abspath(os.path.dirname(__file__))))

'''
 import our modules
'''
from data.fs_lpr_data.fs_lpr_dataset import LPRDataset, lpr_class_dict, lpr_class_reverse_dict
import utils.im_utils as im_utils
import warnings
warnings.filterwarnings("ignore")

######################################## SETTINGS #####################################
DISPLAY = 0  # 0: Display OFF, 1: Display ON
MODEL_VERSION = 'v1'
# LOCATION = 'nipa'
LOCATION = 'apetech'
# LOCATION = 'fs_ai5'



MODEL_PATHS = {

    # 'v1' : "./ckpts/best_61_yolov6n_adam_eval_acc_88.92_loss_0.3762_simplified.onnx",  ##1st release
    # 'v1' : "./ckpts/best_258_yolov6n_adam_eval_acc_91.86_loss_0.0975_simplified.onnx",
    # 'v1' : "./ckpts_backups/best_392_yolov6n_sgd_eval_acc_97.96_loss_0.2563_simplified.onnx",

    'v1' : "./ckpts_backups/lpr_best_261_yolov6n_sgd_eval_acc_98.27_loss_0.2993_simplified_0625.onnx",
    # 'v1' : "./ckpts_backups/lpr_best_107_yolov6n_sgd_eval_acc_98.40_loss_0.4229_simplified_0626.onnx",

    # 'v1' : "./ckpts/best_353_yolov6n_sgd_eval_acc_97.65_loss_0.2621_simplified.onnx",
    # 'v1' : "./ckpts/best_237_yolov6n_adam_eval_acc_81.50_loss_0.0787_simplified.onnx",
    
}

CONF_THRESHOLDS = {
    'v1': 0.40,
}

VAL_DATA_DIRS ={
    'nipa' : [
        '/home/work/.datasets01/datasets/license_plate/num_plate/val/evaluate/merge_250213_250219',
        '/home/work/.datasets01/datasets/license_plate/num_plate/val/evaluate/green_plate/250224_from_finetree/after_naming',
        
    ],
    
    'apetech' : [
        '/home/apetech2/sub_drive/dataset/num_plate/valid/evaluate/merge_250213_250219',
        '/home/apetech2/sub_drive/dataset/num_plate/valid/evaluate/green_plate/250224_from_finetree/after_naming',
    ],
    
    'fs_ai5' : [
        
        '/datasets/num_plate/val/evaluate/green_plate',
        '/datasets/num_plate/val/evaluate/merge_250213_250219',
    ],

}

SAVE_DIR = './eval/lpr'
LPR_LENGTH=10
LPR_CLASSES_CNT=74
# _CONF_THRESHOLDS = 0.5
#######################################################################################



if __name__ == '__main__':
    model_path = MODEL_PATHS.get(MODEL_VERSION)
    
    print(f"MODEL_VERSION [ {MODEL_VERSION} ] ")
    print(f"MODEL_PATH    [ {model_path} ] ")
    if model_path is None:
        raise ValueError(f"Invalid model model_path: {model_path}")
    
    os.makedirs(SAVE_DIR, exist_ok=True)


    lpr_test_dataset = LPRDataset(VAL_DATA_DIRS.get(LOCATION), lpr_class_dict)
    test_loader = DataLoader(lpr_test_dataset, batch_size=1, shuffle=False)
    ort_session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])
    
    total = 0
    correct = 0
    with torch.no_grad():
        sample_num =0
        for images, labels in test_loader:
            images = images.numpy()
            labels = labels.numpy()
            # print(f"images.shape {images.shape}, labels.shape {labels.shape}")
            
            outputs = ort_session.run([i.name for i in ort_session.get_outputs()], {'input_1': images})[0]
            # print(f"outputs.shape {outputs.shape}")
            
            batch_size = outputs.shape[0]
            outputs = outputs.reshape(batch_size, LPR_LENGTH, LPR_CLASSES_CNT)
            outputs = outputs.reshape(-1, LPR_CLASSES_CNT)
            
            # print(f"outputs.shape {outputs.shape}, argmax {}")
            labels = labels.reshape(-1)
            predicted = outputs.argmax(1)
            print("=="*10)
            if np.sum(predicted != labels) > 0:
                print("Wrong Prediction case ############################")
                predict_chars = ''
                for i in range(LPR_LENGTH):
                    if predicted[i] > 0:
                        predict_chars += lpr_class_reverse_dict[predicted[i]]
                
                fname = f"{SAVE_DIR}/wrong_{sample_num}_{predict_chars}.jpg"
                saveimg = images.transpose(0, 2, 3, 1)[0]*255.0
                cv2.imwrite(fname, saveimg)
            sample_num +=1
                
            print(f"predict : ", end='')
            for i in range(LPR_LENGTH):
                if predicted[i] > 0:
                    print(f"{lpr_class_reverse_dict[predicted[i]]} ", end='')
            print()
            print(f"labels  : ", end='')
            for i in range(LPR_LENGTH):
                if labels[i] > 0:
                    print(f"{lpr_class_reverse_dict[labels[i]]}", end='')
            print()
            print("=="*10)
            
            total += labels.shape[0]
            correct += np.sum(predicted == labels)
        accuracy = 100. * correct / total
        print(f'Validation Accuracy: {accuracy:.2f}%')
    
    
    
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "eval_results.csv")
    print(f"CSV path: {csv_path}")
    print(f"Found {lpr_test_dataset.__len__} images in {len(VAL_DATA_DIRS.get(LOCATION))} directories")
    headers = ["Date", "Validation Accuracy", "ONNX Model Path"]
    date = datetime.now().strftime("%Y-%m-%d") 
    new_row = [date, f"{accuracy:.2f}", model_path]

    file_exists = os.path.exists(csv_path)
    
    with open(csv_path, "a", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        if not file_exists:
            writer.writerow(headers)
        writer.writerow(new_row)

    quit()
    

    # print(f" ########### total mAP: |{total_mAP/cnt_mAP:.3f}| ###########")
    cv2.destroyAllWindows()
