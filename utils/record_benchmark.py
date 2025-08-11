import csv, os

def iter_record_csv(networkname, imageset_name, learning_config, data_config, iteration, share_number, iter_txt, cur_time):
    os.makedirs('record/', exist_ok=True)
    # print('in iter record')
    file_name = cur_time+'_'+ networkname+'_'+imageset_name+'.csv'
    save_path = os.path.join('record', file_name).replace('\\','/')
                    
    if  iteration == share_number :   
        with open(save_path, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow(['learning_config title', 'dataset', 'dataset_root', 'model', 'basenet', 'batch_size', 'resume', 'start_iter', 'start_epoch', 'num_workers', 
                            'cuda', 'device', 'lr', 'momentum', 'weight_decay', 'gamma', 'save_folder', 'visual_threshold', 'test', 'test_step'])
            writer.writerow(['learning_config data', learning_config.dataset, learning_config.dataset_root, learning_config.model, learning_config.basenet, 
                            learning_config.batch_size, learning_config.resume, learning_config.start_iter, learning_config.start_epoch, learning_config.num_workers, 
                            learning_config.cuda, learning_config.device, learning_config.lr, learning_config.momentum, learning_config.weight_decay, 
                            learning_config.gamma, learning_config.save_folder, learning_config.visual_threshold, learning_config.test, learning_config.test_step])
            writer.writerow('')
            writer.writerow(['data_config title', 'num_classes', 'lr_steps', 'max_iter', 'feature_maps', 'min_dim', 'steps', 'min_sizes', 'max_sizes', 'aspect_ratios',
                            'variance', 'clip', 'name'])
            writer.writerow(['data_config data', data_config['num_classes'], data_config['lr_steps'], data_config['max_iter'], data_config['feature_maps'],
                            data_config['min_dim'], data_config['steps'], data_config['min_sizes'], data_config['max_sizes'], data_config['aspect_ratios'], 
                            data_config['variance'], data_config['clip'], data_config['name']])
            writer.writerow('')         
                        
    elif iteration > share_number: 
        with open(save_path, 'a', newline='') as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([iter_txt])
            

def mAP_record_csv(networkname, imageset_name, cur_time, mAP, epoch):
    # print('in mAP record', mAP )
    file_name = cur_time+'_'+ networkname+'_'+imageset_name+'.csv'
    save_path = os.path.join('record', file_name).replace('\\','/')

    save_dir = os.path.dirname(save_path)
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    mAP_txt = 'epoch: %d || mAP: %.2f' %(epoch, mAP)
    with open(save_path, 'a', newline='') as csvfile:        
        writer = csv.writer(csvfile)
        writer.writerow([mAP_txt])
        
        