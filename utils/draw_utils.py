import cv2

def draw_continue_line(im, keypoints, start_, end_, color):
    for it_pt in range(start_, end_):
        cur_x = keypoints[it_pt*2]
        cur_y = keypoints[it_pt*2+1]
        next_x = keypoints[(it_pt+1)*2]
        next_y = keypoints[(it_pt+1)*2+1]
        cv2.line(im, (cur_x, cur_y), (next_x, next_y), color, 1)
        
def draw_line(im, keypoints, start_, end_, color):
    cur_x = keypoints[start_*2]
    cur_y = keypoints[start_*2+1]
    next_x = keypoints[end_*2]
    next_y = keypoints[end_*2+1]
    cv2.line(im, (cur_x, cur_y), (next_x, next_y), color, 1)
    
def draw_facial_landmarks(img, keypoints, color = (0, 255, 0)):
    # lm_size = keypoints.shape[0]//2
    
    #chick line 0~16
    draw_continue_line(img, keypoints, 0, 16, color)
    #left eye brow 17~21
    draw_continue_line(img, keypoints, 17, 21, color)
    #right eye brow 22~26
    draw_continue_line(img, keypoints, 22, 26, color)
    #left eye 36~41
    draw_continue_line(img, keypoints, 36, 41, color)
    draw_line(img, keypoints, 36, 41, color)
    #right eye 42~47
    draw_continue_line(img, keypoints, 42, 47, color)
    draw_line(img, keypoints, 42, 47, color)
    #nose 27~30
    draw_continue_line(img, keypoints, 27, 30, color)
    #nose 31~35
    draw_continue_line(img, keypoints, 31, 35, color)
    #mouth 48~59
    draw_continue_line(img, keypoints, 48, 59, color)        
    draw_line(img, keypoints, 48, 59, color)
    #mouth 60~67
    draw_continue_line(img, keypoints, 60, 67, color)        
    draw_line(img, keypoints, 60, 67, color)
    