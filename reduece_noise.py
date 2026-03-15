import os
from PIL import Image
import os.path as osp
import numpy as np
import cv2

def noise_avg():
    img_file = r"E:\audio_noise\noise_mel"
    out_file = r"E:\audio_noise\noise_mel"
    list_path = os.listdir(img_file)
    sum = np.zeros((480, 640, 3), float)

    for j in range(0, len(list_path)):
        img_path = os.path.join(img_file, list_path[j])
        img = cv2.imread(img_path).astype(float)
        sum += img

    outfile = out_file + '/' + "noise_average.jpg"
    cv2.imwrite(outfile, sum/(j+1))

def noise_red():
    img_file = r"E:\audio_noise\yes_mel"
    out_file = r"E:\audio_noise\yes_mel_re"
    list_path = os.listdir(img_file)
    noise = cv2.imread(r"E:\audio_noise\noise_mel\noise_average.jpg").astype(float)
    noise /= 10
    for j in range(0, len(list_path)):
        img_path = os.path.join(img_file, list_path[j])
        img = cv2.imread(img_path).astype(float)
        new = img-noise
        outfile = out_file + '/' + list_path[j]
        cv2.imwrite(outfile, new)


if __name__ == '__main__':
    #noise_avg()
    noise_red()

