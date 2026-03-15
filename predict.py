# predict.py
import torch
from model import resnet101, resnet34, resnet18, resnet50
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt
import json
import os

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
data_transform = transforms.Compose(
    [
        transforms.Resize(320),
        # transforms.CenterCrop(224),
        transforms.ToTensor(),
        #transforms.Normalize([0.2369732, 0.2066169, 0.043554377], [0.24172652, 0.37390167, 0.16018319])
    ])
# load image
img_file = "./wav_data/val_noise"
list_path = os.listdir(img_file)
list_path.sort()
count_right1 = 0
count_right2 = 0
count = 0
for i in range(0, len(list_path)):
    class_file = os.path.join(img_file, list_path[i])
    class_path = os.listdir(class_file)
    count += len(class_path)
    for j in range(0, len(class_path)):
        img_path = os.path.join(class_file, class_path[j])
        img = Image.open(img_path)
        # plt.imshow(img)
        # [N, C, H, W]
        img = data_transform(img)
        # expand batch dimension
        img = torch.unsqueeze(img, dim=0)

        # read class_indict
        try:
            json_file = open('./class_indices.json', 'r')
            class_indict = json.load(json_file)
        except Exception as e:
            print(e)
            exit(-1)

        # create model
        model = resnet101(num_classes=2)
        # load model weights
        # model_weight_path = "./resNet101.pth"
        model_weight_path = "./resNet101.pth"

        model.load_state_dict(torch.load(model_weight_path, map_location=device))
        model.eval()
        with torch.no_grad():
            # predict class
            output = torch.squeeze(model(img))
            predict = torch.softmax(output, dim=0)
            predict_cla = torch.argmax(predict).numpy()
            predict_top2 = torch.topk(predict, k=2)

        if class_indict[str(predict_cla)] == str(list_path[i]):
            count_right1 += 1
            print(str(list_path[i]), str(j), "top1:", class_indict[str(predict_cla)],
                  "%.8f" % predict[predict_cla].numpy(), "✅",
                  "top2:", class_indict[str(predict_top2[1].numpy()[1])],
                  "%.8f" % predict[predict_top2[1]].numpy()[1], "❌", "file_name", class_path[j])
        elif class_indict[str(predict_top2[1].numpy()[1])] == str(list_path[i]):
            count_right2 += 1
            print(str(list_path[i]), str(j), "top1:", class_indict[str(predict_cla)],
                  "%.8f" % predict[predict_cla].numpy(), "❌",
                  "top2:", class_indict[str(predict_top2[1].numpy()[1])],
                  "%.8f" % predict[predict_top2[1]].numpy()[1], "✅", "file_name", class_path[j])
        else:
            print(str(list_path[i]), str(j), "top1:", class_indict[str(predict_cla)],
                  "%.8f" % predict[predict_cla].numpy(), "❌",
                  "top2:", class_indict[str(predict_top2[1].numpy()[1])],
                  "%.8f" % predict[predict_top2[1]].numpy()[1], "❌")

print("top1_accuracy=" + str(count_right1 / count) + "   top2_accuracy=" + str((count_right1 + count_right2) / count))
