![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f5368c423aba4939947c725d6c2e5f13.png)
高精度露天矿场分割，检测数据集
搜集国内涵盖铁，铜，金，煤炭等露天矿场的遥感影像
遥感影像来源包括高分2，高景1，worldview2，北京2等卫星。
标注1400余张遥感影像，800×800尺寸，超过3000个矿场目标，标注格式为coco格式。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/d56d0fe78ae24daebe55eff2b28895aa.png)
从数据准备、模型训练、评估和可视化等方面详细介绍整个流程。我们将使用YOLOv8进行目标检测，并使用DeepLabV3+进行分割任务。

### 1. 环境准备

首先，确保你已经安装了必要的库和工具。你可以使用以下命令安装所需的库：

```bash
pip install ultralytics
pip install torch torchvision
pip install opencv-python
pip install pandas
pip install matplotlib
pip install pycocotools
pip install segmentation-models-pytorch
```

### 2. 数据准备

假设你的数据集目录结构如下：

```
dataset/
├── images/
│   ├── train/
│   └── val/
└── annotations/
    ├── train.json
    └── val.json
```

其中，`images`文件夹包含训练和验证的图像，`annotations`文件夹包含相应的COCO格式标注文件。

### 3. COCO格式标注转换为YOLO格式

我们将编写一个脚本来将COCO格式的标注文件转换为YOLO格式的TXT标签文件。

```python
import json
import os
import cv2

def convert_coco_to_yolo(coco_file, image_dir, output_dir):
    with open(coco_file, 'r') as f:
        coco_data = json.load(f)

    images = {image['id']: image for image in coco_data['images']}
    categories = {category['id']: category['name'] for category in coco_data['categories']}

    for annotation in coco_data['annotations']:
        image_id = annotation['image_id']
        image_info = images[image_id]
        image_width = image_info['width']
        image_height = image_info['height']
        image_name = image_info['file_name']

        category_id = annotation['category_id']
        bbox = annotation['bbox']
        x_center = (bbox[0] + bbox[2] / 2) / image_width
        y_center = (bbox[1] + bbox[3] / 2) / image_height
        width = bbox[2] / image_width
        height = bbox[3] / image_height

        label_file = os.path.join(output_dir, os.path.splitext(image_name)[0] + '.txt')
        with open(label_file, 'a') as f:
            f.write(f"{category_id} {x_center} {y_center} {width} {height}\n")

# 数据集路径
coco_train_file = 'dataset/annotations/train.json'
coco_val_file = 'dataset/annotations/val.json'
image_dir = 'dataset/images/train'
output_dir = 'dataset/labels/train'

os.makedirs(output_dir, exist_ok=True)

# 转换训练集
convert_coco_to_yolo(coco_train_file, image_dir, output_dir)

# 转换验证集
image_dir = 'dataset/images/val'
output_dir = 'dataset/labels/val'
os.makedirs(output_dir, exist_ok=True)
convert_coco_to_yolo(coco_val_file, image_dir, output_dir)
```

### 4. 创建数据配置文件

YOLOv8需要一个数据配置文件来指定数据集的路径和其他相关信息。创建一个名为`mine_fields.yaml`的文件，内容如下：

```yaml
# Mine Fields Dataset Configuration

# Path to the dataset directory
path: ./dataset

# Training and validation image directories
train: images/train
val: images/val

# Number of classes
nc: 4

# Class names
names:
  0: 铁矿
  1: 铜矿
  2: 金矿
  3: 煤矿
```

### 5. 训练目标检测模型

使用YOLOv8进行训练非常简单。你可以使用以下命令来启动训练：

```bash
yolo train data=mine_fields.yaml model=yolov8n.pt epochs=100 imgsz=800
```

解释：
- `data=mine_fields.yaml`: 指定数据配置文件。
- `model=yolov8n.pt`: 使用预训练的YOLOv8小模型（`yolov8n`）。你可以选择其他大小的模型，如`yolov8s`、`yolov8m`、`yolov8l`或`yolov8x`。
- `epochs=100`: 训练的轮数。
- `imgsz=800`: 图像的尺寸。

### 6. 训练分割模型

我们将使用DeepLabV3+进行分割任务。首先，确保你已经安装了`segmentation-models-pytorch`库。

```bash
pip install segmentation-models-pytorch
```

接下来，编写一个简单的脚本来训练分割模型。

```python
import os
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import segmentation_models_pytorch as smp

# 数据集类
class MineFieldDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.image_files = os.listdir(image_dir)

    def __len__(self):
        return len(self.image_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.image_files[idx])
        mask_path = os.path.join(self.mask_dir, self.image_files[idx].replace('.jpg', '.png'))

        image = cv2.imread(img_path)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask = cv2.imread(mask_path, 0)

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask

# 数据增强
transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((800, 800)),
    transforms.ToTensor(),
])

# 创建数据集
train_dataset = MineFieldDataset(image_dir='dataset/images/train', mask_dir='dataset/masks/train', transform=transform)
val_dataset = MineFieldDataset(image_dir='dataset/images/val', mask_dir='dataset/masks/val', transform=transform)

# 创建数据加载器
train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=4)

# 创建模型
model = smp.DeepLabV3Plus(encoder_name='resnet34', encoder_weights='imagenet', in_channels=3, classes=4)
model = model.cuda()

# 定义损失函数和优化器
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# 训练函数
def train(model, dataloader, criterion, optimizer, device):
    model.train()
    running_loss = 0.0
    for images, masks in tqdm(dataloader, desc='Training'):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(dataloader)

# 验证函数
def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for images, masks in tqdm(dataloader, desc='Validating'):
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks)

            running_loss += loss.item()

    return running_loss / len(dataloader)

# 训练和验证
num_epochs = 100
for epoch in range(num_epochs):
    train_loss = train(model, train_loader, criterion, optimizer, 'cuda')
    val_loss = validate(model, val_loader, criterion, 'cuda')

    print(f'Epoch [{epoch+1}/{num_epochs}], Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}')
```

### 7. 评估模型

训练完成后，你可以使用以下命令来评估模型在验证集上的性能：

```bash
yolo val data=mine_fields.yaml model=runs/detect/train/weights/best.pt imgsz=800
```

解释：
- `data=mine_fields.yaml`: 指定数据配置文件。
- `model=runs/detect/train/weights/best.pt`: 指定训练过程中保存的最佳模型权重文件。
- `imgsz=800`: 图像的尺寸。

### 8. 可视化预测结果

你可以使用以下Python代码来可视化模型的预测结果：

```python
import cv2
import torch
from ultralytics import YOLO

# 加载模型
model = YOLO('runs/detect/train/weights/best.pt')

# 读取图像
image_path = 'dataset/images/val/your_image.jpg'
image = cv2.imread(image_path)

# 进行预测
results = model(image)

# 可视化预测结果
for result in results:
    boxes = result.boxes.xyxy
    confidences = result.boxes.conf
    class_ids = result.boxes.cls

    for box, conf, class_id in zip(boxes, confidences, class_ids):
        x1, y1, x2, y2 = map(int, box)
        label = model.names[int(class_id)]
        confidence = float(conf)

        # 绘制边界框
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
        text = f'{label}: {confidence:.2f}'
        cv2.putText(image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# 显示图像
cv2.imshow('Prediction', image)
cv2.waitKey(0)
cv2.destroyAllWindows()
```

### 9. 总结

以上步骤提供了一个完整的框架，用于使用YOLOv8进行高精度露天矿场的目标检测和使用DeepLabV3+进行分割任务。代码包括数据准备、标签转换、模型训练、评估和结果可视化等多个步骤。
