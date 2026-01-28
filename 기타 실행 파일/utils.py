import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset
import timm
import os
import random
import numpy as np

def seed_everything(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True

class NormalizationWrapper(nn.Module):
    def __init__(self, model, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))
        self.resize = transforms.Resize((224, 224), antialias=True)
    def forward(self, x): return self.model((self.resize(x) - self.mean) / self.std)

def load_source_models(train_method, device):
    print(f">> Loading {train_method} Source Models...")
    model_map = {'ResNet-18': 'resnet18.a1_in1k', 'Inception-v3': 'inception_v3.tv_in1k', 
                 'ViT-Tiny': 'vit_tiny_patch16_224.augreg_in21k', 'DeiT-Tiny': 'deit_tiny_patch16_224.fb_in1k'}
    models = []
    
    # ★ 경로 수정됨: 현재 폴더(.) 기준
    if train_method == 'Standard': base_dir = './checkpoints/imagenet/standard'
    elif train_method == 'NCL': base_dir = './checkpoints/imagenet/ncl'
    elif train_method == 'EAT': base_dir = './checkpoints/imagenet/eat'
    
    for name, tag in model_map.items():
        m = timm.create_model(tag, pretrained=True, num_classes=1000)
        if train_method != 'Standard':
            suffix = "_ncl.pth" if train_method == 'NCL' else "_eat.pth"
            p = os.path.join(base_dir, f"{name}{suffix}")
            if os.path.exists(p): m.load_state_dict(torch.load(p, map_location=device), strict=False)
            else: print(f"Warning: Checkpoint not found at {p}")
        models.append(NormalizationWrapper(m, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).to(device).eval())
    return models

def load_victim(name, device):
    map_dict = {
        'ResNet-50': 'resnet50.a1_in1k',
        'WRN101-2': 'wide_resnet101_2.tv_in1k',
        'BiT-50': 'resnetv2_50x1_bit.goog_in21k_ft_in1k',
        'ViT-B': 'vit_base_patch16_224.augreg_in21k_ft_in1k', 
        'DeiT-B': 'deit_base_patch16_224.fb_in1k', 
        'Swin-T': 'swin_tiny_patch4_window7_224.ms_in1k',
        'Adv-ResNet50': 'wide_resnet50_2.tv_in1k', 
        'ConvNeXt-B': 'convnext_base.fb_in1k',    
        'EfficientNet-B4': 'efficientnet_b4.ra2_in1k'
    }
    
    print(f">> Loading Victim: {name} (Mapped to: {map_dict.get(name, 'resnet50.a1_in1k')})")
    
    try:
        # 모델 생성 시도
        m = timm.create_model(map_dict.get(name, 'resnet50.a1_in1k'), pretrained=True, num_classes=1000)
    except Exception as e:
        print(f"⚠️ Warning: Failed to load {name}. Fallback to standard ResNet-50.")
        print(f"Error details: {e}")
        m = timm.create_model('resnet50.a1_in1k', pretrained=True, num_classes=1000)

    return NormalizationWrapper(m, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).to(device).eval()

def load_data(args):
    # ★ 경로 수정됨: args.dataset_path가 기본적으로 './data/imagenet'이 되도록 설정 필요
    transform = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor()])
    dataset = datasets.ImageFolder(os.path.join(args.dataset_path, 'val'), transform)
    if args.max_samples:
        random.seed(args.seed); indices = list(range(len(dataset))); random.shuffle(indices)
        dataset = Subset(dataset, indices[:args.max_samples])
    return DataLoader(dataset, batch_size=args.batch_size, num_workers=4)