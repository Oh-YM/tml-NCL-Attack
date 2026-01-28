import torch
import timm
import os
from .wrapper import NormalizationWrapper

def load_source_models(train_method, device):
    print(f">> Loading {train_method} Source Models...")
    model_map = {
        'ResNet-18': 'resnet18.a1_in1k', 
        'Inception-v3': 'inception_v3.tv_in1k', 
        'ViT-Tiny': 'vit_tiny_patch16_224.augreg_in21k', 
        'DeiT-Tiny': 'deit_tiny_patch16_224.fb_in1k'
    }
    models = []
    
    # 경로 설정
    if train_method == 'Standard': base_dir = './checkpoints/imagenet/standard'
    elif train_method == 'NCL': base_dir = './checkpoints/imagenet/ncl'
    elif train_method == 'EAT': base_dir = './checkpoints/imagenet/eat'
    
    for name, tag in model_map.items():
        m = timm.create_model(tag, pretrained=True, num_classes=1000)
        if train_method != 'Standard':
            suffix = "_ncl.pth" if train_method == 'NCL' else "_eat.pth"
            p = os.path.join(base_dir, f"{name}{suffix}")
            if os.path.exists(p): 
                m.load_state_dict(torch.load(p, map_location=device), strict=False)
            else: 
                print(f"Warning: Checkpoint not found at {p}")
        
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
    print(f">> Loading Victim: {name}")
    try:
        m = timm.create_model(map_dict.get(name, 'resnet50.a1_in1k'), pretrained=True, num_classes=1000)
    except Exception as e:
        print(f"⚠️ Warning: Failed to load {name}. Fallback to standard ResNet-50.")
        m = timm.create_model('resnet50.a1_in1k', pretrained=True, num_classes=1000)

    return NormalizationWrapper(m, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]).to(device).eval()