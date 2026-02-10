import torch
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam import GradCAM

def reshape_swin_transform(tensor, height=7, width=7):
    result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def reshape_vit_transform(tensor, height=14, width=14): # Deit은 토큰이 2개라 그거 수정.
    # 토큰 개수에 따라 자동으로 처리 (ViT=1개 제거, DeiT=2개 제거)
    seq_len = tensor.size(1)
    num_patches = height * width
    
    # 남겨야 할 패치 수(196)와 현재 길이의 차이를 계산해서 앞부분 제거
    if seq_len > num_patches:
        tokens_to_remove = seq_len - num_patches
        result = tensor[:, tokens_to_remove:, :].reshape(tensor.size(0), height, width, tensor.size(2))
    else:
        result = tensor.reshape(tensor.size(0), height, width, tensor.size(2))
        
    result = result.transpose(2, 3).transpose(1, 2)
    return result

def get_Attention_all(x, y, model, model_name):
    # 모델 리스트나 래퍼가 들어올 경우 실제 모델 추출
    if isinstance(model, list):
        model = model[0]
    
    # DataParallel이나 Wrapper 처리
    if hasattr(model, 'module'):
        model = model.module
    if hasattr(model, 'model'): # NormalizationWrapper 등
        model = model.model

    # 타겟 레이어 설정
    if 'deit' in model_name:
        target_layers = [model.blocks[-1].norm1]
    elif 'vit' in model_name:
        target_layers = [model.blocks[-1].norm1]
    elif 'res18' in model_name:
        # timm ResNet 구조 대응 (layer4)
        target_layers = [model.layer4[-1]]
    elif 'incv3' in model_name:
        # timm Inception 구조 대응 (Mixed_7b 등 확인 필요, 여기선 일반적인 끝단)
        # timm inception_v3는 보통 Mixed_7c 등을 가짐. 안전하게 마지막 블록 지정
        target_layers = [model.Mixed_7c] if hasattr(model, 'Mixed_7c') else [list(model.children())[-3]]
    else:
        # Fallback: 마지막 레이어 직전
        target_layers = [list(model.children())[-1]]

    targets = [ClassifierOutputTarget(t.item()) for t in y]
    
    # GradCAM 설정
    if 'vit' in model_name or 'deit' in model_name:
        cam = GradCAM(model=model, target_layers=target_layers, reshape_transform=reshape_vit_transform)
    else:
        cam = GradCAM(model=model, target_layers=target_layers)
        
    grayscale_cams = cam(input_tensor=x, targets=targets, aug_smooth=True)
    
    masks = []
    for i in range(len(grayscale_cams)):
        mask = torch.from_numpy(grayscale_cams[i, :]).to(x.device)
        mask = mask.unsqueeze(0).repeat(3, 1, 1) # [3, H, W]
        masks.append(mask)
        
    att = torch.stack(masks)
    return att

def get_att_mask(x, y, model, threshold, model_name):
    try:
        att = get_Attention_all(x, y, model, model_name)
        attention = att.clone()
        attention[attention > threshold] = 1.0
        attention[attention <= threshold] = 0.0
        return attention
    except Exception as e:
        # 에러 발생 시 마스크 없이 진행 (Fallback)
        print(f"Attention Mask Error: {e}")
        return torch.ones_like(x)