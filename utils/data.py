# 데이터 로드

import os
import random
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset

def load_data(args):
    transform = transforms.Compose([
        transforms.Resize(256), 
        transforms.CenterCrop(224), 
        transforms.ToTensor(),
    ])
    # args.dataset_path는 main.py에서 전달받음
    dataset = datasets.ImageFolder(os.path.join(args.dataset_path, 'val'), transform)
    
    if args.max_samples:
        random.seed(args.seed)
        indices = list(range(len(dataset)))
        random.shuffle(indices)
        dataset = Subset(dataset, indices[:args.max_samples])
        
    return DataLoader(dataset, batch_size=args.batch_size, num_workers=4)