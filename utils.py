import numpy as np

def setup_seed(seed):
    import random
    import os
    import torch
    
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def print_metrics(metrics_dict, epoch=None):
    if epoch is not None:
        print(f"Epoch {epoch} Results:")

    for key, value in metrics_dict.items():
        if isinstance(value, float): print(f"  {key}: {value:.4f}")
        else: print(f"  {key}: {value}")