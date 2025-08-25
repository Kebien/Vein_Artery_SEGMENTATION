import torch
def get_accuracy(SR, GT, threshold=0.5):
    SR = SR > threshold
    GT = (GT == 1)  
    SR = torch.tensor(SR) if not isinstance(SR, torch.Tensor) else SR
    GT = torch.tensor(GT) if not isinstance(GT, torch.Tensor) else GT
    
    
    if len(SR.shape) == 4:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2) * SR.size(3)
    elif len(SR.shape) == 3:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2)
    elif len(SR.shape) == 2:
        tensor_size = SR.size(0) * SR.size(1)
    else:
        raise ValueError("Dimensiones de SR no soportadas.")
    
    corr = torch.sum(SR == GT)
    acc = float(corr) / float(tensor_size)
    return acc

def get_sensitivity(SR, GT, threshold=0.5):
    SR = SR > threshold
    GT = (GT == 1)
    
    SR = torch.tensor(SR) if not isinstance(SR, torch.Tensor) else SR
    GT = torch.tensor(GT) if not isinstance(GT, torch.Tensor) else GT
    
    if len(SR.shape) == 4:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2) * SR.size(3)
    elif len(SR.shape) == 3:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2)
    elif len(SR.shape) == 2:
        tensor_size = SR.size(0) * SR.size(1)
    else:
        raise ValueError("Dimensiones de SR no soportadas.")
    
    TP = ((SR == 1) & (GT == 1)).float()
    FN = ((SR == 0) & (GT == 1)).float()

    SE = float(torch.sum(TP)) / (float(torch.sum(TP + FN)) + 1e-6)
    return SE

def get_specificity(SR, GT, threshold=0.5):
    SR = SR > threshold
    GT = (GT == 1)
    
    SR = torch.tensor(SR) if not isinstance(SR, torch.Tensor) else SR
    GT = torch.tensor(GT) if not isinstance(GT, torch.Tensor) else GT
    
    
    if len(SR.shape) == 4:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2) * SR.size(3)
    elif len(SR.shape) == 3:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2)
    elif len(SR.shape) == 2:
        tensor_size = SR.size(0) * SR.size(1)
    else:
        raise ValueError("Dimensiones de SR no soportadas.")
    
    TN = ((SR == 0) & (GT == 0)).float()
    FP = ((SR == 1) & (GT == 0)).float()

    SP = float(torch.sum(TN)) / (float(torch.sum(TN + FP)) + 1e-6)
    return SP

def get_precision(SR, GT, threshold=0.5):
    SR = SR > threshold
    GT = (GT == 1)
    
    SR = torch.tensor(SR) if not isinstance(SR, torch.Tensor) else SR
    GT = torch.tensor(GT) if not isinstance(GT, torch.Tensor) else GT
    
    if len(SR.shape) == 4:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2) * SR.size(3)
    elif len(SR.shape) == 3:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2)
    elif len(SR.shape) == 2:
        tensor_size = SR.size(0) * SR.size(1)
    else:
        raise ValueError("Dimensiones de SR no soportadas.")
    
    TP = ((SR == 1) & (GT == 1)).float()
    FP = ((SR == 1) & (GT == 0)).float()

    PC = float(torch.sum(TP)) / (float(torch.sum(TP + FP)) + 1e-6)
    return PC

def get_F1(SR, GT, threshold=0.5):
    SE = get_sensitivity(SR, GT, threshold)
    PC = get_precision(SR, GT, threshold)

    F1 = 2 * SE * PC / (SE + PC + 1e-6)
    return F1

def get_JS(SR, GT, threshold=0.5):
    SR = SR > threshold
    GT = (GT == 1)
    
    SR = torch.tensor(SR) if not isinstance(SR, torch.Tensor) else SR
    GT = torch.tensor(GT) if not isinstance(GT, torch.Tensor) else GT
    
    
    if len(SR.shape) == 4:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2) * SR.size(3)
    elif len(SR.shape) == 3:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2)
    elif len(SR.shape) == 2:
        tensor_size = SR.size(0) * SR.size(1)
    else:
        raise ValueError("Dimensiones de SR no soportadas.")
    
    Inter = torch.sum((SR + GT) == 2).float()
    Union = torch.sum((SR + GT) >= 1).float()

    JS = float(Inter) / (float(Union) + 1e-6)
    return JS

def get_DC(SR, GT, threshold=0.5):
    SR = SR > threshold
    GT = (GT == 1)
    
    SR = torch.tensor(SR) if not isinstance(SR, torch.Tensor) else SR
    GT = torch.tensor(GT) if not isinstance(GT, torch.Tensor) else GT

    if len(SR.shape) == 4:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2) * SR.size(3)
    elif len(SR.shape) == 3:
        tensor_size = SR.size(0) * SR.size(1) * SR.size(2)
    elif len(SR.shape) == 2:
        tensor_size = SR.size(0) * SR.size(1)
    else:
        raise ValueError("Dimensiones de SR no soportadas.")
    
    Inter = torch.sum((SR + GT) == 2).float()
    DC = float(2 * Inter) / (float(torch.sum(SR) + torch.sum(GT)) + 1e-6)
    return DC
