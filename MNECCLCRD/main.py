import torch
import numpy as np
from parms_setting import settings
from data_preprocess import load_data
from train import train_model
import os
import random
import numpy as np
import matplotlib.pyplot as plt
import sys
import pandas as pd
import seaborn as sns
from sklearn.datasets import make_blobs
from sklearn.manifold import TSNE
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve, average_precision_score, f1_score, auc

os.environ["CUDA_VISIBLE_DEVICES"] = "2"

def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# parameters setting
args = settings()
set_global_seed(args.seed)


args.cuda = not args.no_cuda and torch.cuda.is_available()

data_s, data_f, train_loader, test_loader ,association,s_adj,f_adj = load_data(args, n_splits=5)
auroc_test = 0
prc_test = 0
f1_test = 0
emb_test = np.zeros([1531, 128])


all_fpr_tpr = []
all_precision_recall = []
auroc_scores = []
aupr_scores = []
for fold, (train_loader, test_loader) in enumerate(zip(train_loader, test_loader)):

    print(f"Training on fold {fold+1}")
    auc,aupr, f1 , emb, y_true, y_score = train_model(data_s, data_f, train_loader, test_loader, args ,association,s_adj,f_adj)
    emb_test = emb_test + emb.cpu().numpy()
    auroc_test  = auroc_test + auc
    prc_test = prc_test + aupr
    f1_test = f1_test + f1
    
    fpr, tpr, _ = roc_curve(y_true, y_score)
    precision, recall, _ = precision_recall_curve(y_true, y_score)
    all_fpr_tpr.append((fpr, tpr))
    all_precision_recall.append((precision, recall))
    auroc_scores.append(auc)
    aupr_scores.append(aupr)

print('total_auroc_test: {:.4f}'.format(auroc_test/5),
      'total_auprc_test: {:.4f}'.format(prc_test/5),
      'total_f1_test: {:.4f}'.format(f1_test/5) )



