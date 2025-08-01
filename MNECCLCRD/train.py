import copy
import time
import torch
import numpy as np
import torch.nn as nn
import matplotlib.pyplot as plt
from utils import *
from layer import MVECCLCDD
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve, average_precision_score, f1_score, auc
import torch.nn.functional as F
from torch.optim.lr_scheduler import ChainedScheduler, LinearLR, StepLR

def SymmetricContrastiveLoss(view1, view2, neg_samples=5,temperature=0.5,p=0.01,lambda_param=0.01):
    pos_sim = F.cosine_similarity(view1, view2, dim=-1) / temperature  # s⁺ = φ(z', z'') / τ

    shuffled_indices = torch.randperm(view2.size(0))
    
    shuffled_view2 = view2[shuffled_indices]
    neg_sim = F.cosine_similarity(view1, shuffled_view2, dim=-1) / temperature  # s⁻ = φ(z', z_j'') / τ

    term1 = - torch.exp(p * pos_sim) / p
    term2 = (lambda_param * (-torch.exp(pos_sim) + torch.sum(torch.exp(neg_sim))) ** p) / p
    scl_loss = term1 + term2
    return (-0.001)*scl_loss.mean()

def train_model( data_s, data_f, train_loader, test_loader, args , association,s_adj,f_adj):
    y_true = []
    y_score = []
    
    model = MVECCLCDD(in_dim = args.dimensions, hid_dim= args.hidden1, out_dim = args.hidden2, decoder1=args.decoder1)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    m = torch.nn.Sigmoid() # -1,1
    loss_fct = torch.nn.BCEWithLogitsLoss()  #
    loss_node = torch.nn.BCELoss()


    loss_history = []
    if args.cuda:
        model.to("cuda")
        data_s.to("cuda")
        data_f.to("cuda")

    # Train model
    t_total = time.time()
    print('Start Training...')

    for epoch in range(args.epochs):
        t = time.time()
        print('-------- Epoch ' + str(epoch + 1) + ' --------')
        y_pred_train = []
        y_label_train = []

        lbl_1 = torch.ones(1531 * 2)
        lbl_2 = torch.zeros(1531 * 2)
        lbl = torch.cat((lbl_1, lbl_2)).cuda()

        for i, (label, inp) in enumerate(train_loader):
            
            if args.cuda:
                label = label.cuda()
            model.train()
            optimizer.zero_grad()

            output, log , v1 , v2 , v3 , v4 ,emb= model(data_s, data_f, inp, association,s_adj,f_adj)
            log = torch.squeeze(m(log))
            loss_sgcl = SymmetricContrastiveLoss(v1,v2) + SymmetricContrastiveLoss(v3,v4)
            loss_class = loss_node(log, label.float())  #

            loss_constra = loss_fct(output, lbl)
            loss_train = loss_class + args.loss_ratio1 * (loss_sgcl)

            loss_train.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()
            torch.cuda.empty_cache()

            label_ids = label.to('cpu').numpy()
            y_label_train = y_label_train + label_ids.flatten().tolist()
            y_pred_train = y_pred_train + log.flatten().tolist()

            if i % 100 == 0:  #
                print('epoch: ' + str(epoch + 1) + '/ iteration: ' + str(i + 1) + '/ loss_train: ' + str(
                    loss_train.cpu().detach().numpy()))
        roc_train = roc_auc_score(y_label_train, y_pred_train)

        print('epoch: {:04d}'.format(epoch + 1),
                  'loss_train: {:.4f}'.format(loss_train.item()),
                  'auroc_train: {:.4f}'.format(roc_train),
                  'time: {:.4f}s'.format(time.time() - t))

        if hasattr(torch.cuda, 'empty_cache'):
            torch.cuda.empty_cache()

    print("Optimization Finished!")
    print("Total time elapsed: {:.4f}s".format(time.time() - t_total))

    # Testing
    auroc_test, prc_test, f1_test, loss_test, emb = test(model, test_loader, data_s, data_f, args,association,s_adj,f_adj, y_true, y_score)
    print('loss_test: {:.4f}'.format(loss_test.item()), 'auroc_test: {:.4f}'.format(auroc_test),
          'auprc_test: {:.4f}'.format(prc_test), 'f1_test: {:.4f}'.format(f1_test))

    precision, recall, _ = precision_recall_curve(y_true, y_score)
    aupr = auc(recall, precision)

    return auroc_test,prc_test,f1_test,emb, y_true, y_score 


def test(model, loader, data_s, data_f, args ,association,s_adj,f_adj, y_true, y_score):
    m = torch.nn.Sigmoid()
    loss_fct = torch.nn.BCEWithLogitsLoss()
    loss_node = torch.nn.BCELoss()

    lbl_1 = torch.ones(1531 * 2)
    lbl_2 = torch.zeros(1531 * 2)
    lbl = torch.cat((lbl_1, lbl_2)).cuda()

    inp_id0 = []
    inp_id1 = []

    model.eval()
    y_pred = []
    y_label = []

    with torch.no_grad(), torch.no_grad():
        for i, (label, inp) in enumerate(loader):
            inp_id0.append(inp[0])
            inp_id1.append(inp[1])

            if args.cuda:
                label = label.cuda()

            output, log , v1 , v2 , v3 , v4 , emb= model(data_s, data_f, inp , association,s_adj,f_adj)
            log = torch.squeeze(m(log))
            loss_class = loss_node(log, label.float())
            loss_sgcl = SymmetricContrastiveLoss(v1,v2) + SymmetricContrastiveLoss(v3,v4)
            loss_constra = loss_fct(output, lbl)

            loss = loss_class + args.loss_ratio1 * (loss_sgcl)

            label_ids = label.to('cpu').numpy()
            y_label = y_label + label_ids.flatten().tolist()
            y_pred = y_pred + log.flatten().tolist()
            outputs = np.asarray([1 if i else 0 for i in (np.asarray(y_pred) >= 0.5)])
            y_score.extend(log.cpu().numpy())
            y_true.extend(label.cpu().numpy())

    return roc_auc_score(y_label, y_pred), average_precision_score(y_label, y_pred), f1_score(y_label, outputs), loss , emb


