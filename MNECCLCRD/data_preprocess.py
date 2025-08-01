from sklearn.model_selection import KFold
from torch_geometric.data import Data
from torch.utils.data import Dataset, DataLoader
from utils import *
import numpy as np
import torch
import scipy.sparse as sp
from parms_setting import settings
import pandas as pd
import random

class Data_class(Dataset):
    def __init__(self, triple):
        self.entity1 = triple[:, 0]
        self.entity2 = triple[:, 1]
        self.label = triple[:, 2]

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        return self.label[index], (self.entity1[index], self.entity2[index])

def seed_worker(worker_id):
    worker_seed = args.seed % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)
    torch.manual_seed(worker_seed)

def load_data(args, n_splits=5):
    # parameters setting
    """ 5-fold cross-validation"""
    print(f'Loading {args.in_file} seed{args.seed} dataset...')
    positive = np.loadtxt(args.in_file, dtype=np.int64)

    link_size = int(positive.shape[0])  #
    np.random.seed(args.seed)
    np.random.shuffle(positive)
    positive = positive[:link_size]

    negative_all = np.loadtxt(args.neg_sample, dtype=np.int64)
    np.random.shuffle(negative_all)
    negative = np.asarray(negative_all[:(positive.shape[0])])
    print(f"Positive examples: {positive.shape[0]}, Negative examples: {negative.shape[0]}.")

    positive = np.concatenate([positive, np.ones(positive.shape[0], dtype=np.int64).reshape(-1, 1)], axis=1)
    negative = np.concatenate([negative, np.zeros(negative.shape[0], dtype=np.int64).reshape(-1, 1)], axis=1)

    all_data = np.vstack((positive, negative))
    # print("all_data",all_data.shape)

    # Initialize KFold
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=args.seed)

    # Prepare data structures for cross-validation
    cv_train_loaders = []
    cv_test_loaders = []

    for train_index, test_index in kf.split(all_data):
        train_data = all_data[train_index]
        test_data = all_data[test_index]

        train_positive = train_data[train_data[:, 2] == 1][:, :2]

        # Construct adjacency (use the same logic as before) 

        if args.task_type == 'DDA':
            m_d = sp.coo_matrix((np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                                shape=(218, 1042), dtype=np.float32)
            # print("adj: ",np.sum(l_d),l_d)
            m_d = m_d.toarray()
            l_d = np.loadtxt('dataset/circRNA_disease_association.txt')
            l_m = np.loadtxt('dataset/circRNA_drug_association.txt')

            a = 0.8
            b = 0.5
            l_l_t = np.loadtxt("dataset/one_hot_circ_sim_" + str(a) + str(b) + ".txt")
            m_m_t = np.loadtxt("dataset/one_hot_drug_sim_" + str(a) + str(b) + ".txt")
            d_d_t = np.loadtxt("dataset/one_hot_dis_sim_" + str(a) + str(b) + ".txt")

            l_l_f = np.loadtxt("dataset/circ_att_graph.txt")  # 271 , 271
            m_m_f = np.loadtxt("dataset/drug_att_graph.txt")  # 218 , 218
            d_d_f = np.loadtxt("dataset/dis_att_graph.txt")  # 1042 , 1042
            

        if args.task_type == 'CDRA':
            l_m = sp.coo_matrix((np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                                shape=(271, 218), dtype=np.float32)

            # print("adj: ",np.sum(l_d),l_d)
            l_m = l_m.toarray()
            l_d = np.loadtxt('dataset/circRNA_disease_association.txt')
            m_d = np.loadtxt('dataset/drug_disease_association.txt')

            a = 0.5
            b = 0.2
            l_l_t = np.loadtxt("dataset/one_hot_circ_sim_" + str(a) + str(b) + ".txt")
            m_m_t = np.loadtxt("dataset/one_hot_drug_sim_" + str(a) + str(b) + ".txt")
            d_d_t = np.loadtxt("dataset/one_hot_dis_sim_" + str(a) + str(b) + ".txt")

            l_l_f = np.loadtxt("dataset/circ_att_graph.txt")  # 271 , 271
            m_m_f = np.loadtxt("dataset/drug_att_graph.txt")  # 218 , 218
            d_d_f = np.loadtxt("dataset/dis_att_graph.txt")  # 1042 , 1042
            
        s_adj = construct_structure_graph(l_d, m_d, l_m,  l_l_t, m_m_t, d_d_t) # l_l_t, m_m_t, d_d_t
        f_adj = construct_feature_graph( l_l_f, m_m_f, d_d_f)
        association = construct_association_graph(l_d,  m_d, l_m)
        np.savetxt("dataset/s_adj.txt", s_adj, fmt="%f")
        np.savetxt("dataset/f_adj.txt", f_adj, fmt="%d")
        np.savetxt("dataset/association.txt", association, fmt="%d")

        s_adj = laplacian_norm(s_adj)
        f_adj = laplacian_norm(f_adj)

        # Generating feature matrix
        np.random.seed(args.seed)
        features = np.random.normal(loc=0, scale=1, size=(s_adj.shape[0], args.dimensions))
        node_feature = row_normalize(features)

        # Adversarial nodes
        np.random.seed(args.seed)
        id = np.arange(node_feature.shape[0])
        id = np.random.permutation(id)
        shuf_feature = node_feature[id]

        # Build data loader
        params = {'batch_size': args.batch, 'shuffle': True, 'num_workers': args.workers, 'worker_init_fn': seed_worker, 'drop_last': True}

        training_set = Data_class(train_data)
        train_loader = DataLoader(training_set, **params)

        test_set = Data_class(test_data)
        test_loader = DataLoader(test_set, **params)

        cv_train_loaders.append(train_loader)
        cv_test_loaders.append(test_loader)

        # Construct edges
        edges_s = s_adj.nonzero()  #例如edges_s = (array([0, 2]), array([1, 3]))
        edge_index_s = torch.tensor(np.vstack((edges_s[0], edges_s[1])), dtype=torch.long)  # [[0, 2],  # 起点
                                                                                            #  [1, 3]]  # 终点

        edges_f = f_adj.nonzero()
        edge_index_f = torch.tensor(np.vstack((edges_f[0], edges_f[1])), dtype=torch.long)

        x = torch.tensor(node_feature, dtype=torch.float)
        shuf_feature = torch.tensor(shuf_feature, dtype=torch.float)

        data_s = Data(x=x, edge_index=edge_index_s)
        data_f = Data(x=shuf_feature, edge_index=edge_index_f)

    print('Loading finished!')
    return data_s, data_f, cv_train_loaders, cv_test_loaders , association ,s_adj,f_adj

args = settings()
load_data(args)