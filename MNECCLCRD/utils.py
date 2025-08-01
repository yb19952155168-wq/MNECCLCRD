import numpy as np
import scipy.sparse as sp
import torch

# positive samples in the test set to zero
def Preproces_Data(A, test_id):
    copy_A = A / 1
    for i in range(test_id.shape[0]):
        copy_A[int(test_id[i][0])][int(test_id[i][1])] = 0
    return copy_A

# construct topology graph
def construct_structure_graph(circRNA_disease,  drug_disease, circRNA_drug, circRNA_sim, drug_sim, disease_sim):
    circ_dis_sim = np.hstack((circRNA_sim, circRNA_disease, circRNA_drug))

    dis_circ_sim = np.hstack((circRNA_disease.T, disease_sim, drug_disease.T))
    
    dr_circ_dis = np.hstack((circRNA_drug.T, drug_disease, drug_sim))

    matrix_A = np.vstack((circ_dis_sim,dis_circ_sim,dr_circ_dis))
    
    return matrix_A

# construct feature graph
def construct_feature_graph(circRNA, drug, disease):
    circ_shape = circRNA.shape[0]
    dr_shape = drug.shape[0]
    dis_shape = disease.shape[0]
    circ_dis_dr = np.hstack((circRNA, np.zeros((circ_shape,dis_shape)), np.zeros((circ_shape,dr_shape))))
    dis_circ_dr = np.hstack((np.zeros((dis_shape,circ_shape)), disease, np.zeros((dis_shape,dr_shape))))
    dr_circ_dis = np.hstack((np.zeros((dr_shape,circ_shape)), np.zeros((dr_shape,dis_shape)), drug))
    matrix_A = np.vstack((circ_dis_dr, dis_circ_dr, dr_circ_dis))
    #print(matrix_A)
    return matrix_A
def construct_association_graph(circRNA_disease,  drug_disease, circRNA_drug):
    circ_sim = np.hstack((np.zeros((circRNA_disease.shape[0],circRNA_disease.shape[0])) , circRNA_disease, circRNA_drug))

    dis_sim = np.hstack((circRNA_disease.T, np.zeros((circRNA_disease.shape[1],circRNA_disease.shape[1])), drug_disease.T))

    dr_sim = np.hstack((circRNA_drug.T, drug_disease, np.zeros((drug_disease.shape[0],drug_disease.shape[0]))))

    matrix_A = np.vstack((circ_sim, dis_sim, dr_sim))

    return matrix_A
def laplacian_norm(adj):
    adj += np.eye(adj.shape[0])   # add self-loop
    degree = np.array(adj.sum(1))
    D = []
    for i in range(len(degree)):
        if degree[i] != 0:
            de = np.power(degree[i], -0.5)
            D.append(de)
        else:
            D.append(0)
    degree = np.diag(np.array(D))
    norm_A = degree.dot(adj).dot(degree)

    return norm_A

def row_normalize(mx):
    rowsum = np.array(mx.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    mx = r_mat_inv.dot(mx)
    return mx

