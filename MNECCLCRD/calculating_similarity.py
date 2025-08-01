import numpy as np
import copy
import pandas as pd

'''Calculate the intra-edges in the topology graph '''

# positive samples in the test set to zero
def Preproces_Data(A, test_id):
    copy_A = A / 1
    for i in range(test_id.shape[0]):
        copy_A[int(test_id[i][0])][int(test_id[i][1])] = 0
    return copy_A

# GIPK
def calculate_kernel_bandwidth(A):
    IP_0 = 0
    for i in range(A.shape[0]):
        IP = np.square(np.linalg.norm(A[i]))
        # print(IP)
        IP_0 += IP
    lambd = 1/((1/A.shape[0]) * IP_0)
    return lambd

def calculate_GaussianKernel_sim(A):
    kernel_bandwidth = calculate_kernel_bandwidth(A)
    gauss_kernel_sim = np.zeros((A.shape[0],A.shape[0]))
    for i in range(A.shape[0]):
        for j in range(A.shape[0]):
            gaussianKernel = np.exp(-kernel_bandwidth * np.square(np.linalg.norm(A[i] - A[j])))
            gauss_kernel_sim[i][j] = gaussianKernel
            # print("gau",gauss_kernel_sim)
    return gauss_kernel_sim

# threshold function
def label_preprocess(sim_matrix, b):
    new_sim_matrix = np.zeros(shape=sim_matrix.shape)
    # print(lnc_sim_matrix.shape)
    for i in range(sim_matrix.shape[0]):
        for j in range(sim_matrix.shape[1]):
            if sim_matrix[i][j] >= b:
                new_sim_matrix[i][j] = 1

    return new_sim_matrix

def fuse_similarity(sim1, sim2, alpha, theta):
    fused_sim = alpha * sim1 + (1-alpha) * sim2
    fused_sim = label_preprocess(fused_sim, theta)
    return fused_sim

if __name__ == '__main__':

    a = 0.9  # CDA/(DR)DA=0.9; C(DR)I=0.5
    b = 0.6  # CDA=0.6; (DR)DA/C(DR)I=0.5

    'dataset'
    circ_dis = pd.read_excel("dataset/circRNA_disease_association.xlsx",header=None).values
    dr_dis = pd.read_excel("dataset/drug_disease_association.xlsx",header=None).values
    lnc_mi = pd.read_excel("dataset/circRNA_drug_association.xlsx",header=None).values
    print(circ_dis.shape,dr_dis.shape,lnc_mi.shape)


    "circRNA GIPK"
    circ_gau_1 = calculate_GaussianKernel_sim(circ_dis)
    circ_gau_2 = calculate_GaussianKernel_sim(circ_dr)
    circ_sim = fuse_similarity(circ_gau_1, circ_gau_2, a, b)
    np.savetxt("dataset/one_hot_circ_sim_" + str(a) + str(b) + ".txt", circ_sim)
    
    "drug GIPK"
    dr_gau_1 = calculate_GaussianKernel_sim(dr_dis)
    dr_gau_2 = calculate_GaussianKernel_sim(circ_dr.T)
    dr_sim = fuse_similarity(dr_gau_1, dr_gau_2, a, b)
    np.savetxt("dataset/one_hot_drug_sim_"+str(a) + str(b) +".txt", mi_sim)

    "disease GIPK"
    dis_gau_1 = calculate_GaussianKernel_sim(circ_dis.T)
    dis_gau_2 = calculate_GaussianKernel_sim(dr_dis.T)
    dis_sim = fuse_similarity(dis_gau_1, dis_gau_2, a, b)
    np.savetxt("dataset/one_hot_dis_sim_" + str(a) + str(b) + ".txt", dis_sim)









