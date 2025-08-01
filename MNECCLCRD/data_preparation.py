import pandas as pd
import numpy as np

def construct_knn_graph(sim_matrix):
    num_nodes = sim_matrix.shape[0]
    knn_matrix = np.zeros((num_nodes, num_nodes))

    top_k = 20   # top-k nodes
    for i in range(num_nodes):
        sorted_indices = np.argsort(-sim_matrix[i, :])[:top_k]

        for j in sorted_indices:
            knn_matrix[i][j] = 1
            knn_matrix[j][i] = 1
    print(knn_matrix.shape, np.sum(knn_matrix))

    knn_matrix = knn_matrix - np.diag(np.diag(knn_matrix))
    #print(knn_matrix.shape, np.sum(knn_matrix))

    return knn_matrix

if __name__ == '__main__':

    # circRNA attribute graph
    circ_seq_sim = pd.read_excel('dataset/circ_seq_sim.xlsx',header=None).values
    circ_att_graph = construct_knn_graph(circ_seq_sim)
    np.savetxt("dataset/circ_att_graph.txt", circ_att_graph, fmt="%d")

    # drug attribute graph
    drug_str_sim = pd.read_excel('dataset/drug_str_sim.xlsx',header=None).values
    drug_att_graph = construct_knn_graph(drug_str_sim)
    np.savetxt("dataset/drug_att_graph.txt", drug_att_graph, fmt="%d")

    # disease attribute graph
    dis_sim_matrix1 = np.loadtxt("dataset/map/disSemanticSimilarity1.txt")
    dis_sim_matrix2 = np.loadtxt("dataset/map/disSemanticSimilarity2.txt")
    print((dis_sim_matrix1+dis_sim_matrix2).sum().sum())
    dis_att_graph = construct_knn_graph((dis_sim_matrix1+dis_sim_matrix2)/2)
    np.savetxt("dataset/dis_att_graph.txt",dis_att_graph,fmt="%d")

