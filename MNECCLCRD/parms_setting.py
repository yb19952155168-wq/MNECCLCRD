import argparse

def settings():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed. Default is 0.')

    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disables CUDA training.')

    parser.add_argument('--workers', type=int, default=0,
                        help='Number of parallel workers. Default is 0.')

    parser.add_argument('--in_file', default="dataset/DDA.edgelist",
                        help='Path to data fold. e.g., data/DDA.edgelist')

    parser.add_argument('--neg_sample', default="dataset/no_DDA.edgelist",
                        help='Path to data fold. e.g., data/no_DDA.edgelist')

    parser.add_argument('--task_type', default="DDA", choices=['CDRA','DDA'],# task type
                        help='Initial prediction task type. Default is DDA.')

    # Training settings
    parser.add_argument('--lr', type=float, default=3e-5,  
                        help='Initial learning rate. Default is 5e-4.')

    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate. Default is 0.5.')

    parser.add_argument('--weight_decay', default=1e-5 ,#5e-4
                        help='Weight decay (L2 loss on parameters) Default is 5e-4.')

    parser.add_argument('--batch', type=int, default=45,
                        help='Batch size. Default is 25.')

    parser.add_argument('--epochs', type=int, default=10,
                        help='Number of epochs to train. Default is 80.')

    parser.add_argument('--loss_ratio1', type=float, default=0.01)  # LDA：1，MDA and LMI：0.1

    # model parameter setting
    parser.add_argument('--dimensions', type=int, default=1024)

    parser.add_argument('--hidden1', default=256)

    parser.add_argument('--hidden2', default=128)

    parser.add_argument('--decoder1', default=512)

    args = parser.parse_args()

    return args