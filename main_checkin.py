import os
os.environ["TORCH_USE_CUDA_DSA"] = "1"
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.utils.data.distributed

from torch.autograd import Variable
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader

# Import the EAMNet model and metrics functions
from models.model_checkin import EAGONet
from utils.utils_metrics import normalized_root_mean_squared_error, common_part_of_commuters, spearmanr_correlation, symmetric_mean_absolute_percentage_error
from Optim import Optim

# Function to de-normalize interaction matrix using min and max values from the batch
def de_normalized(interaction_matrix, batch):
    return interaction_matrix * (batch.max_value.cuda() - batch.min_value.cuda()) + batch.min_value.cuda()

# Loss function using CrossEntropyLoss
def loss_function(truth, predict):
    RECON = criterion(predict, truth)
    return RECON

# Utility function to create a directory if it doesn't exist
def make_dir(path, dic_name):
    path = os.path.join(path, dic_name)
    is_dir_exist = os.path.exists(path)
    if is_dir_exist:
        print("----Directory already exists----")
    else:
        os.mkdir(path)
        print("----Directory created successfully----")
    return path

# Function to compute multiple evaluation metrics
def compute_metric(p, r):
    cpc = common_part_of_commuters(p, r)
    s_corr = spearmanr_correlation(p.flatten(), r.flatten())
    smape = symmetric_mean_absolute_percentage_error(p.flatten(), r.flatten())
    nrmse = normalized_root_mean_squared_error(p, r)
    return cpc, s_corr, smape, nrmse

# Function to calculate metrics for segments of the data
def calculate_segment_metrics(predicted_values, real_values, num_segments=5):
    """
    Divide the arrays into a specified number of segments, sorted in descending order by value,
    then calculate the metrics for each segment.

    Parameters:
    - real_values: Array of actual values.
    - predicted_values: Array of predicted values.
    - num_segments: Number of segments to divide the data into, default is 5.

    Returns:
    - segment_metrics: A list of metrics for each segment, formatted as [sub_metrics1, sub_metrics2, ...].
    """
    num_elements_per_segment = len(real_values) // num_segments
    sorted_indices = np.argsort(real_values)[::-1]

    segments = []
    for i in range(3):  # Use 3 segments for evaluation
        start_index = i * num_elements_per_segment
        end_index = (i + 1) * num_elements_per_segment
        segment_indices = sorted_indices[start_index:end_index]

        real_segment = real_values[segment_indices]
        predicted_segment = predicted_values[segment_indices]

        segments.append([predicted_segment, real_segment])

    return segments

# Function to evaluate the model on the test or validation dataset
def evaluate(dataloader_node, model, mode):
    """
    Function to evaluate or test the model.

    :param dataloader_node: DataLoader for test or validation data.
    :param model: The model to evaluate.
    :param mode: The evaluation mode, either "test" or "validation".
    """
    model.eval()
    
    real_checkin = []
    predicted_checkin = []

    for batch_1 in dataloader_node:
        # Load node attributes and edge information to CUDA
        node_attr = Variable(batch_1.x).cuda().float()
        edge_index = Variable(batch_1.edge_index).cuda().long()
        edge_attr = Variable(batch_1.edge_attr).cuda().float()

        # Prepare node feature repeats and concatenate features for edge attributes
        repeat_features = node_attr.unsqueeze(1).repeat(1, node_attr.shape[0], 1)
        node_cat_features = torch.cat([repeat_features, repeat_features.permute(1, 0, 2)], dim=-1)
        edge_attr = torch.concat([node_cat_features, edge_attr], dim=-1)

        # Pass the features through the model to get the predicted check-in values
        checkin_prediction = model(node_input_x=node_attr, edge_input_x=edge_attr, adjacency_index=edge_index)

        # De-normalize the ground truth and predicted check-in values
        checkin_gt = Variable(batch_1.y).cuda().float()
        checkin_gt = de_normalized(checkin_gt, batch_1)
        checkin_prediction = de_normalized(checkin_prediction, batch_1)

        # Append the real and predicted check-in values for final evaluation
        real_checkin.append(checkin_gt.cpu().numpy())
        predicted_checkin.append(checkin_prediction.cpu().detach().numpy())

        # Save results if in test mode
        if mode == "test":
            npy_path = make_dir(make_dir(make_dir(path_result, "results_csv"), batch_1.graph_index[0]), batch_1.flow_date[0])
            np.savetxt(os.path.join(npy_path, "prediction.csv"), checkin_prediction.cpu().data.numpy())
            np.savetxt(os.path.join(npy_path, "truth.csv"), checkin_gt.cpu().data.numpy())

    # Initialize metric lists
    metrics_lists = [0, 0, 0, 0]
    if mode == "test":
        segment_metrics = [[0, 0, 0, 0] for _ in range(3)]  # For 3 segments

    # Metrics labels
    metrics_str_lists = ["CPC", "S_CORR", "SMAPE", "NRMSE"]

    # Compute metrics for the whole dataset
    for p, r in zip(predicted_checkin, real_checkin):
        sub_metrics = compute_metric(p, r)
        metrics_lists = [i + j for i, j in zip(metrics_lists, sub_metrics)]

        # Calculate metrics for segments if in test mode
        if mode == "test":
            segments = calculate_segment_metrics(p, r)
            for index, segment in enumerate(segments):
                sub_metrics = compute_metric(segment[0], segment[1])
                segment_metrics[index] = [i + j for i, j in zip(segment_metrics[index], sub_metrics)]

    # Average the metrics across batches
    metrics_lists = [x / len(predicted_checkin) for x in metrics_lists]

    # For test mode, save segment metrics
    if mode == "test":
        segment_metrics = [[x / len(predicted_checkin) for x in segment] for segment in segment_metrics]
        with open(os.path.join(path_result, "results-EAMNet.txt"), "a") as result_file:
            result_file.write("The whole testing set\r\n")
            for string, value in zip(metrics_str_lists, metrics_lists):
                result_file.write("{}:{}\r\n".format(string, value))
            for i, segment in enumerate(segment_metrics, start=1):
                result_file.write(f"The {i}th segment set\r\n")
                for string, value in zip(metrics_str_lists, segment):
                    result_file.write("{}:{}\r\n".format(string, value))

    return tuple(metrics_lists)

# Function for training the model on the training dataset
def train(dataloader_node, model):
    """
    Function for training the model.

    :param dataloader_node: DataLoader for the training dataset.
    :param model: The model to train.
    """
    model.train()

    real_checkin = []
    predicted_checkin = []

    i = 1
    batch_loss = 0.0
    total_loss = 0.0

    for batch_1 in dataloader_node:
        if i % args.batch_size == 0 or i == len(train_lists):
            model.zero_grad()

        # Load node attributes and edge information to CUDA
        node_attr = Variable(batch_1.x).cuda().float()
        edge_index = Variable(batch_1.edge_index).cuda().long()
        edge_attr = Variable(batch_1.edge_attr).cuda().float()

        # Prepare node feature repeats and concatenate features for edge attributes
        repeat_features = node_attr.unsqueeze(1).repeat(1, node_attr.shape[0], 1)
        node_cat_features = torch.cat([repeat_features, repeat_features.permute(1, 0, 2)], dim=-1)
        edge_attr = torch.concat([node_cat_features, edge_attr], dim=-1)

        # Pass the features through the model to get the predicted check-in values
        checkin_prediction = model(node_input_x=node_attr, edge_input_x=edge_attr, adjacency_index=edge_index)

        # Get the ground truth check-in values and compute the loss
        checkin_gt = Variable(batch_1.y).cuda().float()
        interation_loss = loss_function(truth=checkin_gt, predict=checkin_prediction)
        batch_loss += interation_loss

        # Backpropagate and update model weights
        if i % args.batch_size == 0 or i == len(train_lists):
            batch_loss.backward()
            optimizer.step()
            total_loss += batch_loss.cpu().data.numpy()
            batch_loss = 0.0

        i += 1

        # De-normalize the ground truth and predicted check-in values
        checkin_gt = de_normalized(checkin_gt, batch_1)
        checkin_prediction = de_normalized(checkin_prediction, batch_1)

        # Append real and predicted check-in values for final evaluation
        real_checkin.append(checkin_gt.cpu().numpy())
        predicted_checkin.append(checkin_prediction.cpu().detach().numpy())

    # Compute and average metrics
    metrics_lists = [0, 0, 0, 0]
    for p, r in zip(predicted_checkin, real_checkin):
        sub_metrics = compute_metric(p, r)
        metrics_lists = [i + j for i, j in zip(metrics_lists, sub_metrics)]

    metrics_lists = [x / len(predicted_checkin) for x in metrics_lists]

    return total_loss, tuple(metrics_lists)



# Argument parser to handle input arguments from the command line
parser = argparse.ArgumentParser(description='EAMNet on Flow Generation')

### Hyper-parameters for training, model configuration, and dataset split
parser.add_argument('--train_p', type=float, default=0.6, help="The proportion of the training dataset")
parser.add_argument('--valid_p', type=float, default=0.2, help="The proportion of the validation dataset")
parser.add_argument('--epochs', type=int, default=5000, help='The upper limit for the number of epochs')
parser.add_argument('--batch_size', type=int, default=16, metavar='N', help='Batch size for training')
parser.add_argument('--seed', type=int, default=54321, help='Random seed for reproducibility')
parser.add_argument('--gpu', type=int, default=0, help="The GPU index to run the code on")
parser.add_argument("--order", type=str, default="4th", help="The order of neighborhood to consider in the GNN")
parser.add_argument('--cuda', type=str, default=True, help="Flag to use CUDA (GPU)")
parser.add_argument("--task_type", type=str, default="checkin", help="The type of task")

# Node and edge hidden dimensions for the GNN model
parser.add_argument("--node_hidden_dims", type=int, default=[32, 64, 128, 64], help="Node hidden dimensions in the GCN layers")
# parser.add_argument("--node_hidden_dims", type=int, default = [32, 32, 128, 64], help = "Node hidden dimentions in the GAT layers")

parser.add_argument("--edge_hidden_dims", type=int, default=[32, 64, 128, 64], help="Edge hidden dimensions in the GNN layers")
parser.add_argument("--gnn_type", type=str, default="gcn", help="The type of GNN model to use (e.g., GCN)")
parser.add_argument("--edge_cca", type=bool, default=True, help="Flag to use Criss-Cross Attention (CCA) for edges")
parser.add_argument("--dropout_rate", type=float, default=0.0, help="The dropout rate for regularization")

# Additional hyper-parameters for optimization and normalization
parser.add_argument('--normalize', type=int, default=2, help="The type of normalization to apply during data preprocessing")
parser.add_argument('--lr', type=float, default=1e-3, help="Learning rate for optimization")
parser.add_argument('--clip', type=float, default=10., help='Gradient clipping to prevent exploding gradients')
parser.add_argument('--optim', type=str, default='adam', help="Optimizer type (e.g., adam)")

args = parser.parse_args()


# Set up the directory structure for saving results
print("----Creating testing result folder----")
path = "results"
path = make_dir(path, "{}".format(args.task_type))
path_result = make_dir(path, str(args.seed))
path_result = make_dir(path_result, str(args.dropout_rate))
path_result = make_dir(path_result, "{}".format(args.gnn_type))
if args.edge_cca:
    path_result = make_dir(path_result, "CCA")  # Directory for models with Criss-Cross Attention
else:
    path_result = make_dir(path_result, "MLP")  # Directory for models with MLP instead of CCA

# Create directories for logs and model checkpoints
path_log = make_dir(path_result, "log")
path_model = make_dir(path_result, "pkl")
path_result = make_dir(path_result, "results")

# Load the data for training, validation, and testing
print("----Loading data----")
print("----Processing Flow and Node-----")

criterion = nn.MSELoss(reduction="sum")  # Loss function for training

# Load the datasets for training, validation, and testing
train_lists = torch.load('data//{}//{}_train.pt'.format(args.task_type, args.task_type))
valid_lists = torch.load('data//{}//{}_valid.pt'.format(args.task_type, args.task_type))
test_lists = torch.load('data//{}//{}_test.pt'.format(args.task_type, args.task_type))

# Create DataLoader instances to handle batching
graph_loader_train = DataLoader(dataset=train_lists, batch_size=1)
graph_loader_valid = DataLoader(dataset=valid_lists, batch_size=1)
graph_loader_test = DataLoader(dataset=test_lists, batch_size=1)

# Set up GPU or CPU for model training based on availability
args.cuda = args.gpu is not None
if args.cuda:
    torch.cuda.set_device(args.gpu)  # Use the specified GPU
torch.manual_seed(args.seed)  # Set random seed for reproducibility
if torch.cuda.is_available():
    if not args.cuda:
        print("WARNING: You have a CUDA device, so you should probably run with --cuda")
    else:
        torch.cuda.manual_seed(args.seed)

# Build the EAMNet model
print("----Building models----")
model = EAGONet(node_input_dim=10 + 1 + 1,  # Node input dimensions (features)
               node_hidden_dims=args.node_hidden_dims,
               edge_input_dim=2 + 12 * 2,  # Edge input dimensions (features)
               edge_hidden_dims=args.edge_hidden_dims,
               dropout_rate=args.dropout_rate,
               gnn_type=args.gnn_type)

# Move the model to GPU if available
if args.cuda:
    model.cuda()

# Count and print the number of trainable parameters in the model
nParams = sum(p.numel() for p in model.parameters() if p.requires_grad)
print('----number of parameters: %d----' % nParams)

# Save the hyper-parameters and model configuration to a file
args_dict = vars(args)
args_dict["number of parameters"] = nParams
with open(os.path.join(path_log, 'args_config.json'), 'w') as f:
    json.dump(args_dict, f)

# Set up the optimizer for training
optimizer = Optim(params=model.parameters(), method=args.optim, lr=args.lr, max_grad_norm=args.clip)

# Variable to track the best validation CPC metric
best_valid_cpc = 0.0
writer = SummaryWriter(path_log)  # TensorBoard writer for logging


# Training loop with exception handling for early exit
try:
    print('----Training begin----')
    last_update = 1  # Track the last epoch where the model improved
    for epoch in range(1, args.epochs + 1):
        epoch_start_time = time.time()  # Track epoch start time
        
        # Train the model and get training loss and metrics
        total_loss, train_metrics = train(graph_loader_train, model)
        
        # Evaluate the model on the validation set
        valid_metrics = evaluate(graph_loader_valid, model, "valid")

        # Print epoch metrics for both training and validation
        print('| end of epoch {:3d} | time: {:5.2f}s | train loss {:5.4f} | train cpc {:5.4f} | train s_corr {:5.4f} | train jsd {:5.4f} | train nrmse {:5.4f} | valid cpc {:5.4f} | valid s_corr {:5.4f} | valid smape {:5.4f} | valid nrmse {:5.4f}'.format(
            epoch, (time.time() - epoch_start_time), total_loss, *train_metrics, *valid_metrics))

        # Log metrics for both training and validation in TensorBoard
        metric_prefixes = {"train": train_metrics, "valid": valid_metrics}
        for prefix, metrics in metric_prefixes.items():
            for metric, value in zip(['cpc', 's_corr', 'smape', 'nrmse'], metrics):
                writer.add_scalar(f"{prefix}_{metric}", value, epoch)

        # Save the epoch metrics to a log file
        with open(os.path.join(path_log, "log.txt"), "a") as file:
            file.write('| end of epoch {:3d} | time: {:5.2f}s | train loss {:5.4f} | train cpc {:5.4f} | train s_corr {:5.4f} | train jsd {:5.4f} | train nrmse {:5.4f} | valid cpc {:5.4f} | valid s_corr {:5.4f} | valid smape {:5.4f} | valid nrmse {:5.4f}\r\n'.format(
                epoch, (time.time() - epoch_start_time), total_loss, *train_metrics, *valid_metrics))

        # Save the model if validation CPC improves
        valid_cpc = valid_metrics[0]
        if best_valid_cpc < valid_cpc:
            print("----epoch:{}, save the model----".format(epoch))
            with open(os.path.join(path_model, "model.pkl"), 'wb') as f:
                torch.save(model, f)
            with open(os.path.join(path_log, "log.txt"), "a") as file:
                file.write("----epoch:{}, save the model----\r\n".format(epoch))
            best_valid_cpc = valid_cpc
            last_update = epoch

        # Stop training if no improvement for 200 epochs
        if epoch - last_update == 200:
            break
except KeyboardInterrupt:
    print('-' * 90)
    print('----Exiting from training early----')

# Testing phase
print("----Testing begin----")
with open(os.path.join(path_model, "model.pkl"), 'rb') as f:
    model = torch.load(f)

# Evaluate the model on the test set
cpc, s_corr, smape, nrmse = evaluate(graph_loader_train, model, "test")
print("test cpc {:5.4f} | test s_corr {:5.4f} | test smape {:5.4f} | test nrmse {:5.4f}".format(cpc, s_corr, smape, nrmse))