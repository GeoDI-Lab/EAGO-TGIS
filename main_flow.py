import os
os.environ["TORCH_USE_CUDA_DSA"] = "1"
import argparse
import time
import json
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import torch
import torch.nn as nn

from torch.autograd import Variable
from torch.utils.tensorboard import SummaryWriter
from torch_geometric.loader import DataLoader
from models.model_flow import EAGONet

# Import utility functions and optimizer
from utils.utils_metrics import jesen_shannon_distance, normalized_root_mean_squared_error, common_part_of_commuters, spearmanr_correlation
from Optim import Optim

# De-normalize interaction matrix using batch normalization parameters
def de_normalized(interaction_matrix, batch):
    return interaction_matrix * (batch.max_value.cuda() - batch.min_value.cuda()) + batch.min_value.cuda()

# Define the loss function (Cross Entropy Loss)
criterion = nn.CrossEntropyLoss(reduction="sum")
def loss_function(truth, predict):
    RECON = criterion(predict,truth)
    return RECON

# Utility function to create directories if they do not already exist
def make_dir(path, dic_name):
    path = os.path.join(path, dic_name)
    is_dir_exist = os.path.exists(path)
    if is_dir_exist:
        print("----Directory existed----")
    else:
        os.mkdir(path)
        print("----Directory created successfully----")
    return path

# Compute evaluation metrics: CPC, Spearman correlation, JSD, and NRMSE
def compute_metric(p, r):
    cpc = common_part_of_commuters(p, r)
    s_corr = spearmanr_correlation(p.flatten(), r.flatten())
    jsd = jesen_shannon_distance(p.flatten(), r.flatten())
    nrmse = normalized_root_mean_squared_error(p, r)
    return cpc, s_corr, jsd, nrmse

# Calculate metrics for segments of the data
def calculate_segment_metrics(predicted_values, real_values, num_segments=5):
    """
    Divide the arrays into a specified number of segments, sorted in descending order by value,
    then calculate the RMSE and correlation coefficient for each segment.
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
    Evaluating or testing function
    :param dataloader_node: DataLoader for test or validation data
    :param model: Model to evaluate
    :param mode: Test or validation mode
    """
    model.eval()
    
    real_flow = []
    generated_flow = []

    for batch_1 in dataloader_node:

        # Load node attributes and edge information to CUDA
        node_attr = Variable(batch_1.x).cuda().float()
        edge_index = Variable(batch_1.edge_index).cuda().long()
        edge_attr = Variable(batch_1.edge_attr).cuda().float()

        # Prepare node feature repeats and concatenate features for edge attributes
        repeat_features = node_attr.unsqueeze(1).repeat(1, node_attr.shape[0], 1)
        node_cat_features = torch.cat([repeat_features, repeat_features.permute(1, 0, 2)], dim=-1)
        edge_attr = torch.concat([node_cat_features, edge_attr], dim=-1)

        # Pass the features through the model to get generated scores
        generated_scores = model(node_input_x = node_attr,
                                 edge_input_x = edge_attr,
                                 adjacency_index = edge_index)  # (9)

        # Prepare ground truth interaction and normalize it
        interaction_gt = Variable(batch_1.y).cuda().float()
        y_sum = Variable(batch_1.y_sum).cuda().float()

        # Calculate probabilities and generated interaction values
        generated_probs = nn.functional.softmax(generated_scores, dim = -1)
        generated_interaction = generated_probs * y_sum
        interaction_gt = interaction_gt * y_sum

        # De-normalize the values for evaluation
        interaction_gt = de_normalized(interaction_gt, batch_1)
        generated_interaction = de_normalized(generated_interaction, batch_1)

        # Append to flow lists for final evaluation
        real_flow.append(interaction_gt.cpu().numpy())
        generated_flow.append(generated_interaction.cpu().detach().numpy())

        # Save the results in the test mode
        if mode == "test":
            npy_path = make_dir(make_dir(make_dir(path_result, "results_csv"), batch_1.graph_index[0]), batch_1.flow_date[0])
            np.savetxt(os.path.join(npy_path, "generation.csv"), generated_interaction.cpu().data.numpy())
            np.savetxt(os.path.join(npy_path, "truth.csv"), interaction_gt.cpu().data.numpy())

    # Initialize metric lists
    metrics_lists = [0, 0, 0, 0]
    if mode == "test":
        segment_metrics = [[0, 0, 0, 0] for _ in range(3)]  # For 3 segments
    metrics_str_lists = ["CPC", "S_CORR", "JSD", "NRMSE"]
    
    # Compute metrics for the whole dataset
    for p, r in zip(generated_flow, real_flow):
        sub_metrics = compute_metric(p, r)
        metrics_lists = [i + j for i, j in zip(metrics_lists, sub_metrics)]
        
        # Calculate metrics for segments if in test mode
        if mode == "test":
            segments = calculate_segment_metrics(p, r)
            for index, segment in enumerate(segments):
                sub_metrics = compute_metric(segment[0], segment[1])
                segment_metrics[index] = [i + j for i, j in zip(segment_metrics[index], sub_metrics)]

    # Average the metrics across batches
    metrics_lists = [x / len(generated_flow) for x in metrics_lists]

    # For test mode, also save segment metrics
    if mode == "test":
        segment_metrics = [[x / len(generated_flow) for x in segment] for segment in segment_metrics]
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
    Training function
    :param dataloader_node: DataLoader for the training dataset
    :param model: Model to train
    """
    model.train()

    real_flow = []
    generated_flow = []
    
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

        # Pass the features through the model to get generated scores
        generated_scores = model(node_input_x = node_attr,
                                 edge_input_x = edge_attr,
                                 adjacency_index = edge_index)  # (9)
        
        # Get the ground truth interaction values and compute the loss
        interaction_gt = Variable(batch_1.y).cuda().float()
        interation_loss = loss_function(truth = interaction_gt, predict = generated_scores)
        batch_loss += interation_loss

        y_sum = Variable(batch_1.y_sum).cuda().float()

        # Calculate probabilities and generated interaction values
        generated_probs = nn.functional.softmax(generated_scores, dim = -1)
        generated_interaction = generated_probs * y_sum
        interaction_gt = interaction_gt * y_sum

        # Backpropagate loss and update model weights
        if i % args.batch_size == 0 or i == len(train_lists):
            batch_loss.backward() 
            optimizer.step()
            total_loss += batch_loss.cpu().data.numpy()
            batch_loss = 0.0

        i += 1

        # De-normalize for evaluation
        interaction_gt = de_normalized(interaction_gt, batch_1)
        generated_interaction = de_normalized(generated_interaction, batch_1)

        # Append flows for final evaluation
        real_flow.append(interaction_gt.cpu().numpy())
        generated_flow.append(generated_interaction.cpu().detach().numpy())

    # Compute and average metrics
    metrics_lists = [0, 0, 0, 0]                             
    for p, r in zip(generated_flow, real_flow):
        sub_metrics = compute_metric(p, r)
        metrics_lists = [i + j for i, j in zip(metrics_lists, sub_metrics)]

    metrics_lists = [x / len(generated_flow) for x in metrics_lists]

    return total_loss, tuple(metrics_lists)


# Argument parser to handle input arguments from the command line
parser = argparse.ArgumentParser(description='EAMNet on Flow Generation')

### Hyper-parameters for training, model configuration, and dataset split
parser.add_argument('--train_p', type=float, default=0.6, help="The proportion of the training dataset")
parser.add_argument('--valid_p', type=float, default=0.2, help="The proportion of the validation dataset")
parser.add_argument('--epochs', type=int, default=5000, help='The upper limit for the number of epochs')
parser.add_argument('--batch_size', type=int, default=32, metavar='N', help='Batch size for training')
parser.add_argument('--seed', type=int, default=54321, help='Random seed for reproducibility')
parser.add_argument('--gpu', type=int, default=0, help="The GPU index to run the code on")
parser.add_argument("--order", type=str, default="4th", help="The order of neighborhood to consider in the GNN")
parser.add_argument('--cuda', type=str, default=True, help="Flag to use CUDA (GPU)")

# Node and edge hidden dimensions for the GNN model
parser.add_argument("--node_hidden_dims", type=int, default=[32, 64, 128, 64], help="Node hidden dimensions")
parser.add_argument("--edge_hidden_dims", type=int, default=[32, 64, 128, 64], help="Edge hidden dimensions ")
parser.add_argument("--gnn_type", type=str, default="gcn", help="The type of GNN model to use (e.g., GCN)")
parser.add_argument("--graph_undirected", type=bool, default=True, help="Flag to use undirected graph")
parser.add_argument("--dropout_rate", type=float, default=0.0, help="The dropout rate for regularization")

# Additional hyper-parameters for optimization and normalization
parser.add_argument('--normalize', type=int, default=2, help="The type of normalization to apply during data preprocessing")
parser.add_argument('--lr', type=float, default=1e-3, help="Learning rate for optimization")
parser.add_argument('--clip', type=float, default=10., help='Gradient clipping to prevent exploding gradients')
parser.add_argument('--optim', type=str, default='adam', help="Optimizer type (e.g., adam)")

# Parse the arguments from the command line
args = parser.parse_args()

# Set up the directory structure for saving results
print("----Creating testing result folder----")
path = "results"
if args.graph_undirected:
    path = make_dir(path, "undirected")
else:
    path = make_dir(path, "directed")
path_result = make_dir(path, str(args.seed))
path_result = make_dir(path_result, str(args.dropout_rate))
path_result = make_dir(path_result, "{}".format(args.gnn_type))


# Create directories for logs and model checkpoints
path_log = make_dir(path_result, "log")
path_model = make_dir(path_result, "pkl")
path_result = make_dir(path_result, "results")

# Load the data for training, validation, and testing
print("----Loading data----")
print("----Processing Flow and Node----")

# Load the datasets for training, validation, and testing
train_lists = torch.load('data//{}//{}_train.pt'.format(args.task_type, args.task_type))
valid_lists = torch.load('data//{}//{}_valid.pt'.format(args.task_type, args.task_type))
test_lists = torch.load('data//{}//{}_test.pt'.format(args.task_type, args.task_type))

# Create DataLoader instances to handle batching
graph_loader_train = DataLoader(dataset=train_lists, batch_size=1)
graph_loader_valid = DataLoader(dataset=valid_lists, batch_size=1)
graph_loader_test = DataLoader(dataset=test_lists, batch_size=1)

# Dynamically load the appropriate model based on the task type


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

# Build the EAGONet model
print("----Building models----")
model = EAGONet(node_input_dim=10 + 1 + 1,  # Node input dimensions (features)
               node_hidden_dims=args.node_hidden_dims,
               edge_input_dim=2 + 12 * 2,  # Edge input dimensions (features)
               edge_hidden_dims=args.edge_hidden_dims,
               dropout_rate=args.dropout_rate,
               gnn_type=args.gnn_type,
               graph_undirected=args.graph_undirected)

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
        print('| end of epoch {:3d} | time: {:5.2f}s | train loss {:5.4f} | train cpc {:5.4f} | train s_corr {:5.4f} | train jsd {:5.4f} | train nrmse {:5.4f} | valid cpc {:5.4f} | valid s_corr {:5.4f} | valid jsd {:5.4f} | valid nrmse {:5.4f}'.format(
            epoch, (time.time() - epoch_start_time), total_loss, *train_metrics, *valid_metrics))

        # Log metrics for both training and validation in TensorBoard
        metric_prefixes = {"train": train_metrics, "valid": valid_metrics}
        for prefix, metrics in metric_prefixes.items():
            for metric, value in zip(['cpc', 's_corr', 'jsd', 'nrmse'], metrics):
                writer.add_scalar(f"{prefix}_{metric}", value, epoch)

        # Save the epoch metrics to a log file
        with open(os.path.join(path_log, "log.txt"), "a") as file:
            file.write('| end of epoch {:3d} | time: {:5.2f}s | train loss {:5.4f} | train cpc {:5.4f} | train s_corr {:5.4f} | train jsd {:5.4f} | train nrmse {:5.4f} | valid cpc {:5.4f} | valid s_corr {:5.4f} | valid jsd {:5.4f} | valid nrmse {:5.4f}\r\n'.format(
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
cpc, s_corr, jsd, nrmse = evaluate(graph_loader_train, model, "test")
print("test cpc {:5.4f} | test s_corr {:5.4f} | test jsd {:5.4f} | test nrmse {:5.4f}".format(cpc, s_corr, jsd, nrmse))
