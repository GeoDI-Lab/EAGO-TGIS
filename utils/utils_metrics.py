import numpy as np
from scipy.stats import pearsonr, spearmanr
from scipy.spatial.distance import jensenshannon
from sklearn.metrics import mean_squared_error


def mean_absolute_percentage_error(generated_flow, real_flow): 

    return np.mean(np.abs((real_flow - generated_flow) / real_flow)) * 100

def root_mean_squared_error(generated_flow, real_flow):
    """
    The implementation of RMSE for Deep_gravity
    """
    try:
        rmse = mean_squared_error(generated_flow, real_flow, squared=False)
    except:
        rmse=0
    return rmse

def jesen_shannon_distance(generated_flow, real_flow):
    """
    The implementation of jesen_shannon_distance
    """

    generated_flow = generated_flow / generated_flow.sum()
    real_flow = real_flow / real_flow.sum()

    try:
        jsd = jensenshannon(generated_flow, real_flow)
    except:
        jsd=0
    return jsd

def normalized_root_mean_squared_error(predicted_flow, real_flow):
    """
    The implementation of NRMSE
    """
    try:
        rmse = mean_squared_error(predicted_flow, real_flow, squared=False)

        std_dev = np.std(real_flow)
        nrmse = rmse / std_dev   
    except:
        nrmse = 0
    return nrmse

def common_part_of_commuters(predicted_flow, real_flow, numerator_only=False):
    """
    The implementation of common_part_of_commuters adapted for flattened 2D matrices.
    :param predicted_flow: A 1D numpy array representing the generated flow.
    :param real_flow: A 1D numpy array representing the real flow.
    :param numerator_only: Boolean flag to consider only the numerator in the calculation.
    :return: The value of CPC
    """
    if predicted_flow.shape != real_flow.shape:
        raise ValueError("The shapes of predicted_flow and real_flow must be the same")
    try:
        if numerator_only:
            tot = 1.0
        else:
            tot = np.sum(predicted_flow) + np.sum(real_flow)

        if tot > 0:
            cpc = 2.0 * np.sum(np.minimum(predicted_flow, real_flow)) / tot
        else:
            return 0.0
    except:
        cpc=0
    return cpc

def spearmanr_correlation(predicted_flow, real_flow):
    """_summary_

    Args:
        predicted_flow (_type_): _description_
        real_flow (_type_): _description_
    """
    try:
        spearman_corr, p_value = spearmanr(predicted_flow, real_flow)
    except:
        spearman_corr = 0
    return spearman_corr


def pearsonr_correlation(predicted_flow, real_flow):
    """
    The implementation of pearsonr
    :param predicted_flow:
    :param real_flow:
    :return: The value of corr
    """
    try:
        pearsonr_corr, p_value = pearsonr(predicted_flow, real_flow)
    except:
        pearsonr_corr = 0
    return pearsonr_corr

def symmetric_mean_absolute_percentage_error(predicted_flow, real_flow):
    try:
        smape = 100 * np.mean(2 * np.abs(real_flow - predicted_flow) / (np.abs(real_flow) + np.abs(predicted_flow)))
    except:
        smape=0
    return smape