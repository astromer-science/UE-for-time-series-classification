import tensorflow as tf


def nanstd(input, axis=None, keepdims=False):
    # Mask for non-NaN values
    mask = tf.math.is_finite(input)
    
    # Count number of non-NaN values along the given axis
    count_non_nan = tf.reduce_sum(tf.cast(mask, input.dtype), axis=axis, keepdims=True)
    
    # Replace NaNs with zero for computation purposes
    input_zeroed_nans = tf.where(mask, input, tf.zeros_like(input))
    
    # Calculate the mean, only considering non-NaN values
    sum_input = tf.reduce_sum(input_zeroed_nans, axis=axis, keepdims=True)
    mean_input = sum_input / count_non_nan
    
    # Calculate the squared differences from the mean, ignoring NaNs
    squared_diff = tf.where(mask, tf.square(input - mean_input), tf.zeros_like(input))
    
    # Calculate the variance, only considering non-NaN values
    sum_squared_diff = tf.reduce_sum(squared_diff, axis=axis, keepdims=True)
    variance = sum_squared_diff / count_non_nan
    
    # Take the square root to get the standard deviation
    return tf.sqrt(variance)
def moving_stddev_1d(tensor, window_size=10, step=5):
    # Create frames along the last dimension of the tensor
    frames = tf.signal.frame(tensor, window_size, step)
    # Reshape the frames to a 2D tensor where each row is a window
    frames_reshaped = tf.reshape(frames, [-1, window_size])
    # Calculate the standard deviation for each window
    stddevs = nanstd(frames_reshaped, axis=1)
    # Reshape back to the original number of frames
    return tf.reshape(stddevs, [-1, tf.shape(frames)[-2]])

def estimate_noise(x, window_size=10, step=5, reduce='nanmean', keepdim=True):
    # Assuming x is a 2D tensor with shape [batch, sequence]
    # Compute the moving standard deviation along the sequence axis.
    noises = moving_stddev_1d(x, window_size, step)
    if reduce == 'nanmean':
        return tf.math.reduce_mean(tf.where(tf.math.is_nan(noises), tf.zeros_like(noises), noises), axis=1, keepdims=keepdim)
    elif reduce == 'mean':
        return tf.math.reduce_mean(noises, axis=1, keepdims=keepdim)
    elif reduce == 'none':
        return noises
    else:
        raise ValueError("Invalid reduction method specified.")

# @tf.function
def custom_mae(y_true, y_pred, mask=None, weights=None):
    inp_shp = tf.shape(y_true)
    residuals = tf.abs(y_true - y_pred)
    if not weights is None:
        residuals = tf.multiply(residuals, weights)

    residuals = tf.multiply(residuals, mask)
    residuals  = tf.reduce_sum(residuals, 1)
    mae_mean = tf.math.divide_no_nan(residuals, tf.reduce_sum(mask, 1))
    mae_mean = tf.reduce_mean(mae_mean)

    return mae_mean


def custom_nmae(y_true, y_pred, mask=None, weights=None):
    inp_shp = tf.shape(y_true)
    
    noise = tf.reduce_mean(tf.math.reduce_std(tf.signal.frame(y_true, 10, 2, axis=1), axis=1) , -2, keepdims=True)

    
    y_true = tf.math.divide_no_nan(y_true,noise)
    y_pred = tf.math.divide_no_nan(y_pred,noise)
    
    residuals = tf.abs(y_true - y_pred)
    
    if not weights is None:
        residuals = tf.multiply(residuals, weights)

    residuals = tf.multiply(residuals, mask)
    residuals  = tf.reduce_sum(residuals, 1)
    mae_mean = tf.math.divide_no_nan(residuals, tf.reduce_sum(mask, 1))
    mae_mean = tf.reduce_mean(mae_mean)
    return mae_mean