from utils import *
from scipy import signal
from scipy import ndimage

# Get a 2 dimension gaussian filter by getting a 1 dimensional gaussian filter and applying an outer product with it's transpose
def get_2D_Gaussian(ksize, sigma):
    dim1_gaussian = cv.getGaussianKernel(ksize, sigma)
    dim2_gaussian = dim1_gaussian @ dim1_gaussian.T
    return dim2_gaussian

# Returns a function applied on everything channel of the image as a list
def func_img(img, func):
    if img.ndim == 3: 
        channels = cv.split(img)
        channels = list(channels)
    elif img.ndim == 2: # grayscale image (1 color channel)
        channels = [img]
    else:
        raise RuntimeError
    
    for i in range(len(channels)):
        channels[i] = func(channels[i])

    return channels

def blur_channel(channel, ksize, sigma):
    gaussian = get_2D_Gaussian(ksize, sigma)

    # Convolve with a gaussian to get the low frequency components
    blurred_channel = signal.convolve2d(channel, gaussian, mode="same", boundary="symm")

    return blurred_channel

def blur_image(img, ksize, sigma):
    # Blur all of the channels in the image
    blurred_channels = func_img(img, lambda x: blur_channel(x, ksize, sigma))
    
    # Combine the channels back together for the sharpened image
    blurred_img = cv.merge(blurred_channels)
    return blurred_img

# Applies a low pass filter over an image
def low_pass_img(img, ksize, sigma):
    low_img = blur_image(img, ksize, sigma)
    return low_img

# Forms a gaussian stack by repeatedly applying a gaussian filter on an image
def gaussian_stack(img, N):
    stack = [img]
    for i in range(N):
        sigma = 2 ** i
        ksize = 5 * sigma
        gaussian_image = low_pass_img(stack[-1], ksize, sigma) # Apply the filter on the previous image
        stack.append(gaussian_image)
    return stack

# Forms a laplacian stack by subtracting successive elements of the gaussian stack
def laplacian_stack(img, N, gauss_stack=None):
    if not gauss_stack:
        gauss_stack = gaussian_stack(img, N)

    stack = []
    for i in range(len(gauss_stack) - 1):
        laplacian_image = gauss_stack[i] - gauss_stack[i + 1] 
        
        stack.append(laplacian_image)

    stack.append(gauss_stack[-1]) # No successive element, so just add the last level
    return stack

def reconstruct_img(lap_stack):
    np_lap_stack = np.stack(lap_stack, axis=0) # Convert it to a numpy array where the images are at dim 0
    reconstructed_img = np.sum(np_lap_stack, axis=0) # Sum across dim 0
    return reconstructed_img

def display_stack(stack, N, bgr, save, folder_path=None, file_name=None):
    for i in range(N):
        img = stack[i]
        img = normalize_img(img)
        display_img(img, bgr=bgr)

        if save:
            save_img(folder_path, f"{file_name}_{i}.jpg", normalize=False, img=img)

def blend(img1, img2, N):
    # Ensures that we work with reasonable image sizes by resizing down images and mask until the size is good
    while img1.shape[0] * img1.shape[1] >  1000 * 1000:
        img1 = cv.resize(img1, (0, 0), fx = 0.5, fy = 0.5, interpolation = cv.INTER_AREA)
        img2 = cv.resize(img2, (0, 0), fx = 0.5, fy = 0.5, interpolation = cv.INTER_AREA)

    # The mask is found by applying bwtwist on the alpha channels of both images and applying a greater than operation
    mask1 = ndimage.distance_transform_edt(img1[:, :, 3])
    mask2 = ndimage.distance_transform_edt(img2[:, :, 3])
    mask = (mask1 > mask2).astype(np.float64)
    
    # Get the mask stack and laplacian stacks
    # Have to stack the mask_stack four times since it's applied over 4 channels
    mask_stack = gaussian_stack(mask, N=N)
    mask_stack = np.stack([mask_stack] * 4, axis=-1)
    lap_stack1 = laplacian_stack(img1, N=N)
    lap_stack2 = laplacian_stack(img2, N=N)

    # Compute the masked lap stacks and combine them
    combined_stack = []
    for i in range(len(lap_stack1)):
        masked1 = lap_stack1[i] * mask_stack[i]
        masked2 = lap_stack2[i] * (1 - mask_stack[i])
        combined_stack.append(masked1 + masked2)

    # Reconstruct the blended image and normalize it
    blended_img = reconstruct_img(combined_stack)
    normalized_alpha = normalize_img(blended_img)
    
    return normalized_alpha, mask1, mask2