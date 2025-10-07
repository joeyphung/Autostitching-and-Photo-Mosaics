from homography import *
import math

def warpImageNearestNeighbor(img, H, out_dim=None):
    # Invert H since we starting from pixels in the warped image and trying to find them in the original image
    H_inv = np.linalg.inv(H)

    # In rectification, an ouput dimension is given, otherwise we use a bounding box
    if out_dim:
        new_w, new_h = out_dim
        disp_w, disp_h = 0, 0
    else:
        new_w, new_h, disp_w, disp_h = get_bounding_box(img, H)

    # Add an alpha channel to the image if it doesn't already have one
    h, w, c = img.shape
    if c == 3:                                      # If the image doesn't have an alpha channel already
        alpha = np.ones((h, w, 1), dtype=img.dtype) # Alpha channel is of shape (h, w, 1)               
        img = np.concatenate([img, alpha], axis=-1) # Add the channel to the third dimension

    # Create a new image box
    new_img = np.zeros((new_h, new_w, 4), dtype=img.dtype)

    # Go through each point in the output image and look for it in the old image
    for y in range(new_h):
        for x in range(new_w):
            new_pt = np.array([x + disp_w, y + disp_h])
            old_pt = transform_pt(H_inv, new_pt)
            old_x, old_y = int(np.floor(old_pt[0])), int(np.floor(old_pt[1]))

            if 0 <= old_x < w and 0 <= old_y < h:
                new_img[y, x] = img[old_y, old_x]

    return new_img

def warpImageBilinear(img, H, out_dim=None):
    # Invert H since we starting from pixels in the warped image and trying to find them in the original image
    H_inv = np.linalg.inv(H)

    # In rectification, an ouput dimension is given, otherwise we use a bounding box
    if out_dim:
        new_w, new_h = out_dim
        disp_w, disp_h = 0, 0
    else:
        new_w, new_h, disp_w, disp_h = get_bounding_box(img, H)

    # Add an alpha channel to the image if it doesn't already have one
    h, w, c = img.shape
    if c == 3:                                      # If the image doesn't have an alpha channel already
        alpha = np.ones((h, w, 1), dtype=img.dtype) # Alpha channel is of shape (h, w, 1)               
        img = np.concatenate([img, alpha], axis=-1) # Add the channel to the third dimension

    # Create a new image box
    new_img = np.zeros((new_h, new_w, 4), dtype=img.dtype)

    # Go through each point in the output image and look for it in the old image
    for y in range(new_h):
        for x in range(new_w):
            new_pt = np.array([x + disp_w, y + disp_h])
            old_pt = transform_pt(H_inv, new_pt)

            x_prime, y_prime = old_pt

            left = int(np.floor(x_prime))
            right = left + 1
            bottom = int(np.floor(y_prime))
            top = bottom + 1

            if 0 <= bottom < h and 0 <= top < h and 0 <= left < w and 0 <= right < w:
                I11 = img[bottom, left]
                I12 = img[bottom, right]
                I21 = img[top, left]
                I22 = img[top, right]

                f1 = (right - x_prime) * I11 + (x_prime - left)  * I12
                f2 = (right - x_prime) * I21 + (x_prime - left)  * I22
                
                f3 = (top - y_prime) * f1 + (y_prime - bottom) * f2
                new_img[y, x] = f3

    return new_img

# Gets the bounding box of the transformation applied on the images
def get_bounding_box(img, H):
    h, w, _ = img.shape
    x_vals, y_vals = [], []

    # Go through each of the corners of the original image, transform it, and then store it
    # The values are stored in (x, y) order
    for corner in [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]]:
        corner = np.array(corner)
        corner_t = transform_pt(H, corner)
        x_vals.append(corner_t[0]) 
        y_vals.append(corner_t[1])

    # Get the new height and width of the image as well as the minimum displacement to get the pixels in positive ranges
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    
    new_w = math.ceil(x_max - x_min)
    new_h = math.ceil(y_max - y_min)
    
    # No need to turn these into ints as final coordinates are converted to ints before being indexed
    disp_w = x_min
    disp_h = y_min
    
    return new_w, new_h, disp_w, disp_h

# Point is an np.array of dim (2,), returns a transformed point of dim (2,)
# Takes in points of the form (x, y) and returns them in the same form
def transform_pt(H, pt):                                                             
    pt_homo = np.append(pt, 1)               # Convert to homogenous coordinates by appending a 1                               
    pt_homo_t = H @ pt_homo                  # Tranform the point                                                               
    pt_homo_t = pt_homo_t[:2] / pt_homo_t[2] # Normalize the point to have a z value of 1 and then get rid of the last dimension
    return pt_homo_t

if __name__ == "__main__":
    command_line = False

    # Retrieve the arguments from the command line
    if command_line:
        parser = argparse.ArgumentParser()
        parser.add_argument("img1_path", type=str, help="Path to the image 1 file")
        parser.add_argument("img2_path", type=str, help="Path to the image 2 file")
        parser.add_argument("get_new_pts", type=bool, help="Whether to get new correspondence points")
        args = parser.parse_args()

        img1_path = args.img1_path
        img2_path = args.img2_path
        get_new_pts = args.get_new_pts

    # Manually set values (not from the command line)
    else:
        img1_path = "./data/temp1.png"
        img2_path = "./data/temp2.png"
        get_new_pts = False

    # Load the images in RGB for get_pts and convert to floats for internal computation
    img1, img1_name = load_img(img1_path, cv.IMREAD_COLOR_RGB, to_float=True, display=False)
    img2, img2_name = load_img(img2_path, cv.IMREAD_COLOR_RGB, to_float=True, display=False)

    # Either get new correspondence points or load them from a saved file
    if get_new_pts:
        img1_pts, img2_pts = get_pts(img1, img2)
        save_correspondence_points("./out/1.3", img1_pts, img2_pts, img1_name, img2_name)
    else:
        img1_pts, img2_pts = load_correspondence_points("./out/1.3", img1_name, img2_name)

    # Compute the homography
    H = computeH(img1_pts, img2_pts)
    
    # Warp the image
    imwarped_nn = warpImageNearestNeighbor(img1, H)
    display_img(imwarped_nn, bgr=False)
    save_img("./out/1.3", f"{img1_name}_nn_image.jpg", imwarped_nn, normalize=True, bgr=False)

    imwarped_bil = warpImageBilinear(img1, H)
    display_img(imwarped_bil, bgr=False)
    save_img("./out/1.3", f"{img1_name}bil_image.jpg", imwarped_bil, normalize=True, bgr=False)