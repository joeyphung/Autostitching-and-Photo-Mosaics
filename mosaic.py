from warp import *
from multiresolution_blending import *

# Translates an image based on disp_w and disp_h, the remaining space is filled with 0's
def translate_img(img, disp_w, disp_h):
    # Add alpha channel if not present
    h, w, c = img.shape
    if c == 3:
        alpha = np.ones((h, w, 1), dtype=img.dtype)
        img = np.concatenate([img, alpha], axis=-1)

    # Compute output size to fit the shift (keep full image in frame)
    out_w = int(w + abs(disp_w))
    out_h = int(h + abs(disp_h))

    # Create a new image box
    new_img = np.zeros((out_h, out_w, 4), dtype=img.dtype)

    # Go through each point in the input image and place it in the output image
    for y in range(h):
        for x in range(w):
            old_pt = (y, x)
            new_pt = (int(y - disp_h), int(x - disp_w))
            new_img[new_pt] = img[old_pt]

    return new_img

# Pads image 1 and image 2 to the same size with image 1 padded below while image 2 padded above
# Images are padded from above and to the right of images to not mess with their positioning
def pad_to_same_size(img1, img2):
    h1, w1, _ = img1.shape
    h2, w2, _ = img2.shape

    top_pad1 = max(0, h2 - h1)
    top_pad2 = max(0, h1 - h2)
    right_pad1 = max(0, w2 - w1)
    right_pad2 = max(0, w1 - w2)

    img1_padded = np.pad(img1, ((0, top_pad1), (0, right_pad1), (0, 0)), mode='constant', constant_values=0)
    img2_padded = np.pad(img2, ((0, top_pad2), (0, right_pad2), (0, 0)), mode='constant', constant_values=0)

    return img1_padded, img2_padded

# Combines image1 and image2 together by applying a homography to image 1, translating image 2, padding both images, and then blending them together
def mosaic(img1, img2, img1_name, img2_name, img1_pts, img2_pts, nn, display, save):
    # Compute the homography
    H = computeH(img1_pts, img2_pts)
    
    if nn:
        img1_warped = warpImageNearestNeighbor(img1, H)
    else:
        img1_warped = warpImageBilinear(img1, H)

    display_img(img1_warped, bgr=False) if display else None
    save_img("./out/1.4", f"{img1_name}_warped", img1_warped, normalize=False, bgr=False) if save else None

    # Shift image 2 to align with image 1
    _, _, disp_w, disp_h = get_bounding_box(img1, H)
    img2_shifted = translate_img(img2, disp_w, disp_h)
    display_img(img2_shifted, bgr=False) if display else None
    save_img("./out/1.4", f"{img2_name}_shifted", img2_shifted, normalize=False, bgr=False) if save else None
    
    # Pad the images to the same size
    img1_padded, img2_padded = pad_to_same_size(img1_warped, img2_shifted)
    save_img("./out/1.4", f"{img1_name}_padded", img1_padded, normalize=False, bgr=False) if save else None
    save_img("./out/1.4", f"{img2_name}_padded", img2_padded, normalize=False, bgr=False) if save else None

    # Combine the images using multiresolution blending
    img_mosaic, mask1, mask2 = blend(img1_padded, img2_padded, 5)
    display_img(mask1, bgr=False) if display else None
    display_img(mask2, bgr=False) if display else None
    display_img(img_mosaic, bgr=False) if display else None 
    save_img("./out/1.4", f"{img1_name}_{img2_name}_mosaic", img_mosaic, normalize=False, bgr=False) if save else None

    # Since the masks are a distance value, they are currently out of range and need to be normalized first
    save_img("./out/1.4", f"{img1_name}_mask", mask1, normalize=True, bgr=False) if save else None
    save_img("./out/1.4", f"{img2_name}_mask", mask2, normalize=True, bgr=False) if save else None
    return img_mosaic
    
if __name__ == "__main__":
    command_line = False

    # Retrieve the arguments from the command line
    if command_line:
        parser = argparse.ArgumentParser()
        parser.add_argument("img1_path", type=str, help="Path to the image 1 file")
        parser.add_argument("img2_path", type=str, help="Path to the image 2 file")
        parser.add_argument("get_new_pts", type=bool, help="Whether to get new correspondence points")
        parser.add_argument("nn", type=bool, help="Whether to use nn interpolation or bilinear interpolation")
        args = parser.parse_args()

        img1_path = args.img1_path
        img2_path = args.img2_path
        get_new_pts = args.get_new_pts
        nn = args.nn

    # Manually set values (not from the command line)
    else:
        img1_path = "./data/img5.jpg"
        img2_path = "./data/img6.jpg"
        get_new_pts = False
        nn = False

    # Load the images in RGB for get_pts and convert to floats for internal computation
    img1, img1_name = load_img(img1_path, cv.IMREAD_COLOR_RGB, to_float=True, display=False, shrink=True)
    img2, img2_name = load_img(img2_path, cv.IMREAD_COLOR_RGB, to_float=True, display=False, shrink=True)

    # Either get new correspondence points or load them from a saved file
    if get_new_pts:
        img1_pts, img2_pts = get_pts(img1, img2)
        save_correspondence_points("./out/1.4", img1_pts, img2_pts, img1_name, img2_name)
    else:
        img1_pts, img2_pts = load_correspondence_points("./out/1.4", img1_name, img2_name)

    mosaic(img1, img2, img1_name, img2_name, img1_pts, img2_pts, nn=nn, display=False, save=True)