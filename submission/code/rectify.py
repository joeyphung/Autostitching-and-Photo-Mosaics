from warp import *

# Gives a rough estimate of the size of the rectified image based on the corners of the thing to be rectified
def get_rect_pts(img_pts):
    x_vals, y_vals = [], []

    # Go through each of the corners of the original image
    # The values are stored in (x, y) order
    for pt in img_pts:
        x_vals.append(pt[0]) 
        y_vals.append(pt[1])

    # Get the new height and width of the image as well as the minimum displacement to get the pixels in positive ranges
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    
    new_w = math.ceil(x_max - x_min)
    new_h = math.ceil(y_max - y_min)

    # (Points should be in (x, y) form)
    # Although the order is odd because we are in image orientation where top left is (0, 0) and top right is (1, 0)
    # Scale the rect points by the new_w and new_h
    rect_pts = [[0, 0], [1, 0], [1, 1], [0, 1]] 
    for pt in rect_pts:
        pt[0] *= new_w
        pt[1] *= new_h

    return rect_pts, (new_w, new_h)

def rectify(img, img_name, img_pts):
    # Get the rectification points from the corners that were picked on the image
    # Makes a rough guess as to the size of the resulting image
    rect_pts, out_dim = get_rect_pts(img_pts)
    H = computeH(img_pts, rect_pts)

    if nn:
        img_rect = warpImageNearestNeighbor(img, H, out_dim=out_dim)
    else:
        img_rect = warpImageBilinear(img, H, out_dim=out_dim)

    display_img(img_rect, bgr=False)
    save_img("./out/1.3", f"{img_name}_rectified", img_rect, normalize=False, bgr=False)
    return img_rect

if __name__ == "__main__":
    command_line = False

    # Retrieve the arguments from the command line
    if command_line:
        parser = argparse.ArgumentParser()
        parser.add_argument("img_path", type=str, help="Path to the image 1 file")
        parser.add_argument("get_new_pts", type=bool, help="Whether to get new rectify points")
        parser.add_argument("nn", type=bool, help="Whether to use nn interpolation or bilinear interpolation")
        args = parser.parse_args()

        img_path = args.img_path
        get_new_pts = args.get_new_pts
        nn = args.nn

    # Manually set values (not from the command line)
    else:
        img_path = "./data/img13.jpg"
        get_new_pts = False
        nn = False

    # Load the images in RGB for get_pts and convert to floats for internal computation
    img, img_name = load_img(img_path, cv.IMREAD_COLOR_RGB, to_float=True, display=False, shrink=True)

    # Either get new rectify points or load them from a saved file
    if get_new_pts:
        img_pts = get_rect_img_pts(img)
        save_rectify_points("./out/1.3", img_pts, img_name)
    else:
        img_pts = load_rectify_points("./out/1.3", img_name)

    rectify(img, img_name, img_pts)