from harris import *
from utils import *
import argparse

# Given an image and a (2, n) array of it's harris points, saves an image with the harris points marked on it
def save_harris_on_image(img, img_pts, img_name):
    # Convert images back to uint for opencv
    img = float64_to_uint8(img)

    # Draw points on the img
    _, n = img_pts.shape
    for i in range(n):
        pt_x = img_pts[1, i] 
        pt_y = img_pts[0, i]
        x, y = int(pt_x), int(pt_y)
        cv.circle(img, (x, y), radius=1, color=(0,0,255), thickness=-1)

    # Save images
    save_img("./out/2.1", f"harris_points_{img_name}", img, normalize=False, bgr=True)

def ANMS():
    pass

if __name__ == "__main__":
    command_line = False

    # Retrieve the arguments from the command line
    if command_line:
        parser = argparse.ArgumentParser()
        parser.add_argument("img_path", type=str, help="Path to the image 1 file")
        args = parser.parse_args()

        img_path = args.img_path

    # Manually set values (not from the command line)
    else:
        img_path = "./data/temp1.png"

    # Load the images in RGB for get_pts and convert to floats for internal computation
    img, img_name = load_img(img_path, cv.IMREAD_COLOR_BGR, to_float=True, display=False, shrink=True)

    gray_img = cv.cvtColor(float64_to_uint8(img), cv.COLOR_BGR2GRAY)
    h, coords = get_harris_corners(gray_img)

    display_img(gray_img)
    display_img(h)

    save_harris_on_image(img, coords, img_name)
    save_img("./out/2.1", f"{img_name}_harris", h, normalize=False)
    
