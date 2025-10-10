from point_picker import *
import argparse

# The inputs are lists of length n holding the (x, y) points of the images
# Output is a 3x3 homography matrix
# This matrix maps coordinates in img1 to coordinates in img2
def computeH(img1_pts, img2_pts):
    A = []
    b = []

    for i in range(len(img1_pts)):
        x1, y1 = img1_pts[i]
        x2, y2 = img2_pts[i]

        A.append([x1, y1, 1, 0, 0, 0, -x2 * x1, -x2 * y1])
        A.append([0, 0, 0, x1, y1, 1, -y2 * x1, -y2 * y1])
        b.append([x2])
        b.append([y2])

    A = np.array(A)
    b = np.array(b)
    h, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    
    H = np.array([
        [h[0, 0], h[1, 0], h[2, 0]],
        [h[3, 0], h[4, 0], h[5, 0]],
        [h[6, 0], h[7, 0], 1.0]
    ])

    return H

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
        img1_path = "./data/img3.jpg"
        img2_path = "./data/img4.jpg"
        get_new_pts = False

    # Load the images in RGB for get_pts and convert to floats for internal computation
    img1, img1_name = load_img(img1_path, cv.IMREAD_COLOR_RGB, to_float=True, display=False, shrink=True)
    img2, img2_name = load_img(img2_path, cv.IMREAD_COLOR_RGB, to_float=True, display=False, shrink=True)

    # Either get new correspondence points or load them from a saved file
    if get_new_pts:
        img1_pts, img2_pts = get_pts(img1, img2)
        save_correspondence_points("./out/1.2", img1_pts, img2_pts, img1_name, img2_name)
    else:
        img1_pts, img2_pts = load_correspondence_points("./out/1.2", img1_name, img2_name)

    # Compute the homography and print it
    H = computeH(img1_pts, img2_pts)
    print(H)

    # Save the correspondences visualized on the images

    # Convert images back to uint so that they can be converted to BGR for openCV
    img1 = cv.cvtColor(float64_to_uint8(img1), cv.COLOR_RGB2BGR)
    img2 = cv.cvtColor(float64_to_uint8(img2), cv.COLOR_RGB2BGR)

    colored_img1 = draw_on_img(img1, img1_pts, radii=10, color=(0,0,255))
    colored_img2 = draw_on_img(img2, img2_pts, radii=10, color=(0,0,255))

    save_img("./out/1.2", f"correspondence_{img1_name}", img1, normalize=False, bgr=True)
    save_img("./out/1.2", f"correspondence_{img2_name}", img2, normalize=False, bgr=True)