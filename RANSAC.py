from feature_matching import *
from mosaic import *
from homography import *

# Outputs an np.array of RANSAC points for each image in the shape of (n, 2) and the form of (x, y)
def RANSAC(img1, img2, num_pts, threshold, iterations, epsilon):
    match_pts1, match_pts2 = get_matching_features(img1, img2, num_pts, threshold)

    # Flip the points to the form (x, y since all previous code used this format)
    match_pts1 = match_pts1[:, ::-1]
    match_pts2 = match_pts2[:, ::-1]

    RANSAC_pts1, RANSAC_pts2 = [], []
    for _ in range(iterations):
        # Sample four correspondence points
        idx = np.random.choice(len(match_pts1), 4, replace=False)
        sample_pts1 = match_pts1[idx]
        sample_pts2 = match_pts2[idx]

        # Compute the homography
        H = computeH(sample_pts1, sample_pts2)

        # Apply the homography to every pt in match_pts1 and see if its close enough to the point in match_pts2
        temp_pts1, temp_pts2 = [], []
        for i, pt in enumerate(match_pts1):
            # Transform the pt in match_pts1 and compare it's distance to the expected pt in match_pts2
            mapped_pt = transform_pt(H, pt)
            expected_pt = match_pts2[i]
            dist = np.linalg.norm(expected_pt - mapped_pt)

            # If the distance is below epsilon, then add it to the temporary set of points
            if dist < epsilon:
                temp_pts1.append(pt)
                temp_pts2.append(expected_pt)

        # If the new set is larger than the old set, save the correspondences
        if len(temp_pts1) > len(RANSAC_pts1):
            RANSAC_pts1, RANSAC_pts2 = temp_pts1, temp_pts2

    RANSAC_pts1 = np.array(RANSAC_pts1)
    RANSAC_pts2 = np.array(RANSAC_pts2)

    return RANSAC_pts1, RANSAC_pts2

def plot_RANSAC_pts(img1, img2, img1_name, img2_name, RANSAC_pts1, RANSAC_pts2):
    assert RANSAC_pts1 is not None

    colored_img1 = draw_on_img(img1, RANSAC_pts1, radii=7, color=(0,255,255))
    colored_img2 = draw_on_img(img2, RANSAC_pts2, radii=7, color=(0,255,255))

    save_img("./out/2.4", f"{img1_name}_RANSAC_points", colored_img1, normalize=False, bgr=True)
    save_img("./out/2.4", f"{img2_name}_RANSAC_points", colored_img2, normalize=False, bgr=True)

def autostitch(img1, img2, img1_name, img2_name, num_pts, threshold, iterations, epsilon, nn, display, save):
    # RANSAC expects BGR images that are in uint8 (which was what was loaded in)
    RANSAC_pts1, RANSAC_pts2 = RANSAC(img1, img2, num_pts, threshold, iterations, epsilon)
    plot_RANSAC_pts(img1, img2, img1_name, img2_name, RANSAC_pts1, RANSAC_pts2)

    # Mosaic expects RGB images that are in floats
    img1 = uint8_to_float64(cv.cvtColor(img1, cv.COLOR_BGR2RGB))
    img2 = uint8_to_float64(cv.cvtColor(img2, cv.COLOR_BGR2RGB))
    stitched_img = mosaic(img1, img2, img1_name, img2_name, RANSAC_pts1, RANSAC_pts2, nn, display, save)
    return stitched_img

if __name__ == "__main__":
    command_line = False

    # Retrieve the arguments from the command line
    if command_line:
        parser = argparse.ArgumentParser()
        parser.add_argument("img1_path", type=str, help="Path to the image 1 file")
        parser.add_argument("img2_path", type=str, help="Path to the image 2 file")
        parser.add_argument("num_pts", type=str, help="Number of points returned from ANMS")
        parser.add_argument("threshold", type=str, help="Threshold for Lowe ratio")
        parser.add_argument("iterations", type=str, help="Number of iterations in RANSAC")
        parser.add_argument("epsilon", type=str, help="Threshold for inliers in RANSAC")
        parser.add_argument("nn", type=str, help="Whether to use nn interpolation or bilinear interpolation")
        args = parser.parse_args()

        img1_path = args.img1_path
        img2_path = args.img2_path
        num_pts = args.num_pts
        threshold = args.threshold
        iterations = args.iterations
        epislon = args.epsilon
        nn = args.nn

    # Manually set values (not from the command line)
    else:
        img1_path = "./data/img1.jpg"
        img2_path = "./data/img2.jpg"
        num_pts = 500
        threshold = 0.7
        iterations = 1000
        epsilon = 4
        nn = False

    # Load the images in BGR, no need to convert to float since no internal computation on the images is being done 
    img1, img1_name = load_img(img1_path, cv.IMREAD_COLOR_BGR, to_float=False, display=False, shrink=True)
    img2, img2_name = load_img(img2_path, cv.IMREAD_COLOR_BGR, to_float=False, display=False, shrink=True)

    stitched_img = autostitch(img1, img2, img1_name, img2_name, num_pts, threshold, iterations, epsilon, nn, display=False, save=True)
    save_img("./out/2.4", f"{img1_name}_{img2_name}_autostitch", stitched_img, normalize=True, bgr=False)