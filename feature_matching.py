from feature_description import *

# Returns two arrays of the points that line up in the two images
def get_matching_features(img1, img2, num_pts, threshold, save_cnt=0):
    features1, ANMS_pts1 = get_features(img1, num_pts=num_pts)
    features2, ANMS_pts2 = get_features(img2, num_pts=num_pts)

    tree2 = cKDTree(features2)      # Used for quick lookup of the 2 nearest features           
    save_cur = 0                    # Used to keep track of how many pairs we have saved already
    match_pts1, match_pts2 = [], []

    # the indexes here represent an index into the AMNS array, not the location of a point
    # Loop through all of the features in image 1 and find their nearest feature in image 2
    for idx1, feature in enumerate(features1):
        # Query for the two nearest neighbors
        dist, idx = tree2.query(feature, k=2)
        idx2 = idx[0] # Only care about the first index returned by query
        
        # Compute the Lowe ratio between the 1st and 2nd nearest neigbor
        ratio = dist[0] / dist[1]
        
        # Closer images are around 1 while further are closer to 0
        # as nn1_dist will be closer to 0 while the other is larger
        if ratio < threshold:
            match_pts1.append(ANMS_pts1[idx1])
            match_pts2.append(ANMS_pts2[idx2])

            if save_cur < save_cnt:
                feature_1 = (features1[idx1]).reshape((8, 8))
                feature_2 = (features2[idx2]).reshape((8, 8))
                save_img("./out/2.3/", f"feature_match_{save_cur}_1", feature_1, normalize=False)
                save_img("./out/2.3/", f"feature_match_{save_cur}_2", feature_2, normalize=False)
                save_cur += 1

    match_pts1 = np.array(match_pts1) 
    match_pts2 = np.array(match_pts2) 
    return match_pts1, match_pts2

def plot_matching_features(img1, img2, img1_name, img2_name, num_pts, threshold, save_cnt):
    match_pts1, match_pts2 = get_matching_features(img1, img2, num_pts, threshold, save_cnt)
    assert match_pts1 is not None
    
    # Formatting the match_pts into the form draw_on_img expects which is (x, y)
    match_pts1 = match_pts1[:, ::-1]
    match_pts2 = match_pts2[:, ::-1]

    colored_img1 = draw_on_img(img1, match_pts1, radii=5, color=(0,0,255))
    colored_img2 = draw_on_img(img2, match_pts2, radii=5, color=(0,0,255))

    save_img("./out/2.3", f"{img1_name}_match_points", colored_img1, normalize=False, bgr=True)
    save_img("./out/2.3", f"{img2_name}_match_points", colored_img2, normalize=False, bgr=True)

if __name__ == "__main__":
    command_line = False

    # Retrieve the arguments from the command line
    if command_line:
        parser = argparse.ArgumentParser()
        parser.add_argument("img1_path", type=str, help="Path to the image 1 file")
        parser.add_argument("img2_path", type=str, help="Path to the image 2 file")
        parser.add_argument("num_pts", type=str, help="Number of points returned from ANMS")
        parser.add_argument("threshold", type=str, help="Threshold for Lowe ratio")
        parser.add_argument("save_cnt", type=str, help="How many features to save as files")
        args = parser.parse_args()

        img1_path = args.img1_path
        img2_path = args.img2_path
        num_pts = args.num_pts
        threshold = args.threshold
        save_cnt = args.save_cnt

    # Manually set values (not from the command line)
    else:
        img1_path = "./data/img5.jpg"
        img2_path = "./data/img6.jpg"
        num_pts = 500
        threshold = 0.7
        save_cnt = 3

    # Load the images in BGR, no need to convert to float since no internal computation on the images is being done 
    img1, img1_name = load_img(img1_path, cv.IMREAD_COLOR_BGR, to_float=False, display=False, shrink=True)
    img2, img2_name = load_img(img2_path, cv.IMREAD_COLOR_BGR, to_float=False, display=False, shrink=True)

    plot_matching_features(img1, img2, img1_name, img2_name, num_pts=num_pts, threshold=threshold, save_cnt=save_cnt)