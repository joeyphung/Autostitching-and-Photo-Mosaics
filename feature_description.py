from corner_detection import *
import random

def get_features(img, N):
    ANMS_pts = ANMS(img, N)
    gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY) # Convert to gray for patches (reliant on structure not color)
    gray_img = uint8_to_float64(gray_img)          # Convert to float for internal computation

    features = []
    for (y, x) in ANMS_pts:
        # Get the 40x40 patch
        patch = gray_img[y - 20 : y + 20, x - 20 : x + 20]

        # Downsize the patch to 5x5
        downsampled = cv.resize(patch, (8, 8))

        # Normalize the patch by substracting its mean and dividing by its standard deviation
        feature = (downsampled - np.mean(downsampled)) / (np.std(downsampled) + 1e-8)

        # Save the feature as a vector
        features.append(feature.flatten())

    return features

if __name__ == "__main__":
    command_line = False

    # Retrieve the arguments from the command line
    if command_line:
        parser = argparse.ArgumentParser()
        parser.add_argument("img_path", type=str, help="Path to the image 1 file")
        parser.add_argument("num_points", type=str, help="Number of points returned from ANMS")
        parser.add_argument("save_cnt", type=str, help="How many features to save as files")
        args = parser.parse_args()

        img_path = args.img_path
        num_points = args.num_points
        save_cnt = args.save_cnt

    # Manually set values (not from the command line)
    else:
        img_path = "./data/img1.jpg"
        num_points = 250
        save_cnt = 6

    # Load the images in BGR, no need to convert to float since no internal computation on the images is being done 
    img, img_name = load_img(img_path, cv.IMREAD_COLOR_BGR, to_float=False, display=False, shrink=True)

    features = get_features(img, N=num_points)
    random.shuffle(features) # Shuffle the features so the ones we save look varied
    for i in range(save_cnt):
        feature_flat = features[i]
        feature_unflat = feature_flat.reshape((8, 8))
        save_img("./out/2.2/", f"feature_{i}", feature_unflat, normalize=False)
