from utils import *

# Displays the images side by side and asks the user how many correspondance points they want to pick
# Saves those points as two arrays and returns that
def get_pts(img1, img2):
    num_points = input("How many corresponding points do you want to select: ")
    assert num_points.isdecimal()
    num_points = int(num_points)

    # Show both images side-by-side
    _, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(img1)
    axes[0].set_title("Image 1 (Left)")
    axes[1].imshow(img2)
    axes[1].set_title("Image 2 (Right)")
    plt.tight_layout()

    img1_pts, img2_pts = [], []

    # Each coordinate is normalized to a range of [0, 1] so that the homography matrix doesn't have a shrinking factor
    # when rectification is applied
    for _ in range(num_points):
        # Select from left image
        plt.sca(axes[0])
        pt1 = plt.ginput(1, timeout=0)[0]
        img1_pts.append(pt1)
        axes[0].plot(pt1[0], pt1[1], 'ro')
        plt.draw()

        # Select from right image
        plt.sca(axes[1])
        pt2 = plt.ginput(1, timeout=0)[0]
        img2_pts.append(pt2)
        axes[1].plot(pt2[0], pt2[1], 'ro')
        plt.draw()
    plt.close()

    return img1_pts, img2_pts

# Saves the correspondence points to a file
def save_correspondence_points(folder_path, img1_pts, img2_pts, img1_name, img2_name):
    os.makedirs(folder_path, exist_ok=True)    
    path = folder_path + "/" + f"correspondence_pts_{img1_name}_{img2_name}"

    with open(path, "w") as f:
        for i in range(len(img1_pts)):
            x1, y1 = img1_pts[i]
            x2, y2 = img2_pts[i]
            f.write(f"{x1} {y1} {x2} {y2}\n")

# Loads the correspondence points from a file
def load_correspondence_points(folder_path, img1_name, img2_name):
    path = folder_path + "/" + f"correspondence_pts_{img1_name}_{img2_name}"
    assert os.path.isfile(path), f"File does not exist: {path}"

    img1_pts, img2_pts = [], []
    with open(path, "r") as f:
        for line in f:
            x1, y1, x2, y2 = line.strip().split()
            img1_pts.append((float(x1), float(y1)))
            img2_pts.append((float(x2), float(y2)))
    return img1_pts, img2_pts

# Given the images, their correspondences, and their names, saves the correspondence images
def save_points_on_images(img1, img2, img1_pts, img2_pts, img1_name, img2_name):
    # Convert images back to uint for opencv
    img1 = float64_to_uint8(img1)
    img2 = float64_to_uint8(img2)

    # Convert images back to BGR instead of RGB
    img1 = cv.cvtColor(img1, cv.COLOR_RGB2BGR)
    img2 = cv.cvtColor(img2, cv.COLOR_RGB2BGR)
    
    # Draw points on img1
    for pt in img1_pts:
        x, y = int(pt[0]), int(pt[1])
        cv.circle(img1, (x, y), radius=10, color=(0,0,255), thickness=-1)

    # Draw points on img2
    for pt in img2_pts:
        x, y = int(pt[0]), int(pt[1])
        cv.circle(img2, (x, y), radius=10, color=(0,0,255), thickness=-1)

    # Save images
    
    save_img("./out/1.2", f"correspondence_{img1_name}", img1, normalize=False, bgr=True)
    save_img("./out/1.2", f"correspondence_{img2_name}", img2, normalize=False, bgr=True)

def get_rect_img_pts(img):
    # Show both images side-by-side
    _, ax = plt.subplots(figsize=(8, 6))
    ax.imshow(img)
    ax.set_title("Select 4 points starting at the top left, clockwise")
    plt.tight_layout()

    img_pts = []
    for _ in range(4):
        pt = plt.ginput(1, timeout=0)[0]
        pt = (pt[0], pt[1])
        img_pts.append(pt)
        ax.plot(pt[0], pt[1], 'ro')
        plt.draw()

    plt.close()
    return img_pts

# Saves the rectify points to a file
def save_rectify_points(folder_path, img_pts, img_name):
    path = folder_path + "/" + f"rectify_pts_{img_name}"

    with open(path, "w") as f:
        for i in range(len(img_pts)):
            x, y = img_pts[i]
            f.write(f"{x} {y}\n")

# Loads the rectify points from a file
def load_rectify_points(folder_path, img_name):
    path = folder_path + "/" + f"rectify_pts_{img_name}"
    assert os.path.isfile(path), f"File does not exist: {path}"

    img_pts = []
    with open(path, "r") as f:
        for line in f:
            x1, y1 = line.strip().split()
            img_pts.append((float(x1), float(y1)))
    return img_pts