from harris import *
from utils import *
import argparse
from scipy.spatial import cKDTree

# Given an image and a (2, n) array of it's harris points, saves an image with the harris points marked on it
def save_harris_on_image(img, img_name):
    # Convert to a gray image since get_harris_corners takes a grayscale image
    gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    h, harris_pts = get_harris_corners(gray_img)

    # Draw points on a copy of the image (so not to mutate the original)
    n = harris_pts.shape[1]
    img_copy = img.copy()
    for i in range(n):
        pt_x = harris_pts[1, i] 
        pt_y = harris_pts[0, i]
        x, y = int(pt_x), int(pt_y)
        cv.circle(img_copy, (x, y), radius=3, color=(0,0,255), thickness=-1)

    # Save images
    save_img("./out/2.1", f"{img_name}_harris_points", img_copy, normalize=False, bgr=True)
    save_img("./out/2.1", f"{img_name}_harris_image", h, normalize=False)

# Given an image and a (2, n) array of it's harris points, saves an image with the harris points marked on it
def save_ANMS_on_image(img, img_name, N):
    ANMS_pts = ANMS(img, N)

    # Draw points on a copy of the image (so not to mutate the original)
    n = ANMS_pts.shape[0]
    img_copy = img.copy()
    for i in range(n):
        pt_x = ANMS_pts[i, 1] 
        pt_y = ANMS_pts[i, 0]
        x, y = int(pt_x), int(pt_y)
        cv.circle(img_copy, (x, y), radius=3, color=(0,255,0), thickness=-1)

    # Save images
    save_img("./out/2.1", f"{img_name}_ANMS_points", img_copy, normalize=False, bgr=True)

def ANMS(img, N, c=0.9):
    # Convert to a gray image since get_harris_corners takes a grayscale image
    gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    h, harris_pts = get_harris_corners(gray_img)
    harris_pts = harris_pts.T
    n = harris_pts.shape[0]
    assert N < n

    # Create a KD of the points for quick lookup of nearest neighbors
    tree = cKDTree(harris_pts)

    # Go through each point and calculate its radii
    radii = []
    for i, x_i in enumerate(harris_pts):
        k = 20  # how many values to query from the tree             
        r_i = 0 # radius of the point of interest                    
        j = 1   # j is the jth closest point to the point of interest
        
        # If the radius hasn't been set yet and we haven't gone through all points
        while r_i == 0 and j < n:
            dist, idx = tree.query(x_i, k=k)

            # Iterate through the indices that we have queried for
            while j < k:        
                x_j = harris_pts[idx[j]] # j is the jth point whose index in the harris_pts array is idx[j]

                # If the point satisfies the condition then increment j
                if h[tuple(x_i)] >= c * h[tuple(x_j)]:
                    j += 1
                    
                # If the condition is not met, then we can set the radii and break from the loop
                else:
                    r_i = dist[j]
                    break
        
            # Increase the search window (which is at most n points)
            k = min(2 * k, n)

        # Add to the list of radii
        radii.append((r_i, i))

    # Sort by the radii
    radii.sort(key=lambda x: x[0])

    # Use the top N largest and grab their points from harris_pts to put into ANMS_pts
    ANMS_pts = np.array([harris_pts[radii[N - 1 - i][1]] for i in range(N)])
    return ANMS_pts

if __name__ == "__main__":
    command_line = False

    # Retrieve the arguments from the command line
    if command_line:
        parser = argparse.ArgumentParser()
        parser.add_argument("img_path", type=str, help="Path to the image 1 file")
        parser.add_argument("num_points", type=str, help="Number of points returned from ANMS")
        args = parser.parse_args()

        img_path = args.img_path
        num_points = args.num_points

    # Manually set values (not from the command line)
    else:
        img_path = "./data/img1.jpg"
        num_points = 250

    # Load the images in BGR, no need to convert to float since no internal computation on the images is being done 
    img, img_name = load_img(img_path, cv.IMREAD_COLOR_BGR, to_float=False, display=False, shrink=True)

    save_harris_on_image(img, img_name)
    save_ANMS_on_image(img, img_name, N=num_points)
