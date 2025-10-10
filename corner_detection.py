from harris import *
from utils import *
import argparse
from scipy.spatial import cKDTree

# Given an image and a (2, n) array of it's harris points, saves an image with the harris points marked on it
def save_harris_on_image(img, img_name):
    # Convert to a gray image since get_harris_corners takes a grayscale image
    gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    h, harris_pts = get_harris_corners(gray_img)

    # Formatting harris_pts into the form draw_on_img expects which is (x, y)
    harris_pts = harris_pts.T
    harris_pts = harris_pts[:, ::-1]

    colored_img = draw_on_img(img, harris_pts, radii=2, color=(255,0,0))

    # Save images
    save_img("./out/2.1", f"{img_name}_harris_points", colored_img, normalize=False, bgr=True)
    save_img("./out/2.1", f"{img_name}_harris_image", h, normalize=False)

# Given an image and a (2, n) array of it's harris points, saves an image with the harris points marked on it
def save_ANMS_on_image(img, img_name, N):
    ANMS_pts, r = ANMS(img, N)
    print(f"r = {r}") # Print the smallest radius

    # Draw the harris_img
    # Convert to a gray image since get_harris_corners takes a grayscale image
    gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    h, harris_pts = get_harris_corners(gray_img)
    harris_pts = harris_pts.T
    harris_pts = harris_pts[:, ::-1]
    harris_img = draw_on_img(img, harris_pts, radii=2, color=(255,0,0))

    # Formatting ANMS_pts into the form draw_on_img expects which is (x, y)
    # Draw the ANMS_img
    ANMS_pts = ANMS_pts[:, ::-1]
    ANMS_img = draw_on_img(img, ANMS_pts, radii=7, color=(0,255,0))
    
    # Draw the combined harris and ANMS image
    harris_ANMS_img = draw_on_img(harris_img, ANMS_pts, radii=5, color=(0,255,0))

    # Save the image
    save_img("./out/2.1", f"{img_name}_ANMS_points", ANMS_img, normalize=False, bgr=True)
    save_img("./out/2.1", f"{img_name}_harris_ANMS_points", harris_ANMS_img, normalize=False, bgr=True)

# Returns an array consisting of the locations of the AMNS points
def ANMS(img, num_pts, c=0.9):
    # Convert to a gray image since get_harris_corners takes a grayscale image
    gray_img = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    h, harris_pts = get_harris_corners(gray_img)
    harris_pts = harris_pts.T
    n = harris_pts.shape[0]
    assert num_pts < n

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
    ANMS_pts = np.array([harris_pts[radii[n - 1 - i][1]] for i in range(num_pts)])
    r = radii[n - 1 - num_pts][0]
    return ANMS_pts, r

if __name__ == "__main__":
    command_line = False

    # Retrieve the arguments from the command line
    if command_line:
        parser = argparse.ArgumentParser()
        parser.add_argument("img_path", type=str, help="Path to the image file")
        parser.add_argument("num_pts", type=str, help="Number of points returned from ANMS")
        args = parser.parse_args()

        img_path = args.img_path
        num_pts = args.num_pts

    # Manually set values (not from the command line)
    else:
        img_path = "./data/img1.jpg"
        num_pts = 500

    # Load the images in BGR, no need to convert to float since no internal computation on the images is being done 
    img, img_name = load_img(img_path, cv.IMREAD_COLOR_BGR, to_float=False, display=False, shrink=True)

    save_harris_on_image(img, img_name)
    save_ANMS_on_image(img, img_name, N=num_pts)
