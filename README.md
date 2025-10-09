# Image Mosaicing and Homography Project

## Summary

This project is a collection of Python scripts that use computer vision techniques to manipulate and combine images. The core functionalities include computing homography matrices, warping images with various interpolation methods, rectifying images to correct perspective distortion, and stitching multiple images together to create a panoramic mosaic. The project leverages libraries such as OpenCV, NumPy, and SciPy to perform complex image transformations and blending.

---
## Table of Contents
1.  [Requirements](#requirements)
2.  [Usage](#usage)
    * [Running the Scripts](#running-the-scripts)
    * [homography.py](#homographypy)
    * [warp.py](#warppy)
    * [rectify.py](#rectifypy)
    * [mosaic.py](#mosaicpy)
    * [Helper Files](#helper-files)

---
## Requirements
To run the scripts in this project, you need to have Python installed along with the following libraries:

* **numpy**: For numerical operations and matrix manipulations.
* **opencv-python**: For core computer vision functions and image I/O.
* **matplotlib**: For displaying images and selecting points interactively.
* **scipy**: For signal processing and image filtering.

You can install these dependencies using pip:
```bash
pip install numpy opencv-python matplotlib scipy
```

---
## Usage
This project is divided into several files, each responsible for a specific part of the image processing pipeline.

### Running the Scripts
Each executable script has a global `command_line` flag that can be toggled to change how arguments are provided.

* **`command_line = False`**: The script will use the file paths and settings that are manually set within the file. This is useful for development and testing.
* **`command_line = True`**: The script must be run from the terminal and will expect arguments (like image paths) to be provided directly on the command line.

During runtime, the scripts will **display important intermediate and final images** in pop-up windows for immediate visualization. All generated output images are also **saved to the `./out/` directory**, organized into subfolders corresponding to the task.

### `homography.py`
This script computes the homography matrix, which is a 3x3 transformation matrix that maps points from one image plane to another.

* `computeH(img1_pts, img2_pts)`: This is the core function for calculating the homography.
    * **Input**: It takes two lists of corresponding points (`img1_pts` and `img2_pts`), where each point is an (x, y) tuple. At least 4 point correspondences are needed.
    * **Process**: It sets up a system of linear equations ($Ah = b$) based on the point correspondences and solves for the 8 unknown parameters of the homography matrix using the least squares method (`np.linalg.lstsq`).
    * **Output**: It returns a 3x3 NumPy array representing the homography matrix $H$.

### `warp.py`
This file contains functions to apply a homography transformation to an image, effectively "warping" it into a new perspective. It provides two different interpolation methods.

* `warpImageNearestNeighbor(img, H, out_dim=None)`: Warps an image using nearest-neighbor interpolation. For each pixel in the output image, it calculates the corresponding location in the source image and simply takes the value of the closest pixel. This method is fast but can result in blocky or jagged artifacts.
* `warpImageBilinear(img, H, out_dim=None)`: Warps an image using bilinear interpolation. For each pixel in the output image, it finds the corresponding non-integer location in the source image and calculates a weighted average of the four nearest pixel values. This produces a smoother, higher-quality result than nearest-neighbor interpolation.

### `rectify.py`
This script uses the homography and warping functions to perform image rectification. Rectification transforms an image to correct for perspective distortion, making a planar surface in the scene appear front-parallel.

* `rectify(img, img_name, img_pts)`: This function orchestrates the rectification process.
    * **Input**: It takes the source image (`img`), its name, and a list of 4 points (`img_pts`) that define the corners of the planar region to be rectified.
    * **Process**: It defines a corresponding set of points that form a rectangle. It then calls `computeH` to find the homography that maps the user-selected points to the corners of the destination rectangle. Finally, it uses one of the warp functions from `warp.py` to transform the image.
    * **Output**: The rectified image.

### `mosaic.py`
This script stitches two images together to create a single panoramic mosaic. It aligns the images using a computed homography and blends them seamlessly.

* `mosaic(img1, img2, img1_name, img2_name, img1_pts, img2_pts, ...)`: This function creates the image mosaic.
    * **Input**: It requires two images (`img1`, `img2`) and their corresponding points (`img1_pts`, `img2_pts`) for alignment.
    * **Process**:
        1.  Calculates the homography matrix $H$ using `computeH` to map `img1` onto the plane of `img2`.
        2.  Warps `img1` using the calculated homography.
        3.  Shifts `img2` to align with the warped `img1` in a larger canvas.
        4.  Pads both images to ensure they are the same size.
        5.  Uses multi-resolution blending (from `multiresolution_blending.py`) to smoothly combine the overlapping regions of the two images, avoiding visible seams.
    * **Output**: The final blended mosaic image.

### Helper Files
* **`point_picker.py`**: Provides functions for users to interactively select corresponding points on images using `matplotlib`.
* **`multiresolution_blending.py`**: Contains the logic for blending two images smoothly using Laplacian and Gaussian pyramids. This technique ensures that the seam between the stitched images is not visible.
* **`corner.py`**: Implements Harris corner detection to automatically find feature points in an image, which can be used for automatic homography estimation.
* **`utils.py`**: A utility module containing helper functions for common tasks such as loading, displaying, and saving images, as well as type conversions between `uint8` and `float64`.