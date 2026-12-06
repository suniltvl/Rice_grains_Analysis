
import cv2 as cv
import cv2 as cv2

import numpy as np
from matplotlib import pyplot as plt
from PIL import Image
from numpy import asarray
import matplotlib.image as mpimg

from scipy import ndimage
from skimage import filters, feature, measure, color
from skimage.segmentation import watershed


def verify_version():
    print("Rice Grain Analysis Project")
    print(f"OpenCV Version: {cv.__version__}")
    print(f"NumPy Version: {np.__version__}")

    # Add rice grain image processing logic here


if __name__ == "verify_version":
    verify_version()
