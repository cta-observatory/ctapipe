"""
Basic Image Cleaning and Dilation
=================================

Here we create an example shower image, do a tail-cuts
(picture/boundary) cleaning, and then dilate the resulting cleaning mask
by several neighbor pixels

"""

import os

import astropy.units as u

# %matplotlib inline
from matplotlib import pyplot as plt

from ctapipe.coordinates import TelescopeFrame
from ctapipe.image import dilate, tailcuts_clean, toymodel
from ctapipe.instrument import SubarrayDescription
from ctapipe.visualization import CameraDisplay

# Load a camera from an example file
# Enable downloads from the ctapipe test data server.
os.environ["CTAPIPE_ENABLE_TEST_DATA_SERVER"] = "1"

subarray = SubarrayDescription.read("dataset://gamma_prod5.simtel.zst")
geom = subarray.tel[100].camera.geometry.transform_to(TelescopeFrame)

# Create a fake camera image to display:
model = toymodel.Gaussian(
    x=0.2 * u.deg,
    y=0.0 * u.deg,
    width=0.05 * u.deg,
    length=0.15 * u.deg,
    psi="35d",
)

image, sig, bg = model.generate_image(geom, intensity=1500, nsb_level_pe=5)


######################################################################
# Apply the image cleaning:
#

cleanmask = tailcuts_clean(geom, image, picture_thresh=10, boundary_thresh=5)
clean = image.copy()
clean[~cleanmask] = 0.0

disp = CameraDisplay(geom, image=image)
disp.highlight_pixels(cleanmask, color="red")


######################################################################
# Now dialte the mask a few times:
#


def show_dilate(mask, times=1):
    m = mask.copy()
    for ii in range(times):
        m = dilate(geom, m)
    CameraDisplay(
        geom, image=(m.astype(int) + mask.astype(int)), title="dilate{}".format(times)
    )


######################################################################
plt.figure(figsize=(18, 3))

for ii in range(0, 6):
    plt.subplot(1, 7, ii + 1)
    show_dilate(cleanmask.copy(), times=ii)
