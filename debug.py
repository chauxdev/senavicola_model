import cv2
import numpy as np
from test_and_generate import generate_display_image

img = generate_display_image("1234", 640, 160, noise_level=5)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
blurred = cv2.GaussianBlur(gray, (3, 3), 0)
_, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# find the bounding box of the digit 1 manually
# the image size is 640x160. pad_x = 32. 
# spacing = 144. digit 1 is at dx = 32 + (144-115)//2 = 46.
# dy = 16. digit_w = 115. digit_h = 128.
# The 1 only uses b and c. So its active pixels are on the right.
dx = 46
dy = 16
w = 115
h = 128

binary_roi = binary[dy:dy+h, dx:dx+w]
print("Shape of binary_roi:", binary_roi.shape)

# Let's see SAMPLING_POSITIONS for 'a'
x1p, y1p, x2p, y2p = (0.25, 0.02, 0.75, 0.13)
x1, y1 = int(x1p*w), int(y1p*h)
x2, y2 = int(x2p*w), int(y2p*h)

region = binary_roi[y1:y2, x1:x2]
print("Region 'a' size:", region.shape)
print("Density:", np.count_nonzero(region) / region.size)

# what if the bounding box was narrow?
# active pixels are where binary > 0
coords = cv2.findNonZero(binary_roi)
x_min = np.min(coords[:, 0, 0])
x_max = np.max(coords[:, 0, 0])
y_min = np.min(coords[:, 0, 1])
y_max = np.max(coords[:, 0, 1])
print(f"Active pixels box: x: {x_min}-{x_max}, y: {y_min}-{y_max}")

tight_roi = binary_roi[y_min:y_max+1, x_min:x_max+1]
print("Tight ROI shape:", tight_roi.shape)

# pad tight ROI
tight_h, tight_w = tight_roi.shape
aspect = tight_w / tight_h
print("Aspect ratio:", aspect)
new_w = int(tight_h * 0.6)
pad_left = new_w - tight_w
print("Pad left by:", pad_left)

padded_roi = np.zeros((tight_h, new_w), dtype=np.uint8)
padded_roi[:, pad_left:] = tight_roi

# now check density of 'a' on padded_roi
h, w = padded_roi.shape
x1, y1 = int(x1p*w), int(y1p*h)
x2, y2 = int(x2p*w), int(y2p*h)
region = padded_roi[y1:y2, x1:x2]
print("Padded region 'a' shape:", region.shape)
print("Padded density 'a':", np.count_nonzero(region) / region.size)

# Why would it be high?
print("Nonzero in padded region 'a':", np.count_nonzero(region))

