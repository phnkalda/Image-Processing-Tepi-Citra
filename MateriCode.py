#Konvolusi Manual 

import cv2
import numpy as np

img = cv2.imread('gambar.jpg', 0)
kernel = np.ones((3,3), np.float32) / 9
output = cv2.filter2D(img, -1, kernel)

cv2.imshow('Blur Manual', output)
cv2.waitKey(0)

#Gaussian Blur 
blur = cv2.GaussianBlur(img, (5,5), 0) 

#Sharpening
kernel_sharp = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]]) 
sharp = cv2.filter2D(img, -1, kernel_sharp) 

#Sobel Edge Detection
sobelx = cv2.Sobel(img, cv2.CV_64F, 1, 0, ksize=3)
sobely = cv2.Sobel(img, cv2.CV_64F, 0, 1, ksize=3)
sobel = cv2.magnitude(sobelx, sobely)

#Canny Edge Detection
edges = cv2.Canny(img, 100, 150)