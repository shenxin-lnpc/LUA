This paper is being published: Learnable Underwater Adapter with Color Elimination and Contrast Enhancement in YOLO for Underwater Object Detection

Our open-source code provides detailed information on the ablation experimental process of the proposed method.

The main contributions of our work are summarized as follows:

We propose a learnable underwater adapter with color elimination and contrast enhancement to reduce underwater background interference and improve underwater object perception. The color elimination module can convert diverse color images into unified grayscale images to eliminate underwater color interference. The contrast enhancement module can further process the converted grayscale image into an enhanced image to improve the discrimination and recognition of underwater detail information.

We design a self-learning process consisting of convolution and attention to convert grayscale and enhanced images that conform to human visual perception into learning features that are conducive to computer vision understanding. Point-wise convolution and wavelet convolution are respectively responsible for adjusting the channel dimension and expanding the spatial receptive field to enhance the learning and perception capabilities of underwater information. Spatial attention and channel attention are respectively responsible for calibrating spatial and channel features to reduce underwater spatial and channel noise interference.

After autonomous learning, the color elimination branch and the contrast enhancement branch focus on understanding underwater white and black target information respectively. These important auxiliary learning features are stacked with the original image in the channel dimension and then passed into the YOLO detector together to complete feature encoding and feature decoding, which can achieve more efficient underwater object detection.

